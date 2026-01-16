# training/scripts/train_lora.py
import os
import argparse
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

from peft import (
    LoraConfig,
    get_peft_model,
)

# prepare_model_for_kbit_training only needed for QLoRA
try:
    from peft import prepare_model_for_kbit_training
except Exception:
    prepare_model_for_kbit_training = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="TencentARC/LLaMA-Pro-8B")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-4)

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=32)

    parser.add_argument("--use_4bit", action="store_true", help="Enable 4-bit QLoRA (requires bitsandbytes)")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--logging_steps", type=int, default=20)
    parser.add_argument("--save_steps", type=int, default=200)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Load dataset ----
    ds = load_dataset("json", data_files=args.train_file, split="train")

    # ---- Tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Format supervised text ----
    # For base models, keep formatting stable and explicit.
    def format_text(ex):
        return f"{ex['input'].strip()}\n\n### Answer\n{ex['output'].strip()}"

    # ---- Tokenize & build labels (mask pad tokens with -100) ----
    def tokenize_fn(ex):
        text = format_text(ex)
        out = tokenizer(
            text,
            truncation=True,
            max_length=args.max_seq_len,
            padding="max_length",
        )
        labels = out["input_ids"].copy()
        pad_id = tokenizer.pad_token_id
        out["labels"] = [(-100 if t == pad_id else t) for t in labels]
        return out

    ds_tok = ds.map(tokenize_fn, remove_columns=ds.column_names)

    # ---- Load base model (QLoRA or fp16 LoRA) ----
    if args.use_4bit:
        try:
            from transformers import BitsAndBytesConfig
        except Exception as e:
            raise RuntimeError(
                "BitsAndBytesConfig not available. Install bitsandbytes and ensure compatible torch/cuda."
            ) from e

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            quantization_config=bnb_config,
            device_map="auto",
        )

        if prepare_model_for_kbit_training is None:
            raise RuntimeError(
                "prepare_model_for_kbit_training is not available. "
                "Please upgrade peft: pip install -U peft"
            )

        # important for QLoRA stability + memory
        model = prepare_model_for_kbit_training(model)

    else:
        # fp16 on GPU, fp32 on CPU
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=dtype,
            device_map="auto",
        )

    # ---- Memory-saving settings ----
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    # ---- Apply LoRA (keep it light to avoid OOM) ----
    # Start with attention projections only. You can later expand to MLP if VRAM allows.
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # ---- Data collator ----
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # ---- Training arguments ----
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,

        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,

        fp16=torch.cuda.is_available(),
        bf16=False,

        report_to="none",
        remove_unused_columns=False,

        # recommended for stability
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,

        # helps avoid occasional CPU memory spikes
        dataloader_pin_memory=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok,
        data_collator=data_collator,
    )

    trainer.train()

    # Save LoRA adapter + tokenizer
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"\n✅ LoRA training finished. Saved to: {args.output_dir}\n")


if __name__ == "__main__":
    main()
