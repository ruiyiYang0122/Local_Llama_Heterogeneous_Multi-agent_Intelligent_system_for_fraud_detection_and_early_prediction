# training/scripts/train_lora.py
import os
import argparse
import torch
import signal
import matplotlib.pyplot as plt
import numpy as np
import sys
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    TrainerCallback,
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


# ==================== Save File When not completing the whole process ====================

class SaveOnInterruptCallback(TrainerCallback):
    """When Ctrl+C is received, save the model at the end of the current step"""

    def on_step_end(self, args, state, control, **kwargs):
        # This callback itself does nothing; it merely serves as a placeholder to let the trainer know that the signal needs to be monitored
        pass


def handle_sigint(trainer):
    def signal_handler(sig, frame):
        print("\n  Received Ctrl+C and is saving the current model... Please wait a moment. Don't press Ctrl+C again")
        trainer.save_model()
        trainer.save_state()
        print("The model has been saved to the output directory")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)


# ───Calculate token-level accuracy ────────────────────────────────
def compute_metrics(eval_pred):
    """
    For language models, we usually calculate token-level accuracy (ignoring the -100 position)
    """
    logits, labels = eval_pred
    # Predicted token
    predictions = np.argmax(logits, axis=-1)

    # Only calculate the positions with labels
    mask = labels != -100
    correct = (predictions == labels) & mask

    accuracy = correct.sum() / mask.sum() if mask.sum() > 0 else 0.0

    return {"accuracy": float(accuracy)}


def plot_training_history(log_history, output_dir):
    """Draw the loss and accuracy curves from trainer.state.log_history"""
    if not log_history:
        print("The training history record was not found, so it is impossible to draw")
        return

    train_steps = []
    train_losses = []
    eval_steps = []
    eval_losses = []
    eval_accs = []

    for log in log_history:
        step = log.get("step", None)
        if step is None:
            continue

        if "loss" in log:
            train_steps.append(step)
            train_losses.append(log["loss"])

        if "eval_loss" in log:
            eval_steps.append(step)
            eval_losses.append(log["eval_loss"])

        if "eval_accuracy" in log:
            eval_accs.append(log["eval_accuracy"])

    # Draw the figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Loss
    if train_losses:
        ax1.plot(train_steps, train_losses, 'b-', label='Train Loss', alpha=0.7)
    if eval_losses:
        ax1.plot(eval_steps, eval_losses, 'r-', label='Eval Loss', linewidth=2)
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    if eval_accs:
        ax2.plot(eval_steps, eval_accs, 'g-', label='Eval Token Accuracy')
        ax2.set_ylabel("Token Accuracy")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "No accuracy recorded\n(need eval dataset + compute_metrics)",
                 ha='center', va='center', transform=ax2.transAxes, color='gray')

    ax2.set_xlabel("Training Steps")
    plt.suptitle("Training Progress", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plot_path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"The training curve has been saved to: {plot_path}")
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

    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=200)

    parser.add_argument("--eval_file", type=str, required=True)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Load dataset ----
    ds = load_dataset("json", data_files=args.train_file, split="train")

    # ---- Load validation -----
    if args.eval_file:
        ds_eval = load_dataset("json", data_files=args.eval_file, split="train")
    else:
        ds_eval = None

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
    ds_tok_eval = None
    if ds_eval is not None:
        ds_tok_eval = ds_eval.map(tokenize_fn, remove_columns=ds_eval.column_names)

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

        # To draw the verification curve, the evaluation must be enabled
        eval_strategy="steps" if ds_tok_eval else "no",
        eval_steps=args.save_steps if ds_tok_eval else None,
        per_device_eval_batch_size=args.batch_size,
        #predict_with_generate=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok,
        eval_dataset=ds_tok_eval,
        data_collator=data_collator,
        compute_metrics=compute_metrics if ds_tok_eval else None,
    )

    def safe_interrupt_handler(signum, frame):
        print("\n\n>>> Ctrl+C detects that the current model is being urgently saved... Please wait a moment...")
        try:
            trainer.save_model()
            trainer.save_state()
            plot_training_history(trainer.state.log_history, args.output_dir)
            print(">>> The model has been saved successfully! ")
        except Exception as e:
            print(f"Error occurred during saving: {e}")
        finally:
            print("The program is about to exit...")
            sys.exit(130)

    signal.signal(signal.SIGINT, safe_interrupt_handler)
    # =============================

    print("Training begins... (You can safely interrupt and save the curve at any time by pressing Ctrl+C.")

    try:
        trainer.train()
    finally:
        # Whether it ends normally or abnormally, try to save & draw
        print("\n Training is completed/interrupted. Finally, save the model and draw the curve...")
        trainer.save_model()
        trainer.save_state()
        plot_training_history(trainer.state.log_history, args.output_dir)
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"\n LoRA training finished. Saved to: {args.output_dir}\n")


if __name__ == "__main__":
    main()
