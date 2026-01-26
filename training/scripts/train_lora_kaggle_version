# training/scripts/train_lora.py
import os
import argparse
import torch
import re
import random
import signal
import matplotlib.pyplot as plt
import numpy as np
import sys
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    #DataCollatorForLanguageModeling,
    DataCollatorForSeq2Seq,
    TrainerCallback,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

# prepare_model_for_kbit_training only needed for QLoRA
try:
    from peft import prepare_model_for_kbit_training
except Exception:
    prepare_model_for_kbit_training = None


def preprocess_logits_for_metrics(logits, labels):
    # logits: torch.Tensor on GPU
    if isinstance(logits, tuple):
        logits = logits[0]
    return torch.argmax(logits, dim=-1)
# ==================== Save File When not completing the whole process ====================

class SaveOnInterruptCallback(TrainerCallback):
    """当收到 Ctrl+C 时，在当前 step 结束时保存模型"""

    def on_step_end(self, args, state, control, **kwargs):
        # 这个 callback 本身不做事情，只是占位让 trainer 知道要监听信号
        pass
#------------------Callback for calculating accuracy after several steps------------
class GenEvalCallback(TrainerCallback):
    def __init__(self, tokenizer, eval_dataset, every_steps=200, num_samples=200):
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.every_steps = every_steps
        self.num_samples = num_samples

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step > 0 and state.global_step % self.every_steps == 0:
            trainer = kwargs["trainer"]
            metrics = evaluate_generation_accuracy(
                trainer.model,
                self.tokenizer,
                self.eval_dataset,
                num_samples=self.num_samples
            )
            print(f"\n[GenEval] step={state.global_step} acc={metrics['gen_accuracy']:.4f} "
                  f"parse_rate={metrics['parse_rate']:.3f} n={metrics['eval_samples']}\n")

#------------------------------------------------------------------------

def handle_sigint(trainer):
    def signal_handler(sig, frame):
        print("\n⚠️  收到 Ctrl+C，正在保存当前模型... 请稍候，不要再次 Ctrl+C")
        trainer.save_model()
        trainer.save_state()
        print("模型已保存到输出目录")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)


#--------------New-----------------
LABEL_RE = re.compile(r'"label"\s*:\s*"([^"]+)"', re.IGNORECASE)

def parse_pred_label(text: str):
    """
    从模型生成文本里解析 label
    支持两种情况：
    1) 结构化 JSON: {"label":"fraud"} / {"label":"not_fraud"}
    2) 纯文本: Label: fraud / not fraud
    """
    if not text:
        return None

    m = LABEL_RE.search(text)
    if m:
        lab = m.group(1).strip().lower()
        if "fraud" in lab and "not" not in lab:
            return 1
        if "not" in lab:
            return 0

    # fallback: 粗暴匹配
    t = text.lower()
    if "not_fraud" in t or "not fraud" in t:
        return 0
    if '"fraud"' in t or "label: fraud" in t:
        return 1

    return None


@torch.no_grad()
def evaluate_generation_accuracy(model, tokenizer, eval_dataset, max_new_tokens=200, num_samples=200):
    """
    在 eval_dataset 上抽样 num_samples 条，用 generate 得到预测，再算 accuracy
    只依赖 fraud 标签，不需要 logits 堆积
    """
    model.eval()

    # 抽样（防止 eval 太慢）
    n = len(eval_dataset)
    idxs = list(range(n))
    random.shuffle(idxs)
    idxs = idxs[: min(num_samples, n)]

    correct = 0
    parsed = 0
    total = 0

    for i in idxs:
        ex = eval_dataset[i]
        if "fraud" not in ex:
            continue

        # 解码 prompt（labels 里 -100 不好恢复，所以直接从 input_ids 解码）
        prompt = tokenizer.decode(ex["input_ids"], skip_special_tokens=True)

        # 生成
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,        # 评估时用贪婪解码更稳定
            temperature=0.0,
            num_beams=1,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        gen_text = tokenizer.decode(out_ids[0], skip_special_tokens=True)

        # 解析预测 label
        pred = parse_pred_label(gen_text)
        gt = int(ex["fraud"])

        total += 1
        if pred is not None:
            parsed += 1
            if pred == gt:
                correct += 1

    acc = correct / parsed if parsed > 0 else 0.0
    parse_rate = parsed / total if total > 0 else 0.0

    return {"gen_accuracy": acc, "parse_rate": parse_rate, "eval_samples": total}



#--------------New-----------------


# ─── 新增：计算 token-level accuracy ────────────────────────────────
def compute_metrics(eval_pred):
    pred_ids, labels = eval_pred   # pred_ids: (bs, seq), labels: (bs, seq)

    # transformers 可能给 numpy，也可能给 torch，做兼容
    if not torch.is_tensor(pred_ids):
        pred_ids = torch.tensor(pred_ids)
    if not torch.is_tensor(labels):
        labels = torch.tensor(labels)

    mask = labels != -100
    correct = (pred_ids == labels) & mask
    acc = (correct.sum().float() / mask.sum().float()).item() if mask.sum() > 0 else 0.0
    return {"accuracy": acc}


def plot_training_history(log_history, output_dir):
    """从 trainer.state.log_history 绘制 loss 和 accuracy 曲线"""
    if not log_history:
        print("没有找到训练历史记录，无法绘图")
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

    # 画图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Loss
    if train_losses:
        ax1.plot(train_steps, train_losses, 'b-', label='Train Loss', alpha=0.7)
    if eval_losses:
        ax1.plot(eval_steps, eval_losses, 'r-', label='Eval Loss', linewidth=2)
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy（如果有）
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
    print(f"训练曲线已保存至：{plot_path}")



def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning script")
    parser.add_argument("--base_model", type=str, default="TencentARC/LLaMA-Pro-8B")
    parser.add_argument("--train_file", type=str, default="/kaggle/input/analyst-dataset1/sft_analyst_train.jsonl")
    parser.add_argument("--output_dir", type=str, default="/kaggle/working/lora_output")
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--use_4bit", action="store_true", default=True, help="Enable 4-bit QLoRA (requires bitsandbytes)")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    #logging step = 1
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--eval_file", type=str, default="/kaggle/input/analyst-dataset1/sft_analyst_valid.jsonl")
    
    # 关键修复：兼容 Jupyter/Kaggle notebook
    args = parser.parse_args(args=[])
    
    # 打印参数确认
    print("训练参数：")
    print(args)
    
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
        # 明确的分隔符
        prompt = f"{ex['input'].strip()}\n\n### Answer\n"
        full_text = prompt + ex['output'].strip() + tokenizer.eos_token
        
        tokenized = tokenizer(
            full_text,
            truncation=True,
            max_length=args.max_seq_len,
            padding=False, # 关掉这里的 Padding，移到 DataCollator 做动态 Padding
            add_special_tokens=True
        )
        
        input_ids = tokenized["input_ids"]
        labels = input_ids.copy()

        # --- 核心优化：Mask 掉 Prompt 部分 ---
        # 找到 prompt 的 token 长度，将其对应的 label 设为 -100
        # 注意：这里需要重新 tokenize prompt 来获取长度（或者用简单的查找逻辑）
        tokenized_prompt = tokenizer(
            prompt, 
            truncation=True, 
            max_length=args.max_seq_len,
            add_special_tokens=True
        )
        prompt_len = len(tokenized_prompt["input_ids"])

        # 因为 add_special_tokens=True 会加 BOS，所以 prompt_len 可能包含 BOS
        # 简单的掩码逻辑：
        if prompt_len < len(labels):
            labels[:prompt_len] = [-100] * prompt_len
        else:
            # 如果截断导致 prompt 都没放完，这数据就废了（通常不会）
            labels = [-100] * len(labels)
        '''
        return {
            "input_ids": input_ids,
            "attention_mask": tokenized["attention_mask"],
            "labels": labels
        }
        '''
        result = {
        "input_ids": input_ids,
        "attention_mask": tokenized["attention_mask"],
        "labels": labels
        }
        if "fraud" in ex:
            result["fraud"] = int(ex["fraud"])
        return result
    
    ds_tok = ds.map(tokenize_fn, remove_columns=ds.column_names)
    
    ds_tok_eval = None
    if ds_eval is not None:
        #ds_tok_eval = ds_eval.map(tokenize_fn, remove_columns=ds_eval.column_names)
        ds_tok_eval = ds_eval.map(tokenize_fn, remove_columns=[c for c in ds_eval.column_names if c not in ["fraud"]])

    # =========================
    # Subsample!!!!!!!!!!!
    #Total analyst train: 13500
    #Total analyst validation: 500
    #Total skeptic train: 13500
    #Total skeptic validation: 500
    # =========================
    N_TRAIN = 1500   # Data used for training
    N_EVAL  = 200    # Data used for validation
    
    ds_tok = ds_tok.shuffle(seed=42)
    ds_tok = ds_tok.select(range(min(N_TRAIN, len(ds_tok))))
    
    if ds_tok_eval is not None:
        ds_tok_eval = ds_tok_eval.shuffle(seed=42)
        ds_tok_eval = ds_tok_eval.select(range(min(N_EVAL, len(ds_tok_eval))))
    
    print(f"[Subsample] train={len(ds_tok)} eval={len(ds_tok_eval) if ds_tok_eval is not None else 0}")
    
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
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )

        if prepare_model_for_kbit_training is None:
            raise RuntimeError(
                "prepare_model_for_kbit_training is not available. "
                "Please upgrade peft: pip install -U peft"
            )

        # important for QLoRA stability + memory
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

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
        # Use this when stable
        #target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]

    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    
    # ---- Data collator ----
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
        padding=True
    )
    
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

        # 重要！要画验证曲线必须开启评估
        eval_strategy="steps" if ds_tok_eval is not None else "no",
        eval_steps=args.save_steps if ds_tok_eval else None,
        per_device_eval_batch_size=args.batch_size,
        #Test for this
        prediction_loss_only=True,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok,
        eval_dataset=ds_tok_eval,
        data_collator=data_collator,
        # Is this none???
        compute_metrics=None,
        #Delete this one?
        #preprocess_logits_for_metrics=preprocess_logits_for_metrics if ds_tok_eval else None,
        #Calculate acuracy after how many steps?
        callbacks=[GenEvalCallback(tokenizer, ds_tok_eval, every_steps=50, num_samples=40)] if ds_tok_eval else None,
    )
    
    def safe_interrupt_handler(signum, frame):
        print("\n\n>>> Ctrl+C 检测到，正在紧急保存当前模型... 请稍候...")
        try:
            trainer.save_model()
            trainer.save_state()
            plot_training_history(trainer.state.log_history, args.output_dir)
            print(">>> 模型保存成功！")
        except Exception as e:
            print(f"保存时出错: {e}")
        finally:
            print("程序即将退出...")
            sys.exit(130)

    signal.signal(signal.SIGINT, safe_interrupt_handler)
    # =============================

    print("训练开始... (可随时 Ctrl+C 安全中断并保存曲线)")

    try:
        trainer.train()
    finally:
        # 无论正常结束还是异常，都尝试保存 & 绘图
        print("\n训练结束/中断，最终保存模型与绘制曲线...")
        trainer.save_model()
        trainer.save_state()
        plot_training_history(trainer.state.log_history, args.output_dir)
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"\n✅ LoRA training finished. Saved to: {args.output_dir}\n")

if __name__ == "__main__":
    main()
