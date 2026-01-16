import os
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="TencentARC/LLaMA-Pro-8B")
    parser.add_argument("--lora_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype="auto", device_map="cpu")

    model = PeftModel.from_pretrained(model, args.lora_dir)
    model = model.merge_and_unload()

    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print(f"Merged model saved to: {args.out_dir}")

if __name__ == "__main__":
    main()
