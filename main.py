import argparse
import os
from typing import Callable, Dict, Tuple

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from compress import *
from tools import replace_all

# Preferred paths and splits for the two supported instruction datasets.
DATASETS: Dict[str, Dict[str, str]] = {
    "alpaca": {
        "path": "yahma/alpaca-cleaned",
        "train_split": "train[:95%]",
        "eval_split": "train[95%:]",
    },
    "ultrachat": {
        "path": "HuggingFaceH4/ultrachat_200k",
        "train_split": "train_sft[:98%]",
        "eval_split": "train_sft[98%:]",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA fine-tune TinyLlama intermediate (non-chat).")
    parser.add_argument(
        "--wandb",
        type=str,
        default=None,
        help="Weights & Biases run name (enables logging when set).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
        help="HF model identifier for the base (non-chat) TinyLlama.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=tuple(DATASETS.keys()),
        default="alpaca",
        help="Which instruction dataset to use.",
    )
    parser.add_argument(
        "--adapter-output-dir",
        type=str,
        default="./lora/adapters",
        help="Where to save the final LoRA adapters.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./lora",
        help="Training output directory (checkpoints, logs).",
    )
    parser.add_argument(
        "--compressor", type=str,
        default=None,
        choices=["group", "kmeans", "drop", "cpu", "identity"],
        help="Compressor backend to use for activations.",
    )
    parser.add_argument(
        "--per-device-train-batch-size",
        type=int,
        default=4,
        help="Per-device train batch size.",
    )
    parser.add_argument(
        "--per-device-eval-batch-size",
        type=int,
        default=4,
        help="Per-device eval batch size.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=2,
        help="Steps to accumulate gradients before optimizer step.",
    )
    parser.add_argument(
        "--num-train-epochs",
        type=float,
        default=1,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Learning rate.",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.01,
        help="Warmup ratio for the scheduler.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.00,
        help="Weight decay.",
    )
    parser.add_argument(
        "--logging-steps",
        type=int,
        default=1,
        help="Logging frequency in steps.",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=1000,
        help="Checkpoint save frequency.",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=2000,
        help="Checkpoint save frequency.",
    )
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=4,
        help="Max checkpoints to keep.",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Use bfloat16.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Use float16.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=2048,
        help="Max sequence length for tokenization.",
    )
    return parser.parse_args()


def format_alpaca(example: Dict[str, str], tokenizer, max_length: int) -> Dict[str, torch.Tensor]:
    instruction = example["instruction"]
    if example.get("input"):
        prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{example['input']}\n\n### Response:\n{example['output']}"
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{example['output']}"
    prompt = prompt + tokenizer.eos_token
    return tokenizer(prompt, truncation=True, max_length=max_length, padding=False)


def format_ultrachat(example: Dict[str, str], tokenizer, max_length: int) -> Dict[str, torch.Tensor]:
    turns = []
    for msg in example["messages"]:
        role = msg.get("role", "user")
        role = "User" if role == "user" else "Assistant"
        turns.append(f"### {role}:\n{msg['content'].strip()}")
    text = "\n\n".join(turns) + tokenizer.eos_token
    return tokenizer(text, truncation=True, max_length=max_length, padding=False)


def build_formatter(dataset_key: str) -> Callable:
    if dataset_key == "alpaca":
        return format_alpaca
    if dataset_key == "ultrachat":
        return format_ultrachat
    raise ValueError(f"Unsupported dataset key: {dataset_key}")


def get_splits(dataset_key: str) -> Tuple[str, str, str]:
    cfg = DATASETS[dataset_key]
    return cfg["path"], cfg["train_split"], cfg["eval_split"]


def main() -> None:
    # === basic settings ===
    args = parse_args()
    if args.bf16 and args.fp16:
        raise ValueError("Choose only one of bf16 or fp16.")

    if args.wandb:
        os.environ.setdefault("WANDB_PROJECT", "tinyllama-intermediate-lora")
        os.environ.setdefault("WANDB_WATCH", "false")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32)

    # === data preparation ===
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dataset_path, train_split, eval_split = get_splits(args.dataset)
    formatter = build_formatter(args.dataset)

    train_raw = load_dataset(dataset_path, split=train_split)
    eval_raw = load_dataset(dataset_path, split=eval_split)

    train_ds = train_raw.map(
        lambda ex: formatter(ex, tokenizer, args.max_length),
        remove_columns=train_raw.column_names,
    )
    eval_ds = eval_raw.map(
        lambda ex: formatter(ex, tokenizer, args.max_length),
        remove_columns=eval_raw.column_names,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # === model: loading ===
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=dtype,
        attn_implementation="eager",
        device_map="auto" if device == "cuda" else None,
    )
    if device != "cuda":
        model = model.to(device)

    # === model: compress ===
    if args.compressor is not None:
        import modules
        compressor_map = {
            "group": GroupCompressor,
            "kmeans": KMeansCompressor,
            "drop": DropCompressor,
            "cpu": CPUCompressor,
            "identity": IdentityCompressor,
        }
        if args.compressor not in compressor_map:
            raise ValueError(f"Unknown compressor {args.compressor}. Choices: {list(compressor_map.keys())}")
        modules.compressor = compressor_map[args.compressor]

        replace_all(model)

    # === model: lora ===
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.config.use_cache = False

    # === training ===
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        fp16=args.fp16,
        report_to=["wandb"] if args.wandb else [],
        run_name=args.wandb if args.wandb else None,
    )

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
    )

    trainer.train()

    os.makedirs(args.adapter_output_dir, exist_ok=True)
    model.save_pretrained(args.adapter_output_dir)
    print(f"Saved LoRA adapters to {args.adapter_output_dir}")

    metrics = trainer.evaluate()
    print("Final eval metrics:", metrics)


if __name__ == "__main__":
    main()
