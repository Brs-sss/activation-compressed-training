import argparse
import os
import math
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model

from compress import IdentityCompressor, CPUCompressor, KMeansCompressor, GroupCompressor, DropCompressor
from tools import replace_all


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wandb", type=str,
        default=None,
        help="Enable Weights & Biases logging.",
    )
    parser.add_argument(
        "--model-name", type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="HF model identifier to fine-tune.",
    )
    parser.add_argument(
        "--dataset-name", type=str,
        default="yahma/alpaca-cleaned",
        help="HF dataset to use.",
    )
    parser.add_argument(
        "--adapter-output-dir", type=str,
        default="./tinyllama_lora_act_compressed_adapters",
        help="Where to save LoRA adapters.",
    )
    parser.add_argument(
        "--output-dir", type=str,
        default="./tinyllama_lora_act_compressed",
        help="Training output directory (checkpoints, logs).",
    )
    parser.add_argument(
        "--compressor", type=str,
        default=None,
        choices=["group", "kmeans", "drop", "cpu", "identity"],
        help="Compressor backend to use for activations.",
    )
    parser.add_argument(
        "--per-device-train-batch-size", type=int,
        default=4,
        help="Per-device train batch size.",
    )
    parser.add_argument(
        "--per-device-eval-batch-size", type=int,
        default=1,
        help="Per-device eval batch size.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps", type=int,
        default=2,
        help="Steps to accumulate gradients before optimizer step.",
    )
    parser.add_argument(
        "--num-train-epochs", type=float,
        default=1,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--learning-rate", type=float,
        default=2e-4,
        help="Learning rate.",
    )
    parser.add_argument(
        "--weight-decay", type=float,
        default=0.01,
        help="Weight decay.",
    )
    parser.add_argument(
        "--logging-steps", type=int,
        default=2,
        help="Logging frequency in steps.",
    )
    parser.add_argument(
        "--save-steps", type=int,
        default=1000,
        help="Checkpoint save frequency.",
    )
    parser.add_argument(
        "--save-total-limit", type=int,
        default=2,
        help="Max checkpoints to keep.",
    )
    parser.add_argument(
        "--bf16", action="store_true",
        help="Use bfloat16.",
    )
    parser.add_argument(
        "--fp16", action="store_true",
        help="Use float16.",
    )
    return parser.parse_args()


def format_example(example, tokenizer, max_length=1024):
    if "messages" in example:
        messages = example["messages"]
    elif "instruction" in example and "output" in example:
        prompt = example["instruction"]
        if example.get("input"):
            prompt = f"{prompt}\n{example['input']}"
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": example["output"]},
        ]
    else:
        raise ValueError("Unsupported example format: expected ultrachat 'messages' or alpaca 'instruction/output'.")

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    tokenized = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    return tokenized


def main(args):
    model_name = args.model_name
    dataset_name = args.dataset_name
    adapter_output_dir = args.adapter_output_dir
    if args.bf16 and args.fp16:
        raise ValueError("Choose only one of bf16 or fp16.")
    model_dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32)
    if args.wandb:
        os.environ.setdefault("WANDB_PROJECT", "tinyllama-lora-act-compressed")
        os.environ.setdefault("WANDB_WATCH", "false")

    # ---------------- tokenizer ----------------
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ---------------- dataset (small subset for a quick run) ----------------
    train_raw = load_dataset(dataset_name, split="train[:90%]")
    eval_raw = load_dataset(dataset_name, split="train[5%:]")

    train_ds = train_raw.map(
        lambda ex: format_example(ex, tokenizer),
        remove_columns=train_raw.column_names,
    )
    eval_ds = eval_raw.map(
        lambda ex: format_example(ex, tokenizer),
        remove_columns=eval_raw.column_names,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # ---------------- model ----------------
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=model_dtype,
        attn_implementation="eager"
    ).cuda()

    # 3.1: replace base linear layers so that their activations are compressed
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

    # 3.2: attach LoRA on the same modules
    NAMES_TO_WRAP = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    }
    lora_config = LoraConfig(
        r=4,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(NAMES_TO_WRAP),
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # for gradient checkpointing compatibility
    model.config.use_cache = False

    # ---------------- training args ----------------
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        eval_strategy="no",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        fp16=args.fp16,
        report_to=["wandb"] if args.wandb else [],
        run_name=args.wandb if args.wandb else None,
    )

    # ---------------- metrics: CE + perplexity ----------------
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        logits = torch.tensor(logits)
        labels = torch.tensor(labels)

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        ppl = math.exp(loss.item())
        return {
            "eval_loss_ce": loss.item(),
            "eval_perplexity": ppl,
        }

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    
    # save only the LoRA adapters (lightweight)
    os.makedirs(adapter_output_dir, exist_ok=True)
    model.save_pretrained(adapter_output_dir)
    print(f"Saved LoRA adapters to {adapter_output_dir}")

    # evaluation
    metrics = trainer.evaluate()
    print("Final eval metrics:", metrics)


if __name__ == "__main__":
    args = parse_args()
    main(args)
