"""QLoRA fine-tuning script for support ticket classification using PEFT and TRL."""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "configs" / "train.yaml"
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"


def load_config(path: Path) -> dict[str, Any]:
    """Load training hyperparameters from YAML."""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_kwargs(target_cls: Any, kwargs: dict[str, Any], label: str) -> None:
    """Validate kwargs against a class __init__ signature (and dataclass fields)."""
    sig = inspect.signature(target_cls.__init__)
    params = sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_var_kw and not dataclasses.is_dataclass(target_cls):
        return

    allowed = set(params.keys()) - {"self"}
    if dataclasses.is_dataclass(target_cls):
        allowed |= {f.name for f in dataclasses.fields(target_cls)}

    unsupported = sorted(set(kwargs.keys()) - allowed)
    if unsupported:
        raise ValueError(
            f"Unsupported argument(s) for {label} ({target_cls.__name__}): "
            f"{unsupported}. Check the installed library version."
        )


def load_train_val_datasets(data_dir: Path) -> tuple[Any, Any]:
    """Load only train and validation splits (never test.jsonl)."""
    train_ds = load_dataset(
        "json", data_files=str(data_dir / "train.jsonl"), split="train"
    ).select_columns(["prompt", "completion"])
    val_ds = load_dataset(
        "json", data_files=str(data_dir / "val.jsonl"), split="train"
    ).select_columns(["prompt", "completion"])
    return train_ds, val_ds


def count_trainable_parameters(model: torch.nn.Module) -> dict[str, Any]:
    """Return trainable, total, and percentage of trainable parameters."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = 100.0 * trainable / total if total > 0 else 0.0
    return {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_percent": pct,
    }


def main() -> None:
    cfg = load_config(CONFIG_PATH)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    quant_cfg = cfg["quantization"]
    bnb_kwargs = {
        "load_in_4bit": quant_cfg["load_in_4bit"],
        "bnb_4bit_quant_type": quant_cfg["bnb_4bit_quant_type"],
        "bnb_4bit_use_double_quant": quant_cfg["bnb_4bit_use_double_quant"],
        "bnb_4bit_compute_dtype": compute_dtype,
    }
    validate_kwargs(BitsAndBytesConfig, bnb_kwargs, "BitsAndBytesConfig")
    bnb_config = BitsAndBytesConfig(**bnb_kwargs)

    model_name = cfg["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
        target_modules=lora_cfg["target_modules"],
    )
    model = get_peft_model(model, peft_config)

    param_stats = count_trainable_parameters(model)
    model.print_trainable_parameters()

    train_ds, val_ds = load_train_val_datasets(DATA_DIR)

    report_to = "wandb" if os.environ.get("WANDB_API_KEY") else "none"
    train_cfg = cfg["training"]
    output_dir = str(ROOT_DIR / cfg["output_dir"])

    sft_fields = {f.name for f in dataclasses.fields(SFTConfig)} if dataclasses.is_dataclass(SFTConfig) else set(inspect.signature(SFTConfig.__init__).parameters.keys())
    sft_kwargs: dict[str, Any] = {
        "output_dir": output_dir,
        "max_length": cfg["max_seq_length"],
        "completion_only_loss": True,
        "num_train_epochs": train_cfg["num_train_epochs"],
        "per_device_train_batch_size": train_cfg["per_device_train_batch_size"],
        "per_device_eval_batch_size": train_cfg["per_device_eval_batch_size"],
        "gradient_accumulation_steps": train_cfg["gradient_accumulation_steps"],
        "learning_rate": train_cfg["learning_rate"],
        "lr_scheduler_type": train_cfg["lr_scheduler_type"],
        "seed": cfg["seed"],
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "save_total_limit": train_cfg["save_total_limit"],
        "logging_steps": train_cfg["logging_steps"],
        "report_to": report_to,
    }
    # In transformers >= 5.0, warmup_ratio was removed and warmup_steps accepts a float < 1.0 as a ratio.
    if "warmup_ratio" in sft_fields:
        sft_kwargs["warmup_ratio"] = train_cfg["warmup_ratio"]
    else:
        sft_kwargs["warmup_steps"] = float(train_cfg["warmup_ratio"])

    validate_kwargs(SFTConfig, sft_kwargs, "SFTConfig")
    sft_config = SFTConfig(**sft_kwargs)

    trainer_kwargs = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "processing_class": tokenizer,
    }
    validate_kwargs(SFTTrainer, trainer_kwargs, "SFTTrainer")
    trainer = SFTTrainer(**trainer_kwargs)

    start_time = time.time()
    train_result = trainer.train()
    total_time_sec = time.time() - start_time

    eval_metrics = trainer.evaluate()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"\nTotal training time: {total_time_sec:.2f}s ({total_time_sec / 60:.2f} min)")
    print(f"Final training loss:   {train_result.training_loss:.4f}")
    print(f"Final validation loss: {eval_metrics['eval_loss']:.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_payload = {
        "base_model": model_name,
        "compute_dtype": "bfloat16" if use_bf16 else "float16",
        "report_to": report_to,
        "trainable_parameters": param_stats,
        "total_training_time_seconds": round(total_time_sec, 2),
        "final_training_loss": float(train_result.training_loss),
        "final_validation_loss": float(eval_metrics["eval_loss"]),
        "eval_metrics": {
            k: float(v) if isinstance(v, (int, float)) else v
            for k, v in eval_metrics.items()
        },
        "log_history": trainer.state.log_history,
    }
    log_path = RESULTS_DIR / "train_log.json"
    log_path.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")
    print(f"Saved training log to {log_path}")


if __name__ == "__main__":
    main()
