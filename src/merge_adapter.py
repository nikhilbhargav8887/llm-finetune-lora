"""Dequantize 4-bit base model to fp16, merge QLoRA adapter, and verify parity."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate import (  # noqa: E402
    compute_metrics,
    generate_predictions,
    get_valid_labels,
    load_jsonl,
    save_predictions_jsonl,
)
from train import detect_compute_dtype, load_config, validate_kwargs  # noqa: E402

ROOT_DIR = SRC_DIR.parent
CONFIG_PATH = ROOT_DIR / "configs" / "train.yaml"
PROMPT_TEMPLATE_PATH = ROOT_DIR / "configs" / "prompt_template.txt"
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
MERGED_DIR = ROOT_DIR / "outputs" / "merged-fp16"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Dequantize 4-bit base, merge QLoRA adapter to fp16, and evaluate."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of test examples (e.g., --limit 40).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for greedy generation (default: 16).",
    )
    return parser.parse_args()


def dir_size_mb(path: Path) -> float:
    """Return total size of files in a directory in megabytes."""
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total_bytes / (1024 * 1024)


def compare_with_colab_4bit(
    merged_preds: list[dict[str, Any]],
    colab_preds: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare merged fp16 predictions against Colab 4-bit predictions."""
    n = min(len(merged_preds), len(colab_preds))
    agreements_all = 0
    agreements_first_40 = 0
    first_40_n = min(40, n)
    differences: list[dict[str, Any]] = []

    for idx in range(n):
        m_pred = merged_preds[idx]["predicted_label"]
        c_pred = colab_preds[idx]["predicted_label"]
        if m_pred == c_pred:
            agreements_all += 1
            if idx < first_40_n:
                agreements_first_40 += 1
        else:
            differences.append(
                {
                    "index": idx,
                    "true_label": merged_preds[idx]["true_label"],
                    "colab_4bit": c_pred,
                    "merged_fp16": m_pred,
                    "snippet": merged_preds[idx]["text"].replace("\n", " ")[:120],
                }
            )

    return {
        "total_compared": n,
        "agreements_all": agreements_all,
        "agreement_rate_all": agreements_all / n if n > 0 else 0.0,
        "first_40_compared": first_40_n,
        "agreements_first_40": agreements_first_40,
        "agreement_rate_first_40": agreements_first_40 / first_40_n if first_40_n > 0 else 0.0,
        "differences": differences,
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(CONFIG_PATH)
    prompt_template = PROMPT_TEMPLATE_PATH.read_text(encoding="utf-8").strip()

    gpu_name, (major, minor), use_bf16, compute_dtype = detect_compute_dtype()
    dtype_label = "bf16" if use_bf16 else "fp16"
    print(f"GPU: {gpu_name} | Compute capability: {major}.{minor} | Chosen dtype: {dtype_label}")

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
    adapter_dir = ROOT_DIR / cfg["output_dir"]

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    from_pretrained_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    dtype_kwarg = "dtype" if "dtype" in from_pretrained_params else "torch_dtype"

    print(f"Loading {model_name} in 4-bit NF4...")
    model_4bit = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        **{dtype_kwarg: compute_dtype},
    )

    print(f"Dequantizing 4-bit base model to {dtype_label}...")
    model_dequant = model_4bit.dequantize(dtype=compute_dtype)

    print(f"Attaching LoRA adapter from {adapter_dir} and merging...")
    peft_model = PeftModel.from_pretrained(model_dequant, str(adapter_dir))
    merged_model = peft_model.merge_and_unload()

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged model (safetensors) to {MERGED_DIR}...")
    merged_model.save_pretrained(str(MERGED_DIR), safe_serialization=True)
    tokenizer.save_pretrained(str(MERGED_DIR))

    merged_size_mb = dir_size_mb(MERGED_DIR)
    print(f"Saved {MERGED_DIR} ({merged_size_mb:.1f} MB / {merged_size_mb / 1024:.2f} GB)")

    # Free memory before reloading clean fp16 model
    del model_4bit, model_dequant, peft_model, merged_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\nReloading {MERGED_DIR} in plain {dtype_label} (no quantization)...")
    reloaded_model = AutoModelForCausalLM.from_pretrained(
        str(MERGED_DIR),
        device_map="auto",
        **{dtype_kwarg: compute_dtype},
    )
    if hasattr(reloaded_model, "generation_config"):
        reloaded_model.generation_config.temperature = None
        reloaded_model.generation_config.top_p = None
        reloaded_model.generation_config.top_k = None

    valid_labels = get_valid_labels(DATA_DIR / "train.jsonl")
    test_records = load_jsonl(DATA_DIR / "test.jsonl", limit=args.limit)
    print(f"Evaluating merged model on {len(test_records)} test examples...")

    merged_preds = generate_predictions(
        model=reloaded_model,
        tokenizer=tokenizer,
        records=test_records,
        valid_labels=valid_labels,
        prompt_template=prompt_template,
        max_seq_length=cfg["max_seq_length"],
        batch_size=args.batch_size,
        desc="Evaluating merged fp16 model",
    )
    merged_metrics = compute_metrics(merged_preds, valid_labels)
    save_predictions_jsonl(merged_preds, RESULTS_DIR / "predictions_merged.jsonl")

    colab_preds = load_jsonl(RESULTS_DIR / "predictions_finetuned.jsonl", limit=args.limit)
    parity = compare_with_colab_4bit(merged_preds, colab_preds)

    print("\n=== Merged fp16 Model Test Results ===")
    print(f"Accuracy:           {merged_metrics['accuracy']:.4f}")
    print(f"Macro F1:           {merged_metrics['macro_f1']:.4f}")
    print(f"Weighted F1:        {merged_metrics['weighted_f1']:.4f}")
    print(f"JSON Validity Rate: {merged_metrics['json_validity_rate']:.4f}")

    print("\n=== Parity vs Colab 4-bit (predictions_finetuned.jsonl) ===")
    print(
        f"All ({parity['total_compared']}):      "
        f"{parity['agreements_all']}/{parity['total_compared']} "
        f"({parity['agreement_rate_all']:.2%})"
    )
    print(
        f"First 40 ({parity['first_40_compared']}): "
        f"{parity['agreements_first_40']}/{parity['first_40_compared']} "
        f"({parity['agreement_rate_first_40']:.2%})"
    )
    print(f"Differences ({len(parity['differences'])}):")
    for diff in parity["differences"]:
        print(
            f"  [#{diff['index']}] true={diff['true_label']} | "
            f"colab_4bit={diff['colab_4bit']} | merged_fp16={diff['merged_fp16']} | "
            f"text={diff['snippet']}..."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_payload = {
        "base_model": model_name,
        "adapter_dir": str(cfg["output_dir"]),
        "merged_dir": str(MERGED_DIR.relative_to(ROOT_DIR)),
        "merged_size_mb": round(merged_size_mb, 2),
        "gpu_name": gpu_name,
        "compute_capability": f"{major}.{minor}",
        "compute_dtype": dtype_label,
        "limit": args.limit,
        "metrics": merged_metrics,
        "parity_vs_colab_4bit": parity,
    }
    out_json = RESULTS_DIR / "eval_merged.json"
    out_json.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json} and {RESULTS_DIR / 'predictions_merged.jsonl'}")


if __name__ == "__main__":
    main()
