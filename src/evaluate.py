"""Evaluate base and QLoRA-tuned Qwen2.5-1.5B-Instruct on the held-out test set."""

from __future__ import annotations

import argparse
from collections import Counter
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from peft import PeftModel
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train import detect_compute_dtype, load_config, validate_kwargs  # noqa: E402

ROOT_DIR = SRC_DIR.parent
CONFIG_PATH = ROOT_DIR / "configs" / "train.yaml"
PROMPT_TEMPLATE_PATH = ROOT_DIR / "configs" / "prompt_template.txt"
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
MAX_NEW_TOKENS = 30


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for test-set evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate base vs QLoRA model on test.jsonl.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of test examples (e.g., --limit 20 for a smoke test).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for greedy generation (default: 16).",
    )
    return parser.parse_args()


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load records from a JSONL file."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def get_valid_labels(train_path: Path) -> list[str]:
    """Build sorted list of valid category labels from training data."""
    labels = set()
    with train_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cat = json.loads(rec["completion"])["category"]
            labels.add(cat)
    return sorted(labels)


def parse_prediction(raw_output: str, valid_labels_set: set[str]) -> tuple[str, bool]:
    """Parse model output as {"category": "..."} JSON; return (label_or_invalid, is_valid_json)."""
    text = raw_output.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return "invalid", False

    if not isinstance(parsed, dict):
        return "invalid", False

    category = parsed.get("category")
    if isinstance(category, str) and category in valid_labels_set:
        return category, True
    return "invalid", True


def generate_predictions(
    model: torch.nn.Module,
    tokenizer: Any,
    records: list[dict[str, Any]],
    valid_labels: list[str],
    prompt_template: str,
    max_seq_length: int,
    batch_size: int,
    desc: str,
) -> list[dict[str, Any]]:
    """Run batched greedy generation with left padding and parse JSON predictions."""
    valid_labels_set = set(valid_labels)
    categories_str = ", ".join(valid_labels)
    prompts = [
        rec.get("prompt")
        or prompt_template.format(categories=categories_str, ticket_text=rec["text"])
        for rec in records
    ]

    model.eval()
    device = next(model.parameters()).device
    results: list[dict[str, Any]] = []

    for start in tqdm(range(0, len(prompts), batch_size), desc=desc):
        batch_prompts = prompts[start : start + batch_size]
        batch_records = records[start : start + batch_size]

        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_length,
        ).to(device)

        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated_ids = output_ids[:, input_len:]
        decoded_outputs = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

        for rec, raw_out in zip(batch_records, decoded_outputs):
            true_label = json.loads(rec["completion"])["category"]
            pred_label, is_valid_json = parse_prediction(raw_out, valid_labels_set)
            results.append(
                {
                    "text": rec["text"],
                    "true_label": true_label,
                    "predicted_label": pred_label,
                    "is_valid_json": is_valid_json,
                    "raw_output": raw_out,
                }
            )

    return results


def save_predictions_jsonl(predictions: list[dict[str, Any]], path: Path) -> None:
    """Write raw predictions to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in predictions:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def compute_metrics(
    predictions: list[dict[str, Any]], valid_labels: list[str]
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted F1, JSON validity rate, and per-class metrics."""
    true_labels = [p["true_label"] for p in predictions]
    pred_labels = [p["predicted_label"] for p in predictions]
    json_valid_count = sum(1 for p in predictions if p["is_valid_json"])
    invalid_pred_count = sum(1 for p in pred_labels if p == "invalid")

    acc = float(accuracy_score(true_labels, pred_labels))
    macro_f1 = float(
        f1_score(true_labels, pred_labels, labels=valid_labels, average="macro", zero_division=0)
    )
    weighted_f1 = float(
        f1_score(true_labels, pred_labels, labels=valid_labels, average="weighted", zero_division=0)
    )
    report = classification_report(
        true_labels,
        pred_labels,
        labels=valid_labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(true_labels, pred_labels, labels=valid_labels)

    return {
        "num_examples": len(predictions),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "json_validity_rate": json_valid_count / len(predictions) if predictions else 0.0,
        "invalid_prediction_count": invalid_pred_count,
        "per_class": {
            lbl: {
                "precision": float(report[lbl]["precision"]),
                "recall": float(report[lbl]["recall"]),
                "f1_score": float(report[lbl]["f1-score"]),
                "support": int(report[lbl]["support"]),
            }
            for lbl in valid_labels
        },
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix_plot(
    cm: np.ndarray, labels: list[str], invalid_count: int, out_path: Path
) -> None:
    """Save the fine-tuned model confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(11, 9))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, values_format="d", colorbar=True)
    title = "QLoRA Fine-Tuned Qwen2.5-1.5B Confusion Matrix (Test Set)"
    if invalid_count > 0:
        title += f" (excluded {invalid_count} invalid predictions)"
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_comparison_table(
    baseline_metrics: dict[str, Any],
    base_metrics: dict[str, Any],
    ft_metrics: dict[str, Any],
) -> str:
    """Build a markdown comparison table for all three models."""
    rows = [
        (
            "TF-IDF + LogisticRegression",
            baseline_metrics["accuracy"],
            baseline_metrics["macro_f1"],
            baseline_metrics["weighted_f1"],
            "N/A",
        ),
        (
            "Qwen2.5-1.5B-Instruct (Base, Zero-Shot)",
            base_metrics["accuracy"],
            base_metrics["macro_f1"],
            base_metrics["weighted_f1"],
            f"{base_metrics['json_validity_rate']:.4f}",
        ),
        (
            "Qwen2.5-1.5B-Instruct (QLoRA Fine-Tuned)",
            ft_metrics["accuracy"],
            ft_metrics["macro_f1"],
            ft_metrics["weighted_f1"],
            f"{ft_metrics['json_validity_rate']:.4f}",
        ),
    ]
    lines = [
        "# Model Comparison (Test Set)",
        "",
        "| Model | Accuracy | Macro F1 | Weighted F1 | JSON Validity Rate |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for name, acc, mf1, wf1, jval in rows:
        lines.append(f"| {name} | {acc:.4f} | {mf1:.4f} | {wf1:.4f} | {jval} |")
    lines.append("")
    return "\n".join(lines)


def build_error_analysis(
    predictions: list[dict[str, Any]], max_examples: int = 15
) -> str:
    """Summarize most common confusions and list up to 15 misclassified test examples."""
    errors = [p for p in predictions if p["true_label"] != p["predicted_label"]]
    pair_counts = Counter((p["true_label"], p["predicted_label"]) for p in errors)

    lines = [
        "# Fine-Tuned Model Error Analysis (Test Set)",
        "",
        f"- **Total evaluated:** {len(predictions)}",
        f"- **Total misclassified:** {len(errors)}",
        "",
        "## Most Common Confusions (True -> Predicted)",
        "",
    ]
    if pair_counts:
        for (true_lbl, pred_lbl), count in pair_counts.most_common(10):
            lines.append(f"- `{true_lbl}` -> `{pred_lbl}`: {count}")
    else:
        lines.append("- None (0 errors).")

    lines.extend(["", f"## Sample Misclassified Examples (up to {max_examples})", ""])
    for idx, err in enumerate(errors[:max_examples], start=1):
        snippet = err["text"].replace("\n", " ").strip()
        if len(snippet) > 400:
            snippet = snippet[:400] + "..."
        lines.extend(
            [
                f"### Example {idx}",
                f"- **True label:** `{err['true_label']}`",
                f"- **Predicted label:** `{err['predicted_label']}`",
                f"- **Raw output:** `{err['raw_output'].strip()}`",
                f"- **Ticket text:** {snippet}",
                "",
            ]
        )

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    cfg = load_config(CONFIG_PATH)
    prompt_template = PROMPT_TEMPLATE_PATH.read_text(encoding="utf-8").strip()

    gpu_name, (major, minor), use_bf16, compute_dtype = detect_compute_dtype()
    dtype_label = "bf16" if use_bf16 else "fp16"
    print(f"GPU: {gpu_name} | Compute capability: {major}.{minor} | Chosen dtype: {dtype_label}")

    valid_labels = get_valid_labels(DATA_DIR / "train.jsonl")
    test_records = load_jsonl(DATA_DIR / "test.jsonl", limit=args.limit)
    print(f"Loaded {len(test_records)} test examples across {len(valid_labels)} valid labels.")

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
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    from_pretrained_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    dtype_kwarg = "dtype" if "dtype" in from_pretrained_params else "torch_dtype"
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        **{dtype_kwarg: compute_dtype},
    )
    if hasattr(base_model, "generation_config"):
        base_model.generation_config.temperature = None
        base_model.generation_config.top_p = None
        base_model.generation_config.top_k = None

    # (a) Base model zero-shot evaluation
    base_preds = generate_predictions(
        model=base_model,
        tokenizer=tokenizer,
        records=test_records,
        valid_labels=valid_labels,
        prompt_template=prompt_template,
        max_seq_length=cfg["max_seq_length"],
        batch_size=args.batch_size,
        desc="Evaluating base model (zero-shot)",
    )
    base_metrics = compute_metrics(base_preds, valid_labels)
    save_predictions_jsonl(base_preds, RESULTS_DIR / "predictions_base.jsonl")

    # (b) Fine-tuned LoRA adapter evaluation
    adapter_dir = ROOT_DIR / cfg["output_dir"]
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    if hasattr(peft_model, "generation_config"):
        peft_model.generation_config.temperature = None
        peft_model.generation_config.top_p = None
        peft_model.generation_config.top_k = None

    ft_preds = generate_predictions(
        model=peft_model,
        tokenizer=tokenizer,
        records=test_records,
        valid_labels=valid_labels,
        prompt_template=prompt_template,
        max_seq_length=cfg["max_seq_length"],
        batch_size=args.batch_size,
        desc="Evaluating QLoRA fine-tuned model",
    )
    ft_metrics = compute_metrics(ft_preds, valid_labels)
    save_predictions_jsonl(ft_preds, RESULTS_DIR / "predictions_finetuned.jsonl")

    # Load TF-IDF baseline metrics
    baseline_json = json.loads(
        (RESULTS_DIR / "baseline_tfidf.json").read_text(encoding="utf-8")
    )
    baseline_test = baseline_json["test_metrics"]

    comparison_md = build_comparison_table(baseline_test, base_metrics, ft_metrics)
    error_analysis_md = build_error_analysis(ft_preds, max_examples=15)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "comparison_table.md").write_text(comparison_md, encoding="utf-8")
    (RESULTS_DIR / "error_analysis.md").write_text(error_analysis_md, encoding="utf-8")
    save_confusion_matrix_plot(
        np.array(ft_metrics["confusion_matrix"]),
        valid_labels,
        ft_metrics["invalid_prediction_count"],
        RESULTS_DIR / "finetuned_confusion_matrix.png",
    )

    eval_payload = {
        "base_model": model_name,
        "adapter_dir": str(cfg["output_dir"]),
        "gpu_name": gpu_name,
        "compute_capability": f"{major}.{minor}",
        "compute_dtype": dtype_label,
        "limit": args.limit,
        "valid_labels": valid_labels,
        "models": {
            "tfidf_baseline": baseline_test,
            "base_zero_shot": base_metrics,
            "finetuned_qlora": ft_metrics,
        },
    }
    (RESULTS_DIR / "eval_results.json").write_text(
        json.dumps(eval_payload, indent=2), encoding="utf-8"
    )

    print("\n" + comparison_md)
    print(f"Saved results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
