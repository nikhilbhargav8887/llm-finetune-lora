"""Verify parity between the merged CPU fp32 model and Colab 4-bit predictions."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = ROOT_DIR / "outputs" / "qlora-adapter"
TEST_PATH = ROOT_DIR / "data" / "test.jsonl"
COLAB_PREDS_PATH = ROOT_DIR / "results" / "predictions_finetuned.jsonl"
EVAL_RESULTS_PATH = ROOT_DIR / "results" / "eval_results.json"
MAX_SEQ_LENGTH = 512
MAX_NEW_TOKENS = 30
NUM_EXAMPLES = 40


def parse_prediction(raw_output: str, valid_labels: set[str]) -> str:
    """Parse {"category": "..."} JSON; return 'invalid' on failure."""
    try:
        parsed = json.loads(raw_output.strip())
    except json.JSONDecodeError:
        return "invalid"
    if not isinstance(parsed, dict):
        return "invalid"
    cat = parsed.get("category")
    if isinstance(cat, str) and cat in valid_labels:
        return cat
    return "invalid"


def main() -> None:
    eval_results = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    valid_labels = set(eval_results["valid_labels"])

    test_records = [
        json.loads(line)
        for _, line in zip(range(NUM_EXAMPLES), TEST_PATH.open("r", encoding="utf-8"))
    ]
    colab_preds = [
        json.loads(line)
        for _, line in zip(range(NUM_EXAMPLES), COLAB_PREDS_PATH.open("r", encoding="utf-8"))
    ]

    print(f"Loading {MODEL_ID} on CPU (torch.float32) and merging {ADAPTER_DIR}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    from_pretrained_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    dtype_kwarg = "dtype" if "dtype" in from_pretrained_params else "torch_dtype"
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        **{dtype_kwarg: torch.float32},
    )
    peft_model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    model = peft_model.merge_and_unload()
    model.to("cpu")
    model.eval()
    if hasattr(model, "generation_config"):
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    agreements = 0
    differences = []

    for idx, (test_rec, colab_rec) in enumerate(
        tqdm(zip(test_records, colab_preds), total=len(test_records), desc="Parity check (CPU)")
    ):
        inputs = tokenizer(
            test_rec["prompt"],
            return_tensors="pt",
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
        ).to("cpu")
        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        raw_out = tokenizer.decode(output_ids[0, input_len:], skip_special_tokens=True)
        cpu_pred = parse_prediction(raw_out, valid_labels)
        colab_pred = colab_rec["predicted_label"]

        if cpu_pred == colab_pred:
            agreements += 1
        else:
            differences.append(
                {
                    "index": idx,
                    "true_label": colab_rec["true_label"],
                    "colab_4bit": colab_pred,
                    "cpu_merged": cpu_pred,
                    "cpu_raw": raw_out.strip(),
                    "snippet": test_rec["text"].replace("\n", " ")[:120],
                }
            )

    rate = agreements / len(test_records) if test_records else 0.0
    print(f"\nParity agreement (CPU fp32 merged vs Colab 4-bit): {agreements}/{len(test_records)} ({rate:.2%})")
    print(f"Differences ({len(differences)}):")
    for diff in differences:
        print(
            f"  [#{diff['index']}] true={diff['true_label']} | "
            f"colab_4bit={diff['colab_4bit']} | cpu_merged={diff['cpu_merged']} | "
            f"raw={diff['cpu_raw']} | text={diff['snippet']}..."
        )


if __name__ == "__main__":
    main()
