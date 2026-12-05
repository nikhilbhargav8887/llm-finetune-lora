"""Prepare and format the customer support ticket dataset for LoRA fine-tuning."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

DATASET_NAME = "Tobi-Bueck/customer-support-tickets"
RANDOM_SEED = 42
MAX_EXAMPLES_PER_CLASS = 625  # 10 classes * 625 * 0.8 <= 5,000 training examples

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CONFIGS_DIR = ROOT_DIR / "configs"
RESULTS_DIR = ROOT_DIR / "results"
PROMPT_TEMPLATE_PATH = CONFIGS_DIR / "prompt_template.txt"


def load_and_clean_dataset() -> tuple[pd.DataFrame, dict[str, int]]:
    """Load English tickets, combine subject + body, clean whitespace, and deduplicate."""
    raw_ds = load_dataset(DATASET_NAME, split="train")
    df = raw_ds.to_pandas()
    stats: dict[str, int] = {"raw_total": len(df)}

    # Keep English subset only
    df = df[df["language"] == "en"].copy()
    stats["english_rows"] = len(df)

    # Build combined ticket text from subject + body
    subjects = df["subject"].fillna("").astype(str).str.strip()
    bodies = df["body"].fillna("").astype(str).str.strip()

    def combine_text(subj: str, body: str) -> str:
        if subj and body:
            return f"Subject: {subj}\n\n{body}"
        return subj or body

    df["text"] = [combine_text(s, b) for s, b in zip(subjects, bodies)]
    df["label"] = df["queue"].fillna("").astype(str).str.strip()
    df = df[["text", "label"]]

    # Drop empty rows
    df = df[(df["text"] != "") & (df["label"] != "")].copy()
    stats["after_drop_empty"] = len(df)

    # Drop exact duplicate texts BEFORE splitting to prevent train/val/test leakage
    df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    stats["after_dedup"] = len(df)

    return df, stats


def balance_dataset(df: pd.DataFrame, max_per_class: int, seed: int) -> pd.DataFrame:
    """Cap each class at max_per_class examples so classes stay balanced."""
    sampled_parts = []
    for _, group in df.groupby("label", sort=True):
        if len(group) > max_per_class:
            sampled_parts.append(group.sample(n=max_per_class, random_state=seed))
        else:
            sampled_parts.append(group)
    balanced = pd.concat(sampled_parts, ignore_index=True)
    return balanced.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 80% train / 10% val / 10% test split."""
    train_df, temp_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["label"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["label"],
        random_state=seed,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def verify_no_leakage(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> dict[str, int]:
    """Verify no exact ticket text appears in more than one split."""
    train_texts = set(train_df["text"])
    val_texts = set(val_df["text"])
    test_texts = set(test_df["text"])

    overlaps = {
        "train_val": len(train_texts & val_texts),
        "train_test": len(train_texts & test_texts),
        "val_test": len(val_texts & test_texts),
    }
    assert all(v == 0 for v in overlaps.values()), f"Leakage detected: {overlaps}"
    return overlaps


def format_examples(
    df: pd.DataFrame, template: str, categories_str: str
) -> list[dict[str, str]]:
    """Format each row into instruction prompt + JSON completion."""
    records = []
    for row in df.itertuples(index=False):
        prompt = template.format(
            categories=categories_str,
            ticket_text=row.text,
        )
        completion = json.dumps({"category": row.label}, ensure_ascii=False)
        records.append(
            {
                "prompt": prompt,
                "completion": completion,
                "label": row.label,
                "text": row.text,
            }
        )
    return records


def save_jsonl(records: list[dict[str, str]], path: Path) -> None:
    """Write records to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_summary_markdown(
    clean_stats: dict[str, int],
    balanced_total: int,
    splits: dict[str, pd.DataFrame],
    overlaps: dict[str, int],
    categories: list[str],
) -> str:
    """Build a markdown summary of the prepared dataset."""
    lines = [
        "# Dataset Summary",
        "",
        f"- **Source:** `{DATASET_NAME}` (`language == \"en\"`, license: `cc-by-nc-4.0`)",
        f"- **Raw rows (all languages):** {clean_stats['raw_total']:,}",
        f"- **English rows:** {clean_stats['english_rows']:,}",
        f"- **After dropping empty rows:** {clean_stats['after_drop_empty']:,}",
        f"- **After deduplicating exact texts:** {clean_stats['after_dedup']:,}",
        f"- **After capping at {MAX_EXAMPLES_PER_CLASS} examples per class:** {balanced_total:,}",
        f"- **Number of classes:** {len(categories)}",
        f"- **Leakage check (exact text overlap):** train/val = {overlaps['train_val']}, "
        f"train/test = {overlaps['train_test']}, val/test = {overlaps['val_test']}",
        "",
        "## Split Sizes & Average Text Length",
        "",
        "| Split | Examples | Avg Length (chars) | Avg Length (words) |",
        "| :--- | ---: | ---: | ---: |",
    ]

    for split_name, sdf in splits.items():
        avg_chars = sdf["text"].str.len().mean()
        avg_words = sdf["text"].str.split().str.len().mean()
        lines.append(
            f"| `{split_name}` | {len(sdf):,} | {avg_chars:.1f} | {avg_words:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Class Distribution per Split",
            "",
            "| Category | Train | Validation | Test | Total |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )

    train_counts = splits["train"]["label"].value_counts()
    val_counts = splits["val"]["label"].value_counts()
    test_counts = splits["test"]["label"].value_counts()

    for cat in categories:
        tr = int(train_counts.get(cat, 0))
        va = int(val_counts.get(cat, 0))
        te = int(test_counts.get(cat, 0))
        lines.append(f"| {cat} | {tr:,} | {va:,} | {te:,} | {tr + va + te:,} |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    template = PROMPT_TEMPLATE_PATH.read_text(encoding="utf-8").strip()

    df, clean_stats = load_and_clean_dataset()
    df_balanced = balance_dataset(
        df, max_per_class=MAX_EXAMPLES_PER_CLASS, seed=RANDOM_SEED
    )

    categories = sorted(df_balanced["label"].unique().tolist())
    categories_str = ", ".join(categories)

    train_df, val_df, test_df = split_dataset(df_balanced, seed=RANDOM_SEED)
    overlaps = verify_no_leakage(train_df, val_df, test_df)

    splits = {"train": train_df, "val": val_df, "test": test_df}
    formatted_splits = {}
    for name, sdf in splits.items():
        records = format_examples(sdf, template, categories_str)
        formatted_splits[name] = records
        save_jsonl(records, DATA_DIR / f"{name}.jsonl")

    summary_md = build_summary_markdown(
        clean_stats=clean_stats,
        balanced_total=len(df_balanced),
        splits=splits,
        overlaps=overlaps,
        categories=categories,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "data_summary.md").write_text(summary_md, encoding="utf-8")

    print(summary_md)
    print("\n=== 3 Sample Formatted Examples (from train.jsonl) ===")
    for i, sample in enumerate(formatted_splits["train"][:3], start=1):
        print(f"\n--- Sample {i} ---")
        print("PROMPT:\n" + sample["prompt"])
        print("COMPLETION:\n" + sample["completion"])


if __name__ == "__main__":
    main()
