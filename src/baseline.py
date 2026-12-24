"""Train and evaluate a TF-IDF + Logistic Regression baseline on support tickets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
C_GRID = [0.1, 1.0, 10.0, 30.0, 100.0]
RANDOM_SEED = 42


def load_jsonl_split(path: Path) -> tuple[list[str], list[str]]:
    """Load ticket texts and parsed JSON category labels from a JSONL file."""
    texts: list[str] = []
    labels: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            texts.append(record["text"])
            parsed_completion = json.loads(record["completion"])
            labels.append(parsed_completion["category"])
    return texts, labels


def build_pipeline(c_value: float) -> Pipeline:
    """Create a TF-IDF (1-2 ngrams) + balanced LogisticRegression pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def select_best_c(
    train_texts: list[str],
    train_labels: list[str],
    val_texts: list[str],
    val_labels: list[str],
) -> tuple[float, Pipeline, list[dict[str, float]]]:
    """Fit models on train for each C and pick the best one by validation macro F1."""
    val_results: list[dict[str, float]] = []
    best_c = C_GRID[0]
    best_pipeline: Pipeline | None = None
    best_val_macro_f1 = -1.0

    for c_val in C_GRID:
        pipeline = build_pipeline(c_val)
        pipeline.fit(train_texts, train_labels)
        val_preds = pipeline.predict(val_texts)
        val_acc = float(accuracy_score(val_labels, val_preds))
        val_macro_f1 = float(f1_score(val_labels, val_preds, average="macro"))
        val_weighted_f1 = float(f1_score(val_labels, val_preds, average="weighted"))

        val_results.append(
            {
                "C": c_val,
                "accuracy": val_acc,
                "macro_f1": val_macro_f1,
                "weighted_f1": val_weighted_f1,
            }
        )
        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_c = c_val
            best_pipeline = pipeline

    assert best_pipeline is not None
    return best_c, best_pipeline, val_results


def extract_top_confusions(
    cm: np.ndarray, labels: list[str], top_k: int = 10
) -> list[dict[str, Any]]:
    """Return the most frequent off-diagonal (true -> predicted) confusions."""
    pairs: list[dict[str, Any]] = []
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            if i == j:
                continue
            count = int(cm[i, j])
            if count > 0:
                pairs.append(
                    {
                        "true": true_label,
                        "predicted": pred_label,
                        "count": count,
                    }
                )
    pairs.sort(key=lambda x: x["count"], reverse=True)
    return pairs[:top_k]


def save_confusion_matrix_plot(
    cm: np.ndarray, labels: list[str], out_path: Path
) -> None:
    """Save a formatted confusion matrix heatmap to PNG."""
    fig, ax = plt.subplots(figsize=(11, 9))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, values_format="d", colorbar=True)
    ax.set_title("TF-IDF + LogisticRegression Confusion Matrix (Test Set)")
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    train_texts, train_labels = load_jsonl_split(DATA_DIR / "train.jsonl")
    val_texts, val_labels = load_jsonl_split(DATA_DIR / "val.jsonl")
    test_texts, test_labels = load_jsonl_split(DATA_DIR / "test.jsonl")

    best_c, best_model, val_results = select_best_c(
        train_texts, train_labels, val_texts, val_labels
    )

    print("=== Validation Grid Search ===")
    for row in val_results:
        print(
            f"C={row['C']:<4} | val_acc={row['accuracy']:.4f} "
            f"| val_macro_f1={row['macro_f1']:.4f} | val_weighted_f1={row['weighted_f1']:.4f}"
        )
    print(f"\nSelected best C={best_c} based on validation macro F1.\n")

    # Single evaluation on the test set
    test_preds = best_model.predict(test_texts)
    labels_sorted = sorted(set(train_labels))

    test_acc = float(accuracy_score(test_labels, test_preds))
    test_macro_f1 = float(f1_score(test_labels, test_preds, average="macro"))
    test_weighted_f1 = float(f1_score(test_labels, test_preds, average="weighted"))
    report_dict = classification_report(
        test_labels,
        test_preds,
        labels=labels_sorted,
        output_dict=True,
        zero_division=0,
    )
    report_str = classification_report(
        test_labels,
        test_preds,
        labels=labels_sorted,
        digits=4,
        zero_division=0,
    )

    cm = confusion_matrix(test_labels, test_preds, labels=labels_sorted)
    top_confusions = extract_top_confusions(cm, labels_sorted, top_k=10)

    print("=== Test Set Results ===")
    print(f"Accuracy:    {test_acc:.4f}")
    print(f"Macro F1:    {test_macro_f1:.4f}")
    print(f"Weighted F1: {test_weighted_f1:.4f}\n")
    print(report_str)

    print("=== Top Confused Pairs (True -> Predicted) ===")
    for pair in top_confusions:
        print(f"  {pair['true']} -> {pair['predicted']}: {pair['count']}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = RESULTS_DIR / "baseline_confusion_matrix.png"
    save_confusion_matrix_plot(cm, labels_sorted, cm_path)

    metrics_payload = {
        "model": "TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=2) + LogisticRegression(class_weight='balanced', max_iter=1000)",
        "best_C": best_c,
        "validation_results": val_results,
        "test_metrics": {
            "accuracy": test_acc,
            "macro_f1": test_macro_f1,
            "weighted_f1": test_weighted_f1,
            "per_class": {
                lbl: {
                    "precision": float(report_dict[lbl]["precision"]),
                    "recall": float(report_dict[lbl]["recall"]),
                    "f1_score": float(report_dict[lbl]["f1-score"]),
                    "support": int(report_dict[lbl]["support"]),
                }
                for lbl in labels_sorted
            },
        },
        "labels": labels_sorted,
        "confusion_matrix": cm.tolist(),
        "top_confusions": top_confusions,
    }
    json_path = RESULTS_DIR / "baseline_tfidf.json"
    json_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "tfidf.joblib"
    joblib.dump(best_model, model_path)

    print(f"\nSaved confusion matrix to {cm_path}")
    print(f"Saved metrics to {json_path}")
    print(f"Saved TF-IDF pipeline to {model_path}")


if __name__ == "__main__":
    main()
