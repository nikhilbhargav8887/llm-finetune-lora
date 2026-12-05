# LLM Fine-Tuning (LoRA/QLoRA) for Support Ticket Classification

## Problem

_TODO: Define the support ticket classification problem, target categories, and business/evaluation goals._

## Dataset

- **Dataset:** [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets)
- **License:** `cc-by-nc-4.0` (non-commercial use)
- **Input & Label:** Combined `subject` + `body` as the ticket text and `queue` as the target category (10 classes).

### Filtering, Cleaning & Splitting
1. Filtered the raw dataset (61,765 rows across languages) to English tickets only (`language == "en"`, 28,261 rows).
2. Stripped whitespace and dropped empty rows (28,261 rows retained), then dropped exact duplicate ticket texts **before splitting** (23,748 unique rows retained) to prevent train/validation/test leakage.
3. Capped each class at 625 examples (seed `42`) for class balance and to fit free Colab/Kaggle T4 GPU training budgets (5,803 total examples across 10 classes; `General Inquiry` has 342 and `Human Resources` has 461, while the other 8 classes have 625 each).
4. Applied an 80% / 10% / 10% stratified split (seed `42`), resulting in **4,642** train, **580** validation, and **581** test examples, with 0 exact text overlap across splits.
5. Formatted each example using [`configs/prompt_template.txt`](configs/prompt_template.txt) with JSON output `{"category": "<label>"}`. Full split and class distributions are recorded in [`results/data_summary.md`](results/data_summary.md).

## Approach

_TODO: Describe the base model, LoRA/QLoRA configuration, training hyperparameters, and evaluation metrics._

## Results

_TODO: Add evaluation metrics and comparisons once training and evaluation are completed._

## How to run

_TODO: Add setup, training (Colab/Kaggle GPU), evaluation, and inference instructions._

## Known limitations and future work

_TODO: Document known limitations, failure modes, and planned improvements._
