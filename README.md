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

### Training

- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct` (4-bit NF4 double quantization, `fp16` compute dtype on a free Colab `Tesla T4` GPU, compute capability `7.5`)
- **LoRA configuration:** `r = 16`, `alpha = 32`, `dropout = 0.05`, target modules `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` (`18,464,768` trainable parameters out of `907,081,216`, `2.0356%`)
- **Hyperparameters:** `2` epochs (`582` steps), `max_seq_length = 512`, `per_device_train_batch_size = 4`, `gradient_accumulation_steps = 4` (effective batch size `16`), `learning_rate = 2e-4`, cosine scheduler with `0.03` warmup, completion-only loss on the JSON answer, `seed = 42`
- **Total training time:** `1,936.93s` (~32.3 minutes)
- **Final training loss:** `0.2606` (`0.26059989113987925`)
- **Final validation loss:** `0.2019` (`0.20188909769058228`, `eval_mean_token_accuracy = 0.9284`)

Note that token-level loss is low partly because the JSON scaffolding (`{"category": "..."}`) is easy to predict, so true classification quality is measured by test-set evaluation metrics (coming next). Full training metrics are recorded in [`results/train_log.json`](results/train_log.json).

## Results

### Baselines

**TF-IDF (unigrams + bigrams, `sublinear_tf=True`, `min_df=2`) + Logistic Regression (`class_weight="balanced"`, `max_iter=1000`)**

- **Validation grid search (`C` in `[0.1, 1.0, 10.0, 30.0, 100.0]`):**
  - `C=0.1`: accuracy `0.3948`, macro F1 `0.3780`, weighted F1 `0.3822`
  - `C=1.0`: accuracy `0.4741`, macro F1 `0.4675`, weighted F1 `0.4616`
  - `C=10.0` *(selected)*: accuracy `0.4966`, macro F1 `0.5019`, weighted F1 `0.4899`
  - `C=30.0`: accuracy `0.4897`, macro F1 `0.4985`, weighted F1 `0.4841`
  - `C=100.0`: accuracy `0.4914`, macro F1 `0.5017`, weighted F1 `0.4861`
- **Test set (`n = 581`, evaluated once with `C=10.0`):**
  - **Accuracy:** `0.4940` (`0.4939759036144578`)
  - **Macro F1:** `0.5077` (`0.5077171054236642`)
  - **Weighted F1:** `0.4966` (`0.4965875602567579`)

| Category | Precision | Recall | F1 | Support |
| :--- | ---: | ---: | ---: | ---: |
| Billing and Payments | 0.8305 | 0.7903 | 0.8099 | 62 |
| Customer Service | 0.2464 | 0.2742 | 0.2595 | 62 |
| General Inquiry | 0.6875 | 0.6471 | 0.6667 | 34 |
| Human Resources | 0.6944 | 0.5435 | 0.6098 | 46 |
| IT Support | 0.4231 | 0.3492 | 0.3826 | 63 |
| Product Support | 0.2459 | 0.2381 | 0.2419 | 63 |
| Returns and Exchanges | 0.5000 | 0.4603 | 0.4793 | 63 |
| Sales and Pre-Sales | 0.5429 | 0.6129 | 0.5758 | 62 |
| Service Outages and Maintenance | 0.7015 | 0.7460 | 0.7231 | 63 |
| Technical Support | 0.2987 | 0.3651 | 0.3286 | 63 |

Confusion matrix: [`results/baseline_confusion_matrix.png`](results/baseline_confusion_matrix.png) | Raw metrics: [`results/baseline_tfidf.json`](results/baseline_tfidf.json)

## How to run

_TODO: Add setup, training (Colab/Kaggle GPU), evaluation, and inference instructions._

## Known limitations and future work

_TODO: Document known limitations, failure modes, and planned improvements._
