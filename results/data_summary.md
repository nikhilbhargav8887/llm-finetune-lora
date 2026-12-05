# Dataset Summary

- **Source:** `Tobi-Bueck/customer-support-tickets` (`language == "en"`, license: `cc-by-nc-4.0`)
- **Raw rows (all languages):** 61,765
- **English rows:** 28,261
- **After dropping empty rows:** 28,261
- **After deduplicating exact texts:** 23,748
- **After capping at 625 examples per class:** 5,803
- **Number of classes:** 10
- **Leakage check (exact text overlap):** train/val = 0, train/test = 0, val/test = 0

## Split Sizes & Average Text Length

| Split | Examples | Avg Length (chars) | Avg Length (words) |
| :--- | ---: | ---: | ---: |
| `train` | 4,642 | 421.5 | 61.5 |
| `val` | 580 | 417.8 | 61.1 |
| `test` | 581 | 418.2 | 61.0 |

## Class Distribution per Split

| Category | Train | Validation | Test | Total |
| :--- | ---: | ---: | ---: | ---: |
| Billing and Payments | 500 | 63 | 62 | 625 |
| Customer Service | 500 | 63 | 62 | 625 |
| General Inquiry | 273 | 35 | 34 | 342 |
| Human Resources | 369 | 46 | 46 | 461 |
| IT Support | 500 | 62 | 63 | 625 |
| Product Support | 500 | 62 | 63 | 625 |
| Returns and Exchanges | 500 | 62 | 63 | 625 |
| Sales and Pre-Sales | 500 | 63 | 62 | 625 |
| Service Outages and Maintenance | 500 | 62 | 63 | 625 |
| Technical Support | 500 | 62 | 63 | 625 |
