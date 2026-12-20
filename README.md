# ItaDataHack24

Our solution to the ItaDataHack 2024 national data science hackathon, organised by ION Group, CINI and Open Search Network. **Our team finished in 3rd place.**

## Problem
Predict customers' debt repayment behaviour from 20 periods of client history, on a strongly imbalanced dataset.

- **Task 1:** predict the repayment label for a given period.
- **Task 2:** predict the label two periods ahead.

## Approach
1. **Subsampling:** keep only clients with at least one missed repayment, to reduce noise from the majority class (`reduced_df.ipynb`).
2. **Features:** one-hot encoded client category and lagged features over the two previous periods.
3. **Model:** LightGBM classifier with a tuned decision threshold.

On Task 1, an earlier version of the model scored an F1 of about 0.93 on a held-out 10% validation split (`Pietro_utils.ipynb`). `Task1.ipynb` and `Task2.ipynb` fit the final models on all the training data, so the scores they print are not validation results.

## Repository
| File | Content |
|---|---|
| `Task1.ipynb`, `Task2.ipynb` | Final pipelines and predictions |
| `reduced_df.ipynb` | Subsampling |
| `Pietro_utils.ipynb` | Experiments with a held-out split |
| `PPG-Presentation-ItaDataHack24.pdf` | Final presentation |

The competition data is not included.

**Stack:** Python, Polars, pandas, scikit-learn, LightGBM
