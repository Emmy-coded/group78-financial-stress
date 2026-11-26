# Group 78 Capstone — Mobile Money Financial Stress Prediction

**Cohort:** Data Science & ML — Cohort 1 (The Incubator Hub)  
**Group Leader:** Adedeji Emmanuel Ayodeji  
**Submission Deadline:** Monday, December 7, 2026 (11:59 PM)

## Overview
Binary classification model predicting whether mobile money customers will experience liquidity stress in the next 30 days (`liquidity_stress_next_30d`) using 6 months (M1–M6) of transaction history across 40,000 labeled snapshots (15% positive class). Per instructor guidance, this project uses only the labeled training dataset (`fin_stress_train.csv`) to build internal train, validation, and holdout test splits.

## Evaluation Metric
Weighted score combining **Log Loss (60%)** and **ROC-AUC (40%)**. Because Log Loss carries the majority weight and penalizes confident wrong predictions, probability calibration is critical.

## Key Technical Note (Validation Strategy)
The 40,000 records belong to 10,000 unique customer profiles (4 snapshots per customer). To prevent customer-level data leakage, do **not** use random splits:
- Group records by customer profile (`arpu`, `age`, `gender`, `region`, `smartphone`, `segment`, `earning_pattern`, `x_90_d_activity_rate`).
- Hold out 20% of unique customers (8,000 rows) as an unseen local test set using `StratifiedGroupKFold` (grouped by customer, stratified on `liquidity_stress_next_30d`).
- Perform model selection, feature tuning, and probability calibration on the remaining 80% using `StratifiedGroupKFold`.

## Datasets
- Data dictionary & project brief (`fin_stress_data_
