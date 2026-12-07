# Mobile Money Financial Stress Prediction

The Incubator Hub | Cohort 1 | Group 78

**AI-assisted project materials.** Not independently authored; the institution prohibits AI-generated assessed submissions.

## Objective
Predict liquidity stress in the next 30 days using six months of transaction history.

## Reproduce
Place the supplied `fin_stress_train.csv` in `data/`. Install `requirements.txt` in a clean environment. Open the notebooks in order or run `python run_project.py --track financial` from this directory. The notebooks include all core source code; the saved output tables and charts are from the executed pipeline (seed 42).

## Validation
StratifiedGroupKFold holds out 1,998 of 10,000 reconstructed customer profiles (7,992 records). 6,403 profiles are used for model fitting and 1,599 for separate calibration. Five grouped folds compare models; four grouped calibration folds compare calibration methods. Zero development/test group overlap.

## Final results
LightGBM (sigmoid); roc_auc 0.8643 | log_loss 0.2915 | f1 0.5027 | precision 0.7080 | recall 0.3897 | accuracy 0.8841.

## Limitations
The reconstructed profile is a proxy for customer identity; temporal ordering of repeated snapshots is unknown. At threshold 0.5, recall is only 39.0%; prospective evaluation, fairness and cost-sensitive threshold review are required. Fixed model settings; no exhaustive hyperparameter search. Exact leaderboard score formula was not supplied; report log loss and ROC-AUC separately.

## Contents
- `notebooks/`: EDA and modeling notebooks
- `outputs/`: verified tables, charts and execution log
- `deliverables/`: AI-assisted report and presentation for review
- `data/`: data dictionary, original training CSV not redistributed
