# Submission 2: CV + Model Selection + Tuning

## Goal
- Improve over the baseline (>0.71) and ensure submission validity (ID alignment).

## Enhancements vs Submission 1
- Added 5-fold Stratified Cross-Validation for model selection.
- Evaluated multiple models: RandomForest, ExtraTrees, HistGradientBoosting, LogisticRegression (+ scaling).
- Performed small `RandomizedSearchCV` on the best model to fine-tune key hyperparameters.
- Enforced `ID` alignment to `sampleSubmission.csv` to avoid schema mismatches.

## Data & Preprocessing
- Same features as S1: all non-target columns, intersected with test features.
- `SimpleImputer(strategy='median')` for numeric missing values.
- `StandardScaler` used only for the LogisticRegression pipeline.

## Candidate Models
- RandomForest: `n_estimators=800`, `class_weight='balanced_subsample'`, others default-ish.
- ExtraTrees: `n_estimators=1200`, `class_weight='balanced'`.
- HistGradientBoosting: tuned learning rate, iterations, and leaf params for tabular features.
- LogisticRegression (multinomial, saga): with scaling and `class_weight='balanced'`.

## Cross-Validation
- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Scoring: accuracy.
- Average CV accuracy for each model is computed; the top model is selected.

## Quick Hyperparameter Tuning
- `RandomizedSearchCV` (n_iter ~25–30) on the selected top model:
  - ExtraTrees/RF: search over `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`.
  - HistGB: search over `learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`.
  - LogisticRegression: search over `C`.

## Results (from `cv_results.csv`)
- ExtraTrees: 0.7213 (selected)
- RandomForest: 0.7147
- HistGB: 0.6900
- LogisticRegression: 0.6573

## Training & Submission
- Fit the tuned best pipeline on full training data.
- Predict `drug_category` on test.
- Replace `submission['ID']` with the `ID` column from `sampleSubmission.csv` when lengths match to ensure exact ID values.
- Output files:
  - `submission.csv` — ready to upload (`ID,drug_category`).
  - `cv_results.csv` — the CV accuracy summary for transparency.

## Repro (PowerShell)
```pwsh
Push-Location "c:\Users\PMIHIR\Desktop\Kaggle"
. .venv\Scripts\Activate.ps1
python .\train_and_predict.py -o .\submission.csv
Pop-Location
```

## Next Improvements
- Try LightGBM/CatBoost with modest tuning.
- Optimize macro F1 if the leaderboard uses imbalanced metrics.
- Soft-voting ensemble of (ExtraTrees + RandomForest + HistGB) for potential gains.
