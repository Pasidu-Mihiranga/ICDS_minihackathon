# Submission 1: Baseline Approach

## Problem
- Task: Multiclass classification to predict `drug_category` from 13 features.
- Files: `data_minihackathon_train.csv`, `data_minihackathon_test.csv`, `sampleSubmission.csv`.

## Data & Features
- Identifier: `ID`.
- Target: `drug_category`.
- Features: All columns except `drug_category`; use intersection of train/test feature names to avoid mismatches.

## Preprocessing
- Missing values: `SimpleImputer(strategy='median')` on numeric features (all features are numeric-coded per description).
- No scaling needed for tree-based model.

## Model
- `RandomForestClassifier` (scikit-learn):
  - `n_estimators=400`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `random_state=42`, `n_jobs=-1`.
- Fit on full training data (no cross-validation, no hyperparameter tuning) to keep it fast and reliable as a baseline.

## Training & Prediction
- Train: `X = train[features]`, `y = train['drug_category']` (label-encoded for the classifier).
- Predict: `y_pred = model.predict(test[features])`, inverse-transform to original labels.

## Submission Formatting
- Construct `submission = DataFrame({'ID': test['ID'], 'drug_category': y_pred})`.
- Column order matched to `sampleSubmission.csv`.
- Note: This first attempt used test `ID`s directly; the platform required exact `ID` values from the sample, which led to the initial mismatch warning. Addressed in Submission 2.

## Repro (PowerShell)
```pwsh
Push-Location "c:\Users\PMIHIR\Desktop\Kaggle"
. .venv\Scripts\Activate.ps1
python .\train_and_predict.py -o .\submission.csv
Pop-Location
```
