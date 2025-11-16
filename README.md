# ICDS2025 Mini-Hackathon: Submission Generator

This repo contains a simple baseline to train on `data_minihackathon_train.csv` and generate predictions for `data_minihackathon_test.csv` to produce a Kaggle-ready `submission.csv` with columns `ID,drug_category`.

## Quick start (Windows PowerShell)

```pwsh
# (Optional) Create and activate a virtual environment
python -m venv .venv
. .venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Train and generate submission
python .\train_and_predict.py -o .\submission.csv
```

## Notes
- Target: `drug_category`
- Identifier: `ID`
- Features are all columns in train except `drug_category`, intersected with test columns.
- Handles missing values via median imputation.
- Model: `RandomForestClassifier` (sklearn). You can swap for other classifiers if desired.
# ICDS_minihackathon
