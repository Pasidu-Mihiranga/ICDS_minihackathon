# ICDS2025 Mini-Hackathon — Drug Category Classifier

Timed competition entry: given demographics and NEO-FFI personality scores, predict a patient's `drug_category`. Train has the label; test does not. The upload format is `ID,drug_category`.

This is a **tabular training pipeline**, not a web app. There is no API and no database — only CSVs, sklearn / XGBoost / LightGBM models, stratified cross-validation, and a Kaggle-style submission file.

## Architecture

![System structure](docs/architecture.png)

---

## Problem

| | |
|---|---|
| Event | ICDS2025 Mini-Hackathon (Kaggle-style first round) |
| Task | Multiclass classification |
| Target | `drug_category` — Hallucinogens, Stimulants, Depressants |
| Train | 1,500 labeled rows |
| Test | 377 unlabeled rows |
| Features | Age, Gender, Education, Country, Ethnicity, N/E/O/A/C scores, Impulsive, SS |

Classes are **imbalanced** (Hallucinogens 691, Stimulants 567, Depressants 242). Accuracy alone overstates how well rare classes are recovered, which is why every later script also reports **macro-F1**.

Official brief: [Description.md](Description.md).

## Pipeline

1. Load `data_minihackathon_train.csv` and `data_minihackathon_test.csv`.
2. Drop the target; keep the **intersection** of train and test columns so the schemas cannot drift.
3. `SimpleImputer(strategy='median')` for missing numeric values (a few cells are blank).
4. `LabelEncoder` on `drug_category`. Linear models also get `StandardScaler`.
5. **Stratified 5-fold CV** (`random_state=42`) to compare models on mean accuracy, while watching macro-F1.
6. `RandomizedSearchCV` (~25–30 draws) on the winning family.
7. Fit the chosen pipeline on the full train set, predict test, and write `submission.csv`.
8. Replace `ID` with the values from `sampleSubmission.csv` when lengths match, so the upload does not fail on schema.

Stacking variant (`train_stacking.py`): base models produce **out-of-fold** predictions → a meta-classifier (LogReg) is trained on those OOF rows → the same bases are refit on full train for the test set.

## Models and honest CV

Numbers below are from the CSVs in this repo. They are **not** a public leaderboard score.

| Model | Mean CV accuracy | Notes |
|---|---|---|
| ExtraTrees | **0.721** | Selected in the sklearn bake-off (`cv_results.csv`) |
| RandomForest | 0.715 | Strong baseline |
| XGBoost | 0.718 | Mean of 5 folds (`cv_results_xgb.csv`); macro-F1 ~0.52 |
| Stacking (OOF meta) | 0.721 | Acc matches ExtraTrees; macro-F1 ~0.52 (`cv_results_stacking.csv`) |
| HistGradientBoosting | 0.690 | |
| LightGBM | 0.683 | Optional; also used in ensembles |
| LogisticRegression | 0.657 | Needs scaling |

Macro-F1 across folds sits roughly **0.52–0.58**. That gap versus accuracy is the class imbalance: Depressants is the minority class.

Do not quote “90% accuracy” for this project. The defendable figure on stratified 5-fold CV is about **72%**, with macro-F1 around **0.53**.

## Stack

- **Python** — training scripts only
- **Pandas / NumPy** — load, column intersect, missing values
- **scikit-learn** — pipelines, impute, scale, RF / ExtraTrees / HistGB / LogReg, `StratifiedKFold`, `RandomizedSearchCV`
- **XGBoost / LightGBM / CatBoost** — gradient boosting and stacking bases (CatBoost is optional)

Trees are the right default here: 13 numeric-coded columns, a few hundred to a few thousand rows, and minutes of training. A neural net would overfit this table for no gain.

## Quick start

```pwsh
python -m venv .venv
. .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Sklearn bake-off + tuned winner → submission.csv + cv_results.csv
python .\train_and_predict.py -o .\submission.csv
```

Other entry points:

```pwsh
python .\train_xgboost.py
python .\train_stacking.py
python .\train_ensemble.py
```

Each script writes a `submission_*.csv` and a matching `cv_results_*.csv` next to it.

## Repository map

| Path | Role |
|---|---|
| `data_minihackathon_train.csv` | Labeled training set |
| `data_minihackathon_test.csv` | Unlabeled test set |
| `sampleSubmission.csv` | Required `ID,drug_category` schema |
| `train_and_predict.py` | Main sklearn selection + tuning pipeline |
| `train_xgboost.py` | XGBoost with fold-level acc / macro-F1 |
| `train_stacking.py` | OOF stacking (XGB + ExtraTrees + LightGBM) |
| `train_ensemble.py` / `train_ensemble_opt.py` | Soft-vote / weight search |
| `improved_train_predict.py` | Later LightGBM variant |
| `cv_results*.csv` | Cross-validation tables (the evidence) |
| `Submission_1_Approach.md` | Baseline RandomForest write-up |
| `Submission_2_Approach.md` | CV, model selection, and ID alignment |
| `docs/architecture.png` | System structure diagram |

## What “good” looked like in this contest

- A working baseline that actually uploaded (`Submission_1_Approach.md`).
- Then a **selection loop** instead of one lucky forest: several families, the same folds, a written CV table.
- ID alignment so the platform accepted the file.
- Treating **macro-F1** as the honest metric once it was clear accuracy was flattered by the majority classes.

This is a competition proxy for “can you do honest model selection on messy tabular data?” — not a deployed clinical system.
