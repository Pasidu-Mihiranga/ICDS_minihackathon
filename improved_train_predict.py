import os
import argparse
import numpy as np
import pandas as pd
from typing import List, Tuple

from sklearn.model_selection import StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# LightGBM (already installed in this env)
from lightgbm import LGBMClassifier

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_CSV = os.path.join(DATA_DIR, 'data_minihackathon_train.csv')
TEST_CSV = os.path.join(DATA_DIR, 'data_minihackathon_test.csv')
SAMPLE_SUB_CSV = os.path.join(DATA_DIR, 'sampleSubmission.csv')
SUBMISSION_OUT = os.path.join(DATA_DIR, 'submission_improved_lgbm.csv')
CV_REPORT = os.path.join(DATA_DIR, 'cv_results_improved.csv')


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    return train, test


def prepare_features(train: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, List[str]]:
    target_col = 'drug_category'
    assert target_col in train.columns, f"Missing target {target_col}"

    # Base feature columns: all except ID/target
    feature_cols = [c for c in train.columns if c not in ['ID', target_col]]
    feature_cols = [c for c in feature_cols if c in test.columns]

    X = train[feature_cols].copy()
    X_test = test[feature_cols].copy()
    y = train[target_col].copy()

    # Feature engineering: interactions between key traits
    for df in (X, X_test):
        if set(['Nscore', 'Impulsive']).issubset(df.columns):
            df['Neuro_Impuls'] = df['Nscore'] * df['Impulsive']
        if set(['Escore', 'SS']).issubset(df.columns):
            df['Extrav_Sens'] = df['Escore'] * df['SS']
        # Optional binning example
        if 'Nscore' in df.columns:
            df['Nscore_bin'] = pd.qcut(df['Nscore'], q=5, labels=False, duplicates='drop')

    # Treat selected columns as categorical using pandas Categorical to help LightGBM
    cat_cols = [c for c in ['Age', 'Gender', 'Education', 'Country', 'Ethnicity'] if c in X.columns]
    for c in cat_cols:
        # Union of categories across train+test to avoid unseen categories at predict time
        cats = pd.Categorical(pd.concat([X[c], X_test[c]], axis=0).astype('category')).categories
        X[c] = pd.Categorical(X[c], categories=cats)
        X_test[c] = pd.Categorical(X_test[c], categories=cats)

    return X, y, X_test, cat_cols


def build_lgbm(random_state: int = 42) -> LGBMClassifier:
    return LGBMClassifier(
        objective='multiclass',
        n_estimators=1200,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.0,
        reg_lambda=0.0,
        random_state=random_state,
        n_jobs=-1,
    )


def evaluate_cv(model: LGBMClassifier, X: pd.DataFrame, y_enc: np.ndarray) -> float:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y_enc, cv=cv, scoring='accuracy', n_jobs=-1)
    return float(np.mean(scores))


def tune_lgbm(model: LGBMClassifier, X: pd.DataFrame, y_enc: np.ndarray, random_state: int = 42) -> Tuple[LGBMClassifier, float]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    param_distributions = {
        'n_estimators': [600, 900, 1200, 1500, 1800],
        'learning_rate': [0.02, 0.03, 0.05, 0.08, 0.1],
        'num_leaves': [31, 63, 127, 191, 255],
        'min_child_samples': [10, 20, 30, 50, 80],
        'subsample': [0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
        'reg_alpha': [0.0, 0.1, 0.3, 0.6],
        'reg_lambda': [0.0, 0.1, 0.3, 0.6],
        'max_depth': [-1, 6, 8, 10, 12],
    }
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=40,
        scoring='accuracy',
        cv=cv,
        n_jobs=-1,
        random_state=random_state,
        verbose=1,
        refit=True,
    )
    search.fit(X, y_enc)
    return search.best_estimator_, float(search.best_score_)


def main(output_csv: str = SUBMISSION_OUT, report_csv: str = CV_REPORT):
    train, test = load_data()
    X, y, X_test, cat_cols = prepare_features(train, test)

    # Encode target
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    base_model = build_lgbm()

    # Baseline CV
    base_cv = evaluate_cv(base_model, X, y_enc)

    # Tune model
    best_model, tuned_cv = tune_lgbm(base_model, X, y_enc)

    # Persist CV results
    pd.DataFrame([
        {'model': 'LGBM_base', 'cv_accuracy': base_cv},
        {'model': 'LGBM_tuned', 'cv_accuracy': tuned_cv},
    ]).to_csv(report_csv, index=False)

    # Fit on full training data with tuned params
    best_model.fit(X, y_enc)

    # Predict on test
    y_pred_enc = best_model.predict(X_test)
    y_pred = le.inverse_transform(y_pred_enc.astype(int))

    sub = pd.DataFrame({'ID': test['ID'], 'drug_category': y_pred})

    # Align IDs to sample submission if provided
    if os.path.exists(SAMPLE_SUB_CSV):
        sample = pd.read_csv(SAMPLE_SUB_CSV)
        if len(sample) == len(sub):
            sub['ID'] = sample['ID'].values
        sub = sub[list(sample.columns)]

    sub.to_csv(output_csv, index=False)
    print(f"Baseline CV: {base_cv:.4f} | Tuned CV: {tuned_cv:.4f}")
    print(f"Wrote improved submission to: {output_csv}")
    print(f"Saved CV report to: {report_csv}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output', default=SUBMISSION_OUT, help='Path to write submission CSV')
    parser.add_argument('--cv-report', default=CV_REPORT, help='Path to write CV results CSV')
    args = parser.parse_args()
    main(output_csv=args.output, report_csv=args.cv_report)
