import os
import argparse
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.metrics import accuracy_score
from scipy.stats import randint, uniform, loguniform

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_CSV = os.path.join(DATA_DIR, 'data_minihackathon_train.csv')
TEST_CSV = os.path.join(DATA_DIR, 'data_minihackathon_test.csv')
SAMPLE_SUB_CSV = os.path.join(DATA_DIR, 'sampleSubmission.csv')


def load_data():
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    return train, test


def build_logreg_pipeline():
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('poly', PolynomialFeatures(include_bias=False)),
        ('scaler', StandardScaler(with_mean=True, with_std=True)),
        ('model', LogisticRegression(
            solver='saga',
            penalty='l2',
            max_iter=8000,
            multi_class='auto',  # multinomial is default for saga on multinomial targets
            n_jobs=-1,
            random_state=42,
        )),
    ])


def build_lda_pipeline():
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler(with_mean=True, with_std=True)),
        ('model', LDA()),
    ])


def tune_logreg(pipe, X, y):
    param_distributions = {
        'poly__degree': [1, 2, 3],
        'poly__interaction_only': [False, True],
        'model__penalty': ['l1', 'l2'],
        'model__C': loguniform(1e-3, 1e+2),
        'model__class_weight': [None, 'balanced'],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=40,
        scoring='accuracy',
        cv=cv,
        n_jobs=-1,
        random_state=42,
        verbose=0,
    )
    search.fit(X, y)
    return search


def build_ridge_pipeline():
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler(with_mean=True, with_std=True)),
        ('model', RidgeClassifier(random_state=42)),
    ])


def tune_ridge(pipe, X, y):
    param_distributions = {
        'model__alpha': loguniform(1e-3, 1e+2),
        'model__class_weight': [None, 'balanced']
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=30,
        scoring='accuracy',
        cv=cv,
        n_jobs=-1,
        random_state=42,
        verbose=0,
    )
    search.fit(X, y)
    return search


def build_linsvc_pipeline():
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler(with_mean=True, with_std=True)),
        ('model', LinearSVC(random_state=42, dual='auto')),
    ])


def tune_linsvc(pipe, X, y):
    param_distributions = {
        'model__C': loguniform(1e-3, 1e+2),
        'model__class_weight': [None, 'balanced'],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=30,
        scoring='accuracy',
        cv=cv,
        n_jobs=-1,
        random_state=42,
        verbose=0,
    )
    search.fit(X, y)
    return search


def cross_val_score_pipe(pipe, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
    return float(np.mean(scores))


def main(output_path: str, min_cv: float = 0.75):
    train, test = load_data()

    assert 'drug_category' in train.columns, "Missing target 'drug_category' in train"
    assert 'ID' in train.columns and 'ID' in test.columns, "Missing 'ID' in data"

    feature_cols = [c for c in train.columns if c != 'drug_category' and c in test.columns]
    X = train[feature_cols].values
    y_raw = train['drug_category']
    X_test = test[feature_cols].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    # Build and tune logistic regression pipeline
    logreg_base = build_logreg_pipeline()
    logreg_search = tune_logreg(logreg_base, X, y)
    best_logreg = logreg_search.best_estimator_
    best_logreg_cv = logreg_search.best_score_

    # Evaluate LDA baseline
    lda_pipe = build_lda_pipeline()
    lda_cv = cross_val_score_pipe(lda_pipe, X, y)

    # Ridge classifier
    ridge_base = build_ridge_pipeline()
    ridge_search = tune_ridge(ridge_base, X, y)
    best_ridge = ridge_search.best_estimator_
    best_ridge_cv = ridge_search.best_score_

    # Linear SVM
    linsvc_base = build_linsvc_pipeline()
    linsvc_search = tune_linsvc(linsvc_base, X, y)
    best_linsvc = linsvc_search.best_estimator_
    best_linsvc_cv = linsvc_search.best_score_

    # Pick best linear pipeline
    candidates = [
        ('LogisticRegression', best_logreg, best_logreg_cv),
        ('LDA', lda_pipe, lda_cv),
        ('RidgeClassifier', best_ridge, best_ridge_cv),
        ('LinearSVC', best_linsvc, best_linsvc_cv),
    ]
    best_name, best_pipe, best_cv = max(candidates, key=lambda t: t[2])

    # Report CV results
    cv_report = pd.DataFrame([
        {'model': 'LogisticRegression', 'cv_accuracy': float(best_logreg_cv)},
        {'model': 'LDA', 'cv_accuracy': float(lda_cv)},
        {'model': 'RidgeClassifier', 'cv_accuracy': float(best_ridge_cv)},
        {'model': 'LinearSVC', 'cv_accuracy': float(best_linsvc_cv)},
    ]).sort_values('cv_accuracy', ascending=False)
    cv_report_path = os.path.join(DATA_DIR, 'cv_results_linear.csv')
    cv_report.to_csv(cv_report_path, index=False)
    print(f"Linear models CV results saved to: {cv_report_path}")
    print(f"Selected: {best_name} | CV accuracy = {best_cv:.4f}")

    # Only proceed to train/predict if target CV is met
    if best_cv < min_cv:
        print(f"Warning: Best CV {best_cv:.4f} did not reach target {min_cv:.2f}. Skipping submission write.")
        return 1

    # Fit on full training data and predict
    best_pipe.fit(X, y)
    y_pred_enc = best_pipe.predict(X_test)
    y_pred = le.inverse_transform(y_pred_enc)

    # Build submission and align IDs to sample
    sub = pd.DataFrame({'ID': test['ID'], 'drug_category': y_pred})
    sample = None
    if os.path.exists(SAMPLE_SUB_CSV):
        sample = pd.read_csv(SAMPLE_SUB_CSV)
        if len(sample) == len(sub):
            sub['ID'] = sample['ID'].values
        sub = sub[list(sample.columns)]

    sub.to_csv(output_path, index=False)
    print(f"Wrote submission to: {output_path}")
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output', default=os.path.join(DATA_DIR, 'submission_linear.csv'))
    parser.add_argument('--min-cv', type=float, default=0.75, help='Minimum CV accuracy required to write submission')
    args = parser.parse_args()
    code = main(output_path=args.output, min_cv=args.min_cv)
    raise SystemExit(code)
