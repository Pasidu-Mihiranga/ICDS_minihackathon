import os
import argparse
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.metrics import make_scorer, accuracy_score, f1_score
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import SGDClassifier
from scipy.stats import uniform, loguniform

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_CSV = os.path.join(DATA_DIR, 'data_minihackathon_train.csv')
TEST_CSV = os.path.join(DATA_DIR, 'data_minihackathon_test.csv')
SAMPLE_SUB_CSV = os.path.join(DATA_DIR, 'sampleSubmission.csv')
OUT_CSV = os.path.join(DATA_DIR, 'submission_linear.csv')
CV_REPORT = os.path.join(DATA_DIR, 'cv_results_linear.csv')


def load_data():
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    return train, test


def build_linear_candidates(random_state: int = 42):
    models = {}
    # Multinomial logistic regression with balancing
    models['LogReg'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(
            solver='saga',
            multi_class='auto',
            class_weight='balanced',
            max_iter=8000,
            C=1.0,
            n_jobs=-1,
            random_state=random_state,
        )),
    ])
    # Ridge classifier (linear model using regression-style objective)
    models['Ridge'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', RidgeClassifier(alpha=1.0, class_weight='balanced')),
    ])
    # Linear SVM with calibration to get probabilities
    base_svc = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('svc', LinearSVC(C=1.0, class_weight='balanced', random_state=random_state)),
    ])
    models['LinearSVC_cal'] = Pipeline([
        ('clf', CalibratedClassifierCV(base_svc, method='sigmoid', cv=3)),
    ])
    # Linear Discriminant Analysis
    models['LDA'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', LinearDiscriminantAnalysis()),
    ])
    # Polynomial interactions + Logistic Regression (still linear in expanded space)
    models['Poly2_LogReg'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('scaler', StandardScaler(with_mean=False)),
        ('select', SelectKBest(score_func=f_classif, k='all')),
        ('model', LogisticRegression(
            solver='saga',
            multi_class='auto',
            class_weight='balanced',
            max_iter=10000,
            C=0.5,
            n_jobs=-1,
            random_state=random_state,
        )),
    ])
    # SGD Logistic with ElasticNet (robust linear baseline)
    models['SGD_Log'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', SGDClassifier(
            loss='log_loss',
            penalty='elasticnet',
            alpha=1e-3,
            l1_ratio=0.15,
            class_weight='balanced',
            max_iter=2000,
            random_state=random_state,
        )),
    ])
    return models


def tune_model(name: str, pipe: Pipeline, X, y, random_state: int = 42):
    if name == 'LogReg':
        params = {
            'model__C': loguniform(1e-2, 1e+2),
        }
        n_iter = 30
    elif name == 'Ridge':
        params = {
            'model__alpha': loguniform(1e-3, 1e+2),
        }
        n_iter = 25
    elif name == 'LinearSVC_cal':
        params = {
            'clf__base_estimator__svc__C': loguniform(1e-2, 1e+2),
        }
        n_iter = 25
    elif name == 'LDA':
        params = {
            'model__shrinkage': ['auto', None],
            'model__solver': ['svd', 'lsqr'],
        }
        n_iter = 10
    elif name == 'Poly2_LogReg':
        params = {
            'model__C': loguniform(1e-2, 1e+2),
            'select__k': ["all"],
        }
        n_iter = 25
    elif name == 'SGD_Log':
        params = {
            'model__alpha': loguniform(1e-5, 1e-1),
            'model__l1_ratio': uniform(0.05, 0.9),
        }
        n_iter = 30
    else:
        return pipe, None

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=params,
        n_iter=n_iter,
        scoring='accuracy',
        cv=cv,
        n_jobs=-1,
        random_state=random_state,
        verbose=0,
        refit=True,
    )
    search.fit(X, y)
    return search.best_estimator_, float(search.best_score_)


def main(output_path: str = OUT_CSV, min_cv_acc: float = 0.75):
    train, test = load_data()

    target = 'drug_category'
    assert target in train.columns, f"Missing target {target} in training data"
    assert 'ID' in train.columns and 'ID' in test.columns, 'ID column required'

    features = [c for c in train.columns if c != target]
    features = [c for c in features if c in test.columns]

    X = train[features]
    y = train[target]
    X_test = test[features]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    models = build_linear_candidates()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = []
    best_name = None
    best_score = -np.inf
    best_pipe = None

    for name, pipe in models.items():
        scores = cross_val_score(pipe, X, y_enc, cv=cv, scoring='accuracy', n_jobs=-1)
        acc = float(np.mean(scores))
        f1 = float(np.mean(cross_val_score(pipe, X, y_enc, cv=cv, scoring='f1_macro', n_jobs=-1)))
        results.append({'model': name, 'cv_accuracy': acc, 'cv_f1_macro': f1})
        if acc > best_score:
            best_name = name
            best_score = acc
            best_pipe = pipe
        print(f"Model {name}: CV acc={acc:.4f}, macroF1={f1:.4f}")

    tuned_pipe, tuned_score = tune_model(best_name, best_pipe, X, y_enc)
    if tuned_pipe is not None and tuned_score is not None and tuned_score > best_score:
        best_pipe = tuned_pipe
        best_score = tuned_score
    results = sorted(results + [{'model': f'Tuned_{best_name}', 'cv_accuracy': best_score, 'cv_f1_macro': np.nan}], key=lambda r: -r['cv_accuracy'])

    pd.DataFrame(results).to_csv(CV_REPORT, index=False)
    print(f"Saved linear CV results to: {CV_REPORT}")

    if best_score < min_cv_acc:
        print(f"Best CV accuracy {best_score:.4f} is below threshold {min_cv_acc:.2f}. Not generating submission.")
        return 1

    best_pipe.fit(X, y_enc)
    y_pred_enc = best_pipe.predict(X_test)
    y_pred = le.inverse_transform(y_pred_enc)

    sub = pd.DataFrame({'ID': test['ID'], 'drug_category': y_pred})
    if os.path.exists(SAMPLE_SUB_CSV):
        sample = pd.read_csv(SAMPLE_SUB_CSV)
        if len(sample) == len(sub):
            sub['ID'] = sample['ID'].values
        sub = sub[list(sample.columns)]

    sub.to_csv(output_path, index=False)
    print(f"Wrote linear submission to: {output_path}")
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output', default=OUT_CSV, help='Path to write submission CSV')
    parser.add_argument('--min-cv-acc', type=float, default=0.75, help='Minimum CV accuracy required to emit submission')
    args = parser.parse_args()
    raise SystemExit(main(output_path=args.output, min_cv_acc=args.min_cv_acc))
