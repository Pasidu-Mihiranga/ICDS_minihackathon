import os
import sys
import argparse
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.metrics import accuracy_score
from scipy.stats import randint, uniform
try:
    from lightgbm import LGBMClassifier  # type: ignore
    LGBM_AVAILABLE = True
except Exception:
    LGBM_AVAILABLE = False
try:
    from catboost import CatBoostClassifier  # type: ignore
    CATBOOST_AVAILABLE = True
except Exception:
    CATBOOST_AVAILABLE = False

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_CSV = os.path.join(DATA_DIR, 'data_minihackathon_train.csv')
TEST_CSV = os.path.join(DATA_DIR, 'data_minihackathon_test.csv')
SAMPLE_SUB_CSV = os.path.join(DATA_DIR, 'sampleSubmission.csv')
OUT_CSV = os.path.join(DATA_DIR, 'submission.csv')


def load_data(train_path: str, test_path: str):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test


def candidate_models(random_state: int = 42):
    models = {}
    models['RandomForest'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('model', RandomForestClassifier(
            n_estimators=800,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight='balanced_subsample',
            n_jobs=-1,
            random_state=random_state,
        )),
    ])
    models['ExtraTrees'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('model', ExtraTreesClassifier(
            n_estimators=1200,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight='balanced',
            n_jobs=-1,
            random_state=random_state,
        )),
    ])
    models['HistGB'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('model', HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=700,
            max_depth=None,
            max_leaf_nodes=63,
            min_samples_leaf=10,
            l2_regularization=1e-3,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=random_state,
        )),
    ])
    models['LogReg'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler(with_mean=True, with_std=True)),
        ('model', LogisticRegression(
            penalty='l2',
            solver='saga',
            multi_class='multinomial',
            class_weight='balanced',
            C=1.5,
            max_iter=5000,
            n_jobs=-1,
            random_state=random_state,
        )),
    ])
    if LGBM_AVAILABLE:
        models['LightGBM'] = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('model', LGBMClassifier(
                n_estimators=1000,
                learning_rate=0.05,
                num_leaves=63,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                objective='multiclass',
                random_state=random_state,
                n_jobs=-1,
            )),
        ])
    if CATBOOST_AVAILABLE:
        models['CatBoost'] = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('model', CatBoostClassifier(
                iterations=1000,
                learning_rate=0.05,
                depth=6,
                l2_leaf_reg=3.0,
                loss_function='MultiClass',
                random_state=random_state,
                verbose=False,
                allow_writing_files=False,
            )),
        ])
    return models


def quick_tune(model_name: str, pipe: Pipeline, X, y, random_state: int = 42):
    if model_name == 'RandomForest':
        param_distributions = {
            'model__n_estimators': randint(600, 1500),
            'model__max_depth': [None, 10, 20, 30, 40],
            'model__min_samples_split': randint(2, 10),
            'model__min_samples_leaf': randint(1, 5),
        }
    elif model_name == 'ExtraTrees':
        param_distributions = {
            'model__n_estimators': randint(800, 1600),
            'model__max_depth': [None, 10, 20, 30, 40],
            'model__min_samples_split': randint(2, 10),
            'model__min_samples_leaf': randint(1, 5),
        }
    elif model_name == 'HistGB':
        param_distributions = {
            'model__learning_rate': uniform(0.02, 0.12),
            'model__max_iter': randint(400, 1200),
            'model__max_leaf_nodes': randint(31, 255),
            'model__min_samples_leaf': randint(5, 30),
            'model__l2_regularization': [0.0, 1e-4, 1e-3, 1e-2, 1e-1],
        }
    elif model_name == 'LogReg':
        param_distributions = {
            'model__C': uniform(0.3, 3.0),
        }
    elif model_name == 'LightGBM' and LGBM_AVAILABLE:
        param_distributions = {
            'model__n_estimators': randint(600, 1500),
            'model__num_leaves': randint(31, 255),
            'model__learning_rate': uniform(0.02, 0.12),
            'model__min_child_samples': randint(10, 60),
            'model__subsample': uniform(0.6, 0.4),
            'model__colsample_bytree': uniform(0.6, 0.4),
        }
    elif model_name == 'CatBoost' and CATBOOST_AVAILABLE:
        param_distributions = {
            'model__iterations': randint(600, 1400),
            'model__depth': randint(4, 10),
            'model__learning_rate': uniform(0.02, 0.12),
            'model__l2_leaf_reg': uniform(1.0, 9.0),
        }
    else:
        return pipe, None

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=25 if model_name in ('RandomForest', 'ExtraTrees') else 30,
        scoring='accuracy',
        cv=cv,
        n_jobs=-1,
        random_state=random_state,
        verbose=0,
    )
    search.fit(X, y)
    print(f"Tuned {model_name}: best CV accuracy = {search.best_score_:.4f}")
    return search.best_estimator_, search.best_score_


def main(output_path: str = OUT_CSV):
    train, test = load_data(TRAIN_CSV, TEST_CSV)

    if 'drug_category' not in train.columns:
        raise ValueError("Target column 'drug_category' not found in training data.")
    if 'ID' not in train.columns or 'ID' not in test.columns:
        raise ValueError("'ID' column must be present in both train and test data.")

    feature_cols = [c for c in train.columns if c not in ['drug_category']]
    # Ensure features align between train and test
    feature_cols = [c for c in feature_cols if c in test.columns]

    X = train[feature_cols]
    y = train['drug_category']
    X_test = test[feature_cols]

    # Label encode target
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Evaluate candidate models via CV
    models = candidate_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = {}
    for name, pipe in models.items():
        scores = cross_val_score(pipe, X, y_enc, cv=cv, scoring='accuracy', n_jobs=-1)
        cv_scores[name] = float(np.mean(scores))
        print(f"Model {name}: CV accuracy = {cv_scores[name]:.4f}")

    # Pick best model and optionally tune
    best_name = max(cv_scores, key=cv_scores.get)
    best_pipe = models[best_name]
    tuned_pipe, tuned_score = quick_tune(best_name, best_pipe, X, y_enc)
    if tuned_pipe is not None:
        best_pipe = tuned_pipe
        if tuned_score is not None:
            cv_scores[best_name] = tuned_score

    # Fit on full training data
    best_pipe.fit(X, y_enc)

    # Predict test
    y_pred_enc = best_pipe.predict(X_test)
    y_pred = le.inverse_transform(y_pred_enc)

    # Build submission matching required format
    sub = pd.DataFrame({'ID': test['ID'], 'drug_category': y_pred})

    # Ensure order/format matches sample submission
    # If sample exists, enforce same column order
    if os.path.exists(SAMPLE_SUB_CSV):
        sample = pd.read_csv(SAMPLE_SUB_CSV)
        # If the sample submission has different ID values, align to it by order
        if len(sample) == len(sub):
            sub['ID'] = sample['ID'].values
        expected_cols = list(sample.columns)
        sub = sub[expected_cols]

    sub.to_csv(output_path, index=False)
    # Also save simple CV report
    cv_report_path = os.path.join(DATA_DIR, 'cv_results.csv')
    pd.DataFrame([
        {'model': k, 'cv_accuracy': v} for k, v in sorted(cv_scores.items(), key=lambda x: -x[1])
    ]).to_csv(cv_report_path, index=False)
    print(f"Wrote submission to: {output_path}")
    print(f"Selected model: {best_name} | CV scores saved to: {cv_report_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output', default=OUT_CSV, help='Path to write submission CSV')
    args = parser.parse_args()
    main(output_path=args.output)
