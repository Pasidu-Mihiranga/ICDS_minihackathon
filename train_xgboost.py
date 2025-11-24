import argparse
import os
import sys
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, LabelEncoder

warnings.filterwarnings("ignore", category=UserWarning)

try:
    import xgboost as xgb
except Exception as e:
    print("ERROR: xgboost is not installed or failed to import.")
    print(str(e))
    sys.exit(1)


@dataclass
class CVFoldResult:
    fold: int
    accuracy: float
    macro_f1: float
    best_iteration: int


def load_data(train_path: str, test_path: str, sample_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    sample_df = pd.read_csv(sample_path)
    return train_df, test_df, sample_df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    # Identify numeric and categorical columns
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    return preprocessor


def sample_params(rng: np.random.Generator, focused: bool = False) -> Dict:
    # Focused search near strong region, else broad
    if focused:
        return {
            "learning_rate": float(rng.uniform(0.015, 0.04)),
            "max_depth": int(rng.integers(6, 11)),
            "min_child_weight": float(rng.uniform(1.0, 7.0)),
            "subsample": float(rng.uniform(0.8, 0.95)),
            "colsample_bytree": float(rng.uniform(0.8, 0.95)),
            "gamma": float(rng.uniform(0.0, 2.5)),
            "reg_alpha": float(10 ** rng.uniform(-6, -1)),
            "reg_lambda": float(10 ** rng.uniform(-4, 1)),
        }
    return {
        "learning_rate": float(10 ** rng.uniform(-2.0, -0.7)),  # ~0.01 to ~0.2
        "max_depth": int(rng.integers(3, 11)),                  # 3..10
        "min_child_weight": float(rng.uniform(1.0, 8.0)),
        "subsample": float(rng.uniform(0.6, 1.0)),
        "colsample_bytree": float(rng.uniform(0.6, 1.0)),
        "gamma": float(rng.uniform(0.0, 3.0)),
        "reg_alpha": float(10 ** rng.uniform(-6, 0)),          # 1e-6 .. 1.0
        "reg_lambda": float(10 ** rng.uniform(-6, 1)),         # 1e-6 .. 10
    }


def evaluate_model(X_train, y_train, X_val, y_val, params: Dict, num_class: int, random_state: int, sample_weight=None) -> Tuple[float, float, int]:
    clf = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=num_class,
        tree_method="hist",
        eval_metric="mlogloss",
        n_estimators=3000,
        early_stopping_rounds=100,
        n_jobs=-1,
        random_state=random_state,
        **params,
    )
    clf.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
        sample_weight=sample_weight,
    )
    best_it = int(getattr(clf, "best_iteration", getattr(clf, "best_ntree_limit", 0)) or 0)
    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    macro_f1 = f1_score(y_val, y_pred, average="macro")
    return acc, macro_f1, best_it


def randomized_search(
    X: pd.DataFrame,
    y: np.ndarray,
    preprocessor: ColumnTransformer,
    n_search: int,
    random_state: int,
    num_class: int,
    use_class_weights: bool,
    focused: bool,
) -> Tuple[Dict, pd.DataFrame]:
    rng = np.random.default_rng(random_state)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    rows = []
    best_params = None
    best_score = -np.inf

    for i in range(1, n_search + 1):
        params = sample_params(rng, focused=focused)
        fold_scores = []
        fold_f1s = []
        fold_best_iter = []

        for train_idx, val_idx in skf.split(X, y):
            X_tr_df, X_val_df = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]

            prep = build_preprocessor(X_tr_df)
            X_tr = prep.fit_transform(X_tr_df)
            X_v = prep.transform(X_val_df)

            sw = None
            if use_class_weights:
                # class-balanced weights: N / (K * count_c)
                classes, counts = np.unique(y_tr, return_counts=True)
                N = len(y_tr)
                K = len(classes)
                weight_map = {c: N / (K * cnt) for c, cnt in zip(classes, counts)}
                sw = np.array([weight_map[c] for c in y_tr])

            acc, f1m, best_it = evaluate_model(X_tr, y_tr, X_v, y_val, params, num_class, random_state, sample_weight=sw)
            fold_scores.append(acc)
            fold_f1s.append(f1m)
            fold_best_iter.append(best_it)

        mean_acc = float(np.mean(fold_scores))
        mean_f1 = float(np.mean(fold_f1s))
        mean_best_it = int(np.mean([bi for bi in fold_best_iter if isinstance(bi, (int, np.integer))])) if any(isinstance(bi, (int, np.integer)) for bi in fold_best_iter) else 0

        row = {
            "trial": i,
            **params,
            "mean_acc": mean_acc,
            "mean_macro_f1": mean_f1,
            "mean_best_iteration": mean_best_it,
        }
        rows.append(row)

        if mean_acc > best_score:
            best_score = mean_acc
            best_params = params

        print(f"[Search {i:02d}/{n_search}] acc={mean_acc:.4f} f1={mean_f1:.4f} best_it~{mean_best_it} | params={params}")

    search_df = pd.DataFrame(rows).sort_values(by="mean_acc", ascending=False)
    print("Best params from search:", best_params)
    return best_params, search_df


def kfold_train_predict(
    X: pd.DataFrame,
    y: np.ndarray,
    X_test: pd.DataFrame,
    best_params: Dict,
    num_class: int,
    n_splits: int,
    random_state: int,
    use_class_weights: bool,
    refit_plus_perc: float,
) -> Tuple[np.ndarray, List[CVFoldResult]]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    test_pred_proba = None
    fold_results: List[CVFoldResult] = []

    fold_id = 0
    for train_idx, val_idx in skf.split(X, y):
        fold_id += 1
        X_tr_df, X_val_df = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        preprocessor = build_preprocessor(X_tr_df)
        X_tr = preprocessor.fit_transform(X_tr_df)
        X_v = preprocessor.transform(X_val_df)
        X_te = preprocessor.transform(X_test)

        clf = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=num_class,
            tree_method="hist",
            eval_metric="mlogloss",
            n_estimators=3000,
            early_stopping_rounds=100,
            n_jobs=-1,
            random_state=random_state + fold_id,
            **best_params,
        )
        sw_tr = None
        if use_class_weights:
            classes, counts = np.unique(y_tr, return_counts=True)
            N = len(y_tr)
            K = len(classes)
            weight_map = {c: N / (K * cnt) for c, cnt in zip(classes, counts)}
            sw_tr = np.array([weight_map[c] for c in y_tr])

        clf.fit(X_tr, y_tr, eval_set=[(X_v, y_val)], verbose=False, sample_weight=sw_tr)
        best_it = int(getattr(clf, "best_iteration", getattr(clf, "best_ntree_limit", 0)) or 0)

        y_val_pred = clf.predict(X_v)
        acc = accuracy_score(y_val, y_val_pred)
        macro_f1 = f1_score(y_val, y_val_pred, average="macro")
        fold_results.append(CVFoldResult(fold=fold_id, accuracy=acc, macro_f1=macro_f1, best_iteration=best_it))

        # Refit on full fold data (train+val) with n_estimators = best_it * (1 + refit_plus_perc)
        if best_it > 0 and refit_plus_perc > 0:
            X_full = preprocessor.fit_transform(pd.concat([X_tr_df, X_val_df], axis=0))
            y_full = np.concatenate([y_tr, y_val], axis=0)
            n_est = max(int(np.ceil(best_it * (1.0 + refit_plus_perc))), best_it)
            clf_refit = xgb.XGBClassifier(
                objective="multi:softprob",
                num_class=num_class,
                tree_method="hist",
                eval_metric="mlogloss",
                n_estimators=n_est,
                n_jobs=-1,
                random_state=random_state + 1000 + fold_id,
                **best_params,
            )
            sw_full = None
            if use_class_weights:
                classes_f, counts_f = np.unique(y_full, return_counts=True)
                Nf = len(y_full)
                Kf = len(classes_f)
                wmap = {c: Nf / (Kf * cnt) for c, cnt in zip(classes_f, counts_f)}
                sw_full = np.array([wmap[c] for c in y_full])
            clf_refit.fit(X_full, y_full, verbose=False, sample_weight=sw_full)
            X_te_ref = preprocessor.transform(X_test)
            proba = clf_refit.predict_proba(X_te_ref)
        else:
            proba = clf.predict_proba(X_te)
        test_pred_proba = proba if test_pred_proba is None else (test_pred_proba + proba)
        print(f"[Fold {fold_id}] acc={acc:.4f} f1={macro_f1:.4f} best_it={best_it}")

    test_pred_proba /= n_splits
    return test_pred_proba, fold_results


def align_and_save_submission(
    test_pred_labels: np.ndarray,
    output_path: str,
    id_col: str,
    target_col: str,
    test_df: pd.DataFrame,
    sample_df: pd.DataFrame | None = None,
) -> None:
    """
    Save a submission aligned to IDs in `test_df`.

    `sample_df` is only used to supply header names; we do not use its rows.
    """
    # Use test IDs so we are not relying on sampleSubmission row order
    if id_col not in test_df.columns:
        # fallback to sample if ID not present in test
        if sample_df is None:
            raise ValueError(f"ID column '{id_col}' not found in test and sample missing.")
        ids = sample_df[[id_col]].copy()
    else:
        ids = pd.DataFrame({id_col: test_df[id_col].values})

    sub = ids.copy()
    sub[target_col] = test_pred_labels
    # Ensure the final order is that of the test set
    sub.to_csv(output_path, index=False)
    print(f"Wrote XGBoost submission to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train XGBoost and create submission.")
    parser.add_argument("--train", default="data_minihackathon_train.csv")
    parser.add_argument("--test", default="data_minihackathon_test.csv")
    parser.add_argument("--sample", default="sampleSubmission.csv")
    parser.add_argument("-o", "--output", default="submission_xgb.csv")
    parser.add_argument("--cv-report", default="cv_results_xgb.csv")
    parser.add_argument("--search-report", default="cv_results_xgb_search.csv")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-search", type=int, default=20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--focused-search", action="store_true", help="Use focused param ranges around strong region.")
    parser.add_argument("--use-class-weights", action="store_true", help="Use class-balanced sample weights.")
    parser.add_argument("--refit-plus-perc", type=float, default=0.0, help="Refit each fold with n_estimators = best_iter * (1+perc).")
    args = parser.parse_args()

    train_df, test_df, sample_df = load_data(args.train, args.test, args.sample)

    # Derive id and target columns from sample
    id_col = sample_df.columns[0]
    target_col = sample_df.columns[1]

    if target_col not in train_df.columns:
        print(f"ERROR: Target column '{target_col}' not found in train.")
        sys.exit(1)

    # Split features/target and drop ID from features if present
    y_raw = train_df[target_col].values
    X = train_df.drop(columns=[target_col])
    if id_col in X.columns:
        X = X.drop(columns=[id_col])

    X_test = test_df.copy()
    if id_col in X_test.columns:
        X_test = X_test.drop(columns=[id_col])

    # Label encode target
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    num_class = len(le.classes_)
    print(f"Classes ({num_class}): {list(le.classes_)}")

    # Randomized parameter search (3-fold CV)
    base_preprocessor = build_preprocessor(X)
    best_params, search_df = randomized_search(
        X=X,
        y=y,
        preprocessor=base_preprocessor,
        n_search=args.n_search,
        random_state=args.random_state,
        num_class=num_class,
        use_class_weights=args.use_class_weights,
        focused=args.focused_search,
    )

    # Save search results
    search_df.to_csv(args.search_report, index=False)
    print(f"Saved search report to: {args.search_report}")

    # 5-fold CV training and test prediction averaging
    test_proba, fold_results = kfold_train_predict(
        X=X,
        y=y,
        X_test=X_test,
        best_params=best_params,
        num_class=num_class,
        n_splits=args.n_splits,
        random_state=args.random_state,
        use_class_weights=args.use_class_weights,
        refit_plus_perc=args.refit_plus_perc,
    )

    # Summarize CV results
    cv_rows = [
        {"fold": fr.fold, "accuracy": fr.accuracy, "macro_f1": fr.macro_f1, "best_iteration": fr.best_iteration}
        for fr in fold_results
    ]
    cv_df = pd.DataFrame(cv_rows)
    cv_df.loc["mean"] = {
        "fold": "mean",
        "accuracy": cv_df["accuracy"].astype(float).mean(),
        "macro_f1": cv_df["macro_f1"].astype(float).mean(),
        "best_iteration": int(cv_df["best_iteration"].astype(int).mean()),
    }
    cv_df.to_csv(args.cv_report, index=False)
    print(f"Saved CV report to: {args.cv_report}")

    # Decode predictions and align to sample IDs
    test_pred_idx = test_proba.argmax(axis=1)
    test_pred_labels = le.inverse_transform(test_pred_idx)

    align_and_save_submission(
        test_pred_labels=test_pred_labels,
        output_path=args.output,
        id_col=id_col,
        target_col=target_col,
        test_df=test_df,
        sample_df=sample_df,
    )

    # Print final CV summary
    mean_acc = float(cv_df.loc[cv_df.index[-1], "accuracy"])  # mean row
    mean_f1 = float(cv_df.loc[cv_df.index[-1], "macro_f1"])  # mean row
    print(f"XGBoost CV mean accuracy: {mean_acc:.4f} | macro_f1: {mean_f1:.4f}")


if __name__ == "__main__":
    main()
