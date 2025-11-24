import argparse
import sys
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.ensemble import ExtraTreesClassifier

warnings.filterwarnings("ignore", category=UserWarning)

try:
    import xgboost as xgb
except Exception as e:
    print("ERROR: xgboost is required for the ensemble.")
    print(str(e))
    sys.exit(1)

try:
    import lightgbm as lgb  # optional
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False


def load_data(train_path: str, test_path: str, sample_path: str):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    sample_df = pd.read_csv(sample_path)
    return train_df, test_df, sample_df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    return ColumnTransformer([
        ("num", num, num_cols),
        ("cat", cat, cat_cols),
    ])


def class_weights(y: np.ndarray) -> np.ndarray:
    classes, counts = np.unique(y, return_counts=True)
    N, K = len(y), len(classes)
    wmap = {c: N / (K * cnt) for c, cnt in zip(classes, counts)}
    return np.array([wmap[c] for c in y])


def load_best_xgb_params(search_csv: str) -> Dict:
    try:
        df = pd.read_csv(search_csv)
        if df.empty:
            raise ValueError("Empty search report")
        row = df.iloc[0].to_dict()
        keys = [
            "learning_rate", "max_depth", "min_child_weight", "subsample",
            "colsample_bytree", "gamma", "reg_alpha", "reg_lambda"
        ]
        params = {}
        for k in keys:
            if k not in row:
                raise KeyError(f"Missing key {k} in search report")
            v = row[k]
            if k in ("max_depth",):
                params[k] = int(round(float(v)))
            else:
                params[k] = float(v)
        return params
    except Exception as e:
        print("WARNING: Failed to load XGB best params, falling back to defaults.")
        print(str(e))
        return {
            "learning_rate": 0.02,
            "max_depth": 8,
            "min_child_weight": 4.0,
            "subsample": 0.85,
            "colsample_bytree": 0.9,
            "gamma": 1.0,
            "reg_alpha": 1e-4,
            "reg_lambda": 1.0,
        }


def kfold_ensemble(
    X: pd.DataFrame,
    y: np.ndarray,
    X_test: pd.DataFrame,
    num_class: int,
    id_col: str,
    w_xgb: float,
    w_et: float,
    include_lgbm: bool,
    w_lgbm: float,
    xgb_params: Dict,
    random_state: int,
) -> Tuple[np.ndarray, pd.DataFrame]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    fold_rows = []
    test_proba_sum = None

    fold_id = 0
    for train_idx, val_idx in skf.split(X, y):
        fold_id += 1
        X_tr_df, X_val_df = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        prep = build_preprocessor(X_tr_df)
        X_tr = prep.fit_transform(X_tr_df)
        X_val = prep.transform(X_val_df)
        X_te = prep.transform(X_test)

        # ExtraTrees (class_weight balanced)
        et = ExtraTreesClassifier(
            n_estimators=1000,
            max_features="sqrt",
            n_jobs=-1,
            random_state=random_state + fold_id,
            class_weight="balanced",
        )
        et.fit(X_tr, y_tr)
        et_val_proba = et.predict_proba(X_val)
        et_te_proba = et.predict_proba(X_te)

        # XGBoost with early stopping then refit +10%
        xgb_es = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=num_class,
            tree_method="hist",
            eval_metric="mlogloss",
            n_estimators=3000,
            early_stopping_rounds=100,
            n_jobs=-1,
            random_state=random_state + 100 + fold_id,
            **xgb_params,
        )
        sw = class_weights(y_tr)
        xgb_es.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False, sample_weight=sw)
        best_it = int(getattr(xgb_es, "best_iteration", getattr(xgb_es, "best_ntree_limit", 0)) or 0)
        xgb_val_proba = xgb_es.predict_proba(X_val)

        # Refit on full fold data without early stopping
        X_full = prep.fit_transform(pd.concat([X_tr_df, X_val_df], axis=0))
        y_full = np.concatenate([y_tr, y_val])
        n_est = max(int(np.ceil(best_it * 1.1)), best_it if best_it > 0 else 500)
        xgb_final = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=num_class,
            tree_method="hist",
            eval_metric="mlogloss",
            n_estimators=n_est,
            n_jobs=-1,
            random_state=random_state + 200 + fold_id,
            **xgb_params,
        )
        sw_full = class_weights(y_full)
        xgb_final.fit(X_full, y_full, verbose=False, sample_weight=sw_full)
        X_te_ref = prep.transform(X_test)
        xgb_te_proba = xgb_final.predict_proba(X_te_ref)

        # Optional LightGBM
        lgb_val_proba = None
        lgb_te_proba = None
        if include_lgbm and HAS_LGBM:
            lgbm = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=num_class,
                learning_rate=0.03,
                n_estimators=3000,
                subsample=0.85,
                colsample_bytree=0.9,
                reg_alpha=1e-3,
                reg_lambda=0.5,
                random_state=random_state + 300 + fold_id,
                n_jobs=-1,
                class_weight="balanced",
            )
            lgbm.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric="multi_logloss", callbacks=[lgb.early_stopping(100, verbose=False)])
            best_it_l = getattr(lgbm, "best_iteration_", None)
            if best_it_l is None:
                best_it_l = 500
            # Refit
            lgbm_final = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=num_class,
                learning_rate=0.03,
                n_estimators=int(np.ceil(best_it_l * 1.1)),
                subsample=0.85,
                colsample_bytree=0.9,
                reg_alpha=1e-3,
                reg_lambda=0.5,
                random_state=random_state + 400 + fold_id,
                n_jobs=-1,
                class_weight="balanced",
            )
            lgbm_final.fit(X_full, y_full)
            lgb_val_proba = lgbm.predict_proba(X_val)
            lgb_te_proba = lgbm_final.predict_proba(X_te_ref)

        # Validation ensemble scoring
        ens_val_proba = w_xgb * xgb_val_proba + w_et * et_val_proba
        if include_lgbm and HAS_LGBM and lgb_val_proba is not None:
            ens_val_proba = ens_val_proba + w_lgbm * lgb_val_proba
            norm = (w_xgb + w_et + w_lgbm)
        else:
            norm = (w_xgb + w_et)
        ens_val_proba /= norm

        y_val_pred_ens = ens_val_proba.argmax(axis=1)
        acc_ens = accuracy_score(y_val, y_val_pred_ens)
        f1_ens = f1_score(y_val, y_val_pred_ens, average="macro")

        # Fold metrics
        y_val_pred_et = et_val_proba.argmax(axis=1)
        y_val_pred_xgb = xgb_val_proba.argmax(axis=1)
        acc_et = accuracy_score(y_val, y_val_pred_et)
        f1_et = f1_score(y_val, y_val_pred_et, average="macro")
        acc_xgb = accuracy_score(y_val, y_val_pred_xgb)
        f1_xgb = f1_score(y_val, y_val_pred_xgb, average="macro")

        fold_rows.append({
            "fold": fold_id,
            "acc_et": acc_et, "f1_et": f1_et,
            "acc_xgb": acc_xgb, "f1_xgb": f1_xgb,
            "acc_ensemble": acc_ens, "f1_ensemble": f1_ens,
        })

        # Test predictions (ensemble)
        ens_te_proba = w_xgb * xgb_te_proba + w_et * et_te_proba
        if include_lgbm and HAS_LGBM and lgb_te_proba is not None:
            ens_te_proba = ens_te_proba + w_lgbm * lgb_te_proba
            norm_te = (w_xgb + w_et + w_lgbm)
        else:
            norm_te = (w_xgb + w_et)
        ens_te_proba /= norm_te

        test_proba_sum = ens_te_proba if test_proba_sum is None else (test_proba_sum + ens_te_proba)
        print(f"[Fold {fold_id}] et_acc={acc_et:.4f} xgb_acc={acc_xgb:.4f} ens_acc={acc_ens:.4f}")

    test_proba = test_proba_sum / 5.0
    cv_df = pd.DataFrame(fold_rows)
    cv_df.loc['mean'] = {
        'fold': 'mean',
        'acc_et': cv_df['acc_et'].mean(), 'f1_et': cv_df['f1_et'].mean(),
        'acc_xgb': cv_df['acc_xgb'].mean(), 'f1_xgb': cv_df['f1_xgb'].mean(),
        'acc_ensemble': cv_df['acc_ensemble'].mean(), 'f1_ensemble': cv_df['f1_ensemble'].mean(),
    }
    return test_proba, cv_df


def main():
    parser = argparse.ArgumentParser(description="Soft-vote ensemble: ExtraTrees + XGBoost (+ optional LightGBM)")
    parser.add_argument("--train", default="data_minihackathon_train.csv")
    parser.add_argument("--test", default="data_minihackathon_test.csv")
    parser.add_argument("--sample", default="sampleSubmission.csv")
    parser.add_argument("-o", "--output", default="submission_ensemble.csv")
    parser.add_argument("--cv-report", default="cv_results_ensemble.csv")
    parser.add_argument("--xgb-search-report", default="cv_results_xgb_search_v2.csv")
    parser.add_argument("--w-xgb", type=float, default=0.6)
    parser.add_argument("--w-et", type=float, default=0.4)
    parser.add_argument("--include-lgbm", action="store_true")
    parser.add_argument("--w-lgbm", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    train_df, test_df, sample_df = load_data(args.train, args.test, args.sample)
    id_col = sample_df.columns[0]
    target_col = sample_df.columns[1]

    y_raw = train_df[target_col].values
    X = train_df.drop(columns=[target_col])
    if id_col in X.columns:
        X = X.drop(columns=[id_col])
    X_test = test_df.copy()
    if id_col in X_test.columns:
        X_test = X_test.drop(columns=[id_col])

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    num_class = len(le.classes_)

    xgb_params = load_best_xgb_params(args.xgb_search_report)

    test_proba, cv_df = kfold_ensemble(
        X=X,
        y=y,
        X_test=X_test,
        num_class=num_class,
        id_col=id_col,
        w_xgb=args.w_xgb,
        w_et=args.w_et,
        include_lgbm=args.include_lgbm,
        w_lgbm=args.w_lgbm,
        xgb_params=xgb_params,
        random_state=args.random_state,
    )

    # Save CV report
    cv_df.to_csv(args.cv_report, index=False)
    print(f"Saved ensemble CV report to: {args.cv_report}")

    # Decode and align
    test_pred_idx = test_proba.argmax(axis=1)
    test_pred_labels = le.inverse_transform(test_pred_idx)

    # Use IDs from `test_df` (we only use sample_df for column names/structure)
    if id_col in test_df.columns:
        sub = pd.DataFrame({id_col: test_df[id_col].values})
    else:
        sub = sample_df[[id_col]].copy()
    sub[target_col] = test_pred_labels
    sub.to_csv(args.output, index=False)
    print(f"Wrote ensemble submission to: {args.output}")


if __name__ == "__main__":
    main()
