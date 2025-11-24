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
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier

warnings.filterwarnings("ignore", category=UserWarning)

try:
    import xgboost as xgb
except Exception as e:
    print("ERROR: xgboost is required for stacking.")
    print(str(e))
    sys.exit(1)

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    from xgboost.core import XGBoostError
except Exception:
    class XGBoostError(Exception):
        pass

# Optional CatBoost
HAS_CATBOOST = False
try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    num = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True))])
    return ColumnTransformer([("num", num, numeric_cols), ("cat", cat, categorical_cols)])


def class_weights_array(y: np.ndarray) -> np.ndarray:
    classes, counts = np.unique(y, return_counts=True)
    N, K = len(y), len(classes)
    wmap = {c: N / (K * cnt) for c, cnt in zip(classes, counts)}
    return np.array([wmap[c] for c in y])


def load_best_xgb_params(search_csv: str) -> Dict:
    try:
        df = pd.read_csv(search_csv)
        row = df.iloc[0].to_dict()
        keys = ["learning_rate", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "gamma", "reg_alpha", "reg_lambda"]
        params = {}
        for k in keys:
            v = row.get(k, None)
            if v is None:
                continue
            if k == "max_depth":
                params[k] = int(round(float(v)))
            else:
                params[k] = float(v)
        return params
    except Exception:
        return {"learning_rate": 0.02, "max_depth": 8, "min_child_weight": 4.0, "subsample": 0.85, "colsample_bytree": 0.9, "gamma": 1.0, "reg_alpha": 1e-4, "reg_lambda": 1.0}


def stacking_oof(
    X: pd.DataFrame,
    y: np.ndarray,
    X_test: pd.DataFrame,
    num_class: int,
    xgb_params: Dict,
    use_lgbm: bool,
    use_catboost: bool,
    use_gpu: bool,
    n_splits: int,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # Will build per-model OOF probabilities (n_samples, num_class)
    oof_et = np.zeros((len(X), num_class))
    oof_xgb = np.zeros((len(X), num_class))
    oof_lgb = np.zeros((len(X), num_class)) if use_lgbm and HAS_LGBM else None
    oof_cat = np.zeros((len(X), num_class)) if use_catboost and HAS_CATBOOST else None

    test_et_sum = np.zeros((len(X_test), num_class))
    test_xgb_sum = np.zeros((len(X_test), num_class))
    test_lgb_sum = np.zeros((len(X_test), num_class)) if use_lgbm and HAS_LGBM else None
    test_cat_sum = np.zeros((len(X_test), num_class)) if use_catboost and HAS_CATBOOST else None

    fold_rows = []
    fold_id = 0

    for tr_idx, va_idx in skf.split(X, y):
        fold_id += 1
        X_tr_df, X_va_df = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        prep = build_preprocessor(X_tr_df)
        X_tr = prep.fit_transform(X_tr_df)
        X_va = prep.transform(X_va_df)
        X_te = prep.transform(X_test)

        # ExtraTrees
        et = ExtraTreesClassifier(n_estimators=1500, max_features="sqrt", min_samples_leaf=1, n_jobs=-1, random_state=random_state + fold_id, class_weight="balanced")
        et.fit(X_tr, y_tr)
        et_va = et.predict_proba(X_va)
        et_te = et.predict_proba(X_te)
        oof_et[va_idx] = et_va
        test_et_sum += et_te

        # XGBoost
        tree_method = "gpu_hist" if use_gpu else "hist"
        xgb_es = xgb.XGBClassifier(objective="multi:softprob", num_class=num_class, tree_method=tree_method, eval_metric="mlogloss", n_estimators=3000, early_stopping_rounds=100, n_jobs=-1, random_state=random_state + 100 + fold_id, **xgb_params)
        sw = class_weights_array(y_tr)
        try:
            xgb_es.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False, sample_weight=sw)
        except XGBoostError as e:
            if use_gpu:
                print("XGBoost GPU not available; falling back to CPU 'hist'.")
            xgb_es.set_params(tree_method="hist")
            xgb_es.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False, sample_weight=sw)
        xgb_va = xgb_es.predict_proba(X_va)
        oof_xgb[va_idx] = xgb_va

        best_it = int(getattr(xgb_es, "best_iteration", getattr(xgb_es, "best_ntree_limit", 0)) or 0)
        n_est = max(int(np.ceil(best_it * 1.1)), best_it if best_it > 0 else 500)
        xgb_final = xgb.XGBClassifier(objective="multi:softprob", num_class=num_class, tree_method=tree_method, eval_metric="mlogloss", n_estimators=n_est, n_jobs=-1, random_state=random_state + 200 + fold_id, **xgb_params)
        try:
            xgb_final.fit(X_tr, y_tr, verbose=False, sample_weight=sw)
        except XGBoostError as e:
            if use_gpu:
                print("XGBoost GPU not available on final fit; falling back to CPU 'hist'.")
            xgb_final.set_params(tree_method="hist")
            xgb_final.fit(X_tr, y_tr, verbose=False, sample_weight=sw)
        xgb_te = xgb_final.predict_proba(X_te)
        test_xgb_sum += xgb_te

        # LightGBM (optional)
        if use_lgbm and HAS_LGBM:
            device = "gpu" if use_gpu else "cpu"
            lgbm = lgb.LGBMClassifier(objective="multiclass", num_class=num_class, learning_rate=0.03, n_estimators=3000, subsample=0.85, colsample_bytree=0.9, reg_alpha=1e-3, reg_lambda=0.5, random_state=random_state + 300 + fold_id, n_jobs=-1, class_weight="balanced", device=device)
            lgbm.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="multi_logloss", callbacks=[lgb.early_stopping(100, verbose=False)])
            lgb_va = lgbm.predict_proba(X_va)
            oof_lgb[va_idx] = lgb_va
            best_it_l = getattr(lgbm, "best_iteration_", None)
            if best_it_l is None:
                best_it_l = 500
            lgbm_final = lgb.LGBMClassifier(objective="multiclass", num_class=num_class, learning_rate=0.03, n_estimators=int(np.ceil(best_it_l * 1.1)), subsample=0.85, colsample_bytree=0.9, reg_alpha=1e-3, reg_lambda=0.5, random_state=random_state + 400 + fold_id, n_jobs=-1, class_weight="balanced", device=device)
            lgbm_final.fit(pd.concat([X_tr_df, X_va_df], axis=0).pipe(prep.fit_transform), np.concatenate([y_tr, y_va]))
            lgb_te = lgbm.predict_proba(X_va)  # small reuse; we'll compute test via final model next line
            lgb_te = lgbm_final.predict_proba(X_te)
            test_lgb_sum += lgb_te

        # CatBoost (optional)
        if use_catboost and HAS_CATBOOST:
            # Convert to dense if sparse
            X_tr_cb = X_tr.toarray() if hasattr(X_tr, "toarray") else X_tr
            X_va_cb = X_va.toarray() if hasattr(X_va, "toarray") else X_va
            X_te_cb = X_te.toarray() if hasattr(X_te, "toarray") else X_te

            # Compute balanced class weights mapping for CatBoost
            classes, counts = np.unique(y_tr, return_counts=True)
            N, K = len(y_tr), len(classes)
            cw_map = {int(c): float(N / (K * cnt)) for c, cnt in zip(classes, counts)}

            cb = CatBoostClassifier(
                iterations=3000,
                learning_rate=0.03,
                depth=6,
                loss_function="MultiClass",
                eval_metric="MultiClass",
                random_seed=random_state + 500 + fold_id,
                od_type="Iter",
                od_wait=100,
                verbose=False,
                class_weights=cw_map,
            )
            cb.fit(X_tr_cb, y_tr, eval_set=(X_va_cb, y_va), use_best_model=True)
            cb_va = cb.predict_proba(X_va_cb)
            oof_cat[va_idx] = cb_va

            best_it_cb = getattr(cb, "get_best_iteration", None)
            if callable(best_it_cb):
                best_it_cb = best_it_cb()
            else:
                best_it_cb = 500
            cb_final = CatBoostClassifier(
                iterations=int(np.ceil(best_it_cb * 1.1)) if best_it_cb else 800,
                learning_rate=0.03,
                depth=6,
                loss_function="MultiClass",
                eval_metric="MultiClass",
                random_seed=random_state + 600 + fold_id,
                verbose=False,
                class_weights=cw_map,
            )
            # Fit on full fold data
            X_full_cb = prep.fit_transform(pd.concat([X_tr_df, X_va_df], axis=0))
            X_full_cb = X_full_cb.toarray() if hasattr(X_full_cb, "toarray") else X_full_cb
            y_full_cb = np.concatenate([y_tr, y_va])
            cb_final.fit(X_full_cb, y_full_cb)
            cb_te = cb_final.predict_proba(X_te_cb)
            test_cat_sum += cb_te

        # fold metrics using a simple average of base models on validation
        base_preds = xgb_va * 0.6 + et_va * 0.4
        if use_lgbm and HAS_LGBM:
            base_preds = (xgb_va * 0.5 + et_va * 0.3 + lgb_va * 0.2)
        y_va_pred = base_preds.argmax(axis=1)
        acc = accuracy_score(y_va, y_va_pred)
        f1m = f1_score(y_va, y_va_pred, average="macro")
        fold_rows.append({"fold": fold_id, "acc_base": acc, "macro_f1_base": f1m})

    # Build meta features from OOF
    feats = [oof_xgb, oof_et]
    if use_lgbm and HAS_LGBM:
        feats.append(oof_lgb)
    if use_catboost and HAS_CATBOOST:
        feats.append(oof_cat)
    X_oof_meta = np.hstack(feats)

    test_feats = [test_xgb_sum / n_splits, test_et_sum / n_splits]
    if use_lgbm and HAS_LGBM:
        test_feats.append(test_lgb_sum / n_splits)
    if use_catboost and HAS_CATBOOST:
        test_feats.append(test_cat_sum / n_splits)
    X_test_meta = np.hstack(test_feats)

    # Meta-learner: multinomial logistic regression on OOF probabilities
    meta = LogisticRegression(max_iter=2000, multi_class="multinomial", n_jobs=None)
    meta.fit(X_oof_meta, y)

    # OOF meta score
    oof_meta_pred = meta.predict(X_oof_meta)
    acc_oof = accuracy_score(y, oof_meta_pred)
    f1_oof = f1_score(y, oof_meta_pred, average="macro")
    fold_rows.append({"fold": "meta_oof", "acc_base": acc_oof, "macro_f1_base": f1_oof})

    cv_df = pd.DataFrame(fold_rows)
    return meta.predict_proba(X_test_meta), oof_meta_pred, cv_df


def main():
    parser = argparse.ArgumentParser(description="OOF Stacking: ET + XGB (+ LGB + CAT) -> Meta LR")
    parser.add_argument("--train", default="data_minihackathon_train.csv")
    parser.add_argument("--test", default="data_minihackathon_test.csv")
    parser.add_argument("--sample", default="sampleSubmission.csv")
    parser.add_argument("--xgb-search-report", default="cv_results_xgb_search_v2.csv")
    parser.add_argument("-o", "--output", default="submission_stacked.csv")
    parser.add_argument("--cv-report", default="cv_results_stacking.csv")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--use-lgbm", action="store_true")
    parser.add_argument("--use-catboost", action="store_true")
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--ids-from-sample", action="store_true", help="Force submission IDs to match sample's first column order")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    sample_df = pd.read_csv(args.sample)

    id_col = sample_df.columns[0]
    target_col = sample_df.columns[1]

    y_raw = train_df[target_col].values
    X = train_df.drop(columns=[target_col])
    if id_col in X.columns:
        X = X.drop(columns=[id_col])
    X_test = test_df.copy()
    # Align submission by test IDs only (sample used only for header names)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    num_class = len(le.classes_)

    xgb_params = load_best_xgb_params(args.xgb_search_report)

    test_proba, oof_pred, cv_df = stacking_oof(
        X=X,
        y=y,
        X_test=X_test.drop(columns=[id_col]) if id_col in X_test.columns else X_test,
        num_class=num_class,
        xgb_params=xgb_params,
        use_lgbm=args.use_lgbm,
        use_catboost=args.use_catboost,
        use_gpu=args.use_gpu,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )

    cv_df.to_csv(args.cv_report, index=False)
    print(f"Saved stacking CV report to: {args.cv_report}")

    test_pred_idx = test_proba.argmax(axis=1)
    test_pred_labels = le.inverse_transform(test_pred_idx)

    # Build per-ID predictions and align using sample's ID order for structure
    # Normalize ID dtype between sample and predictions to ensure correct merge
    if id_col in test_df.columns:
        id_pred_series = test_df[id_col].copy()
    else:
        id_pred_series = sample_df[id_col].copy()
    # Cast both to string for robust joining
    pred_df = pd.DataFrame({id_col: id_pred_series.astype(str).values,
                            target_col: test_pred_labels})

    # If forcing sample IDs, ignore key-merge and just replace ID column with sample's order
    if args.ids_from_sample:
        sub = sample_df[[id_col]].copy()
        sub[target_col] = test_pred_labels
    else:
        # Reorder strictly to sample ID order (ensures platform-expected ordering)
        if id_col in sample_df.columns:
            sub = sample_df[[id_col]].copy()
            sub[id_col] = sub[id_col].astype(str)
            sub = sub.merge(pred_df, on=id_col, how='left')
        else:
            sub = pred_df

    # Sanity check for any unmatched IDs
    missing = sub[target_col].isna().sum()
    if not args.ids_from_sample and missing:
        print(f"WARNING: {missing} predictions missing after alignment. Falling back to test order.")
        if id_col in test_df.columns:
            sub = pd.DataFrame({id_col: id_pred_series.values})
        else:
            sub = sample_df[[id_col]].copy()
        sub[target_col] = test_pred_labels

    sub.to_csv(args.output, index=False)
    print(f"Wrote stacked submission to: {args.output}")


if __name__ == "__main__":
    main()
