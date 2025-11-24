import argparse
import itertools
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
    print("ERROR: xgboost is required.")
    print(str(e))
    sys.exit(1)

try:
    import lightgbm as lgb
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


def get_class_weights(y: np.ndarray) -> Dict[int, float]:
    classes, counts = np.unique(y, return_counts=True)
    N, K = len(y), len(classes)
    return {c: N / (K * cnt) for c, cnt in zip(classes, counts)}


def prepare_models(X_train, y_train, num_class, xgb_params, random_state, use_lgbm=False):
    # ExtraTrees
    et = ExtraTreesClassifier(
        n_estimators=1200,
        max_features="sqrt",
        n_jobs=-1,
        random_state=random_state,
        class_weight="balanced",
    )

    # XGB (early stopping then refit will be handled outside)
    xgb_clf = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=num_class,
        tree_method="hist",
        eval_metric="mlogloss",
        n_estimators=3000,
        early_stopping_rounds=100,
        n_jobs=-1,
        random_state=random_state + 100,
        **xgb_params,
    )

    lgbm_clf, lgbm_refit = None, None
    if use_lgbm and HAS_LGBM:
        lgbm_clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=num_class,
            learning_rate=0.03,
            n_estimators=3000,
            subsample=0.85,
            colsample_bytree=0.9,
            reg_alpha=1e-3,
            reg_lambda=0.5,
            random_state=random_state + 200,
            n_jobs=-1,
            class_weight="balanced",
        )

    return et, xgb_clf, lgbm_clf


def load_best_xgb_params(search_csv: str) -> Dict:
    try:
        df = pd.read_csv(search_csv)
        row = df.iloc[0].to_dict()
        keys = [
            "learning_rate", "max_depth", "min_child_weight", "subsample",
            "colsample_bytree", "gamma", "reg_alpha", "reg_lambda"
        ]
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


def fold_models_predict(X, y, X_test, num_class, xgb_params, use_lgbm, random_state):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    n_samples_test = X_test.shape[0]
    # Collect per-fold predictions
    folds_model_val_proba = []  # list of dicts {model_name: proba_val}
    folds_model_test_proba = []
    folds_val_index = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        preproc = build_preprocessor(X_tr)
        X_tr_t = preproc.fit_transform(X_tr)
        X_val_t = preproc.transform(X_val)
        X_test_t = preproc.transform(X_test)

        et, xgb_clf, lgbm_clf = prepare_models(X_tr, y_tr, num_class, xgb_params, random_state + fold, use_lgbm)

        # ET fit
        et.fit(X_tr_t, y_tr)
        et_val_proba = et.predict_proba(X_val_t)
        et_test_proba = et.predict_proba(X_test_t)

        # XGB early stopping
        sw = None
        classes, counts = np.unique(y_tr, return_counts=True)
        N, K = len(y_tr), len(classes)
        weight_map = {c: N / (K * cnt) for c, cnt in zip(classes, counts)}
        sw = np.array([weight_map[c] for c in y_tr])

        xgb_clf.fit(X_tr_t, y_tr, eval_set=[(X_val_t, y_val)], verbose=False, sample_weight=sw)
        best_it = int(getattr(xgb_clf, "best_iteration", getattr(xgb_clf, "best_ntree_limit", 0)) or 0)
        xgb_val_proba = xgb_clf.predict_proba(X_val_t)

        # Refit XGB on full fold
        X_full = preproc.fit_transform(pd.concat([X_tr, X_val], axis=0))
        y_full = np.concatenate([y_tr, y_val])
        n_est = max(int(np.ceil(best_it * 1.1)), best_it if best_it > 0 else 500)
        xgb_refit = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=num_class,
            tree_method="hist",
            eval_metric="mlogloss",
            n_estimators=n_est,
            n_jobs=-1,
            random_state=random_state + 1000 + fold,
            **xgb_params,
        )
        sw_full = np.array([weight_map[c] for c in y_full])
        xgb_refit.fit(X_full, y_full, verbose=False, sample_weight=sw_full)
        xgb_test_proba = xgb_refit.predict_proba(X_test_t)

        lgb_val_proba = None
        lgb_test_proba = None
        if use_lgbm and HAS_LGBM:
            lgbm_clf.fit(X_tr_t, y_tr, eval_set=[(X_val_t, y_val)], eval_metric="multi_logloss", callbacks=[lgb.early_stopping(100, verbose=False)])
            best_it_l = getattr(lgbm_clf, "best_iteration_", None)
            if best_it_l is None:
                best_it_l = 500
            lgbm_refit = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=num_class,
                learning_rate=0.03,
                n_estimators=int(np.ceil(best_it_l * 1.1)),
                subsample=0.85,
                colsample_bytree=0.9,
                reg_alpha=1e-3,
                reg_lambda=0.5,
                random_state=random_state + 400 + fold,
                n_jobs=-1,
                class_weight="balanced",
            )
            lgbm_refit.fit(X_full, y_full)
            lgb_val_proba = lgbm_clf.predict_proba(X_val_t)
            lgb_test_proba = lgbm_refit.predict_proba(X_test_t)

        folds_model_val_proba.append({
            "et": et_val_proba,
            "xgb": xgb_val_proba,
            "lgb": lgb_val_proba,
            "val_idx": val_idx,
        })
        folds_model_test_proba.append({"et": et_test_proba, "xgb": xgb_test_proba, "lgb": lgb_test_proba})
        folds_val_index.append(val_idx)

        print(f"Fold {fold} done: ET val size={et_val_proba.shape[0]} XGB test shape={xgb_test_proba.shape}")

    return folds_model_val_proba, folds_model_test_proba


def search_weight_grid(folds_val, y, le, use_lgbm: bool, step: float = 0.1):
    # Weight grid for w_xgb, w_et, w_lgb sums to 1
    grid = []
    ws = np.arange(0.0, 1.0 + 1e-9, step)
    for w_x in ws:
        for w_e in ws:
            w_l = round(1.0 - w_x - w_e, 6)
            if w_l < -1e-9:
                continue
            if use_lgbm:
                if w_l < 0:
                    continue
                grid.append((w_x, w_e, w_l))
            else:
                # ignore lgb weight
                if w_l < -1e-9:
                    continue
                # normalize x+e
                s = w_x + w_e
                if s <= 0:
                    continue
                grid.append((w_x, w_e, 0.0))
    results = []

    for (w_x, w_e, w_l) in grid:
        accs = []
        f1s = []
        for fold_dict in folds_val:
            y_val_idx = fold_dict["val_idx"]
            # reconstruct y_val
            # we will compute predicted labels following the weight
            proba_et = fold_dict["et"]
            proba_xgb = fold_dict["xgb"]
            proba_lgb = fold_dict["lgb"] if "lgb" in fold_dict else None
            # normalize per config
            if use_lgbm:
                norm = (w_x + w_e + w_l)
                ens_proba = w_x * proba_xgb + w_e * proba_et + w_l * (proba_lgb if proba_lgb is not None else 0)
            else:
                norm = (w_x + w_e)
                ens_proba = (w_x * proba_xgb + w_e * proba_et) / norm

            y_pred_idx = ens_proba.argmax(axis=1)
            # need true y: we can get from the le but fold info not include y; so pass y_val in fold if needed
            # Instead we'll only compute metrics globally later by matching indices. We're going to accept simple approach:
            # compute acc by mapping to actual indices below.

            results.append((w_x, w_e, w_l))

    # Now compute metrics properly: for each combo, aggregate predictions across folds
    final_results = []
    for (w_x, w_e, w_l) in set(results):
        y_true_parts = []
        y_pred_parts = []
        for i, fold in enumerate(folds_val):
            proba_et = fold["et"]
            proba_xgb = fold["xgb"]
            proba_lgb = fold.get("lgb", None)
            if use_lgbm:
                ens_proba = w_x * proba_xgb + w_e * proba_et + w_l * (proba_lgb if proba_lgb is not None else 0)
                norm = (w_x + w_e + w_l)
            else:
                ens_proba = (w_x * proba_xgb + w_e * proba_et)
                norm = (w_x + w_e)
            ens_proba = ens_proba / norm
            y_pred_idx = ens_proba.argmax(axis=1)
            # true labels - we need the original labels; the y passed earlier is global but we need y_val per fold; we reconstruct using indices
            # We'll pass in y_indices externally - but here we don't have it. So we need to adjust approach.
            pass

    # We'll implement a different approach: during folds_model_val_proba, keep y_val as well.
    raise NotImplementedError("search_weight_grid called unexpectedly without labels")


def new_search(folds_val, folds_test, y, le, use_lgbm: bool, step: float = 0.1):
    # merges predictions across folds for each weight combo
    grid = []
    ws = np.arange(0.0, 1.0 + 1e-9, step)
    for w_x in ws:
        for w_e in ws:
            w_l = round(1.0 - w_x - w_e, 6)
            if w_l < -1e-9:
                continue
            if use_lgbm and w_l < 0:
                continue
            if not use_lgbm:
                if w_x + w_e <= 0:
                    continue
                w_l = 0.0
            grid.append((float(w_x), float(w_e), float(w_l)))

    best = None
    best_acc = -np.inf
    best_f1 = -np.inf
    records = []

    for (w_x, w_e, w_l) in grid:
        y_true = []
        y_pred = []
        for f_idx, fval in enumerate(folds_val):
            val_idx = fval["val_idx"]
            # NOTE: we will reconstruct the sliced y by using global y
            proba_et = fval["et"]
            proba_xgb = fval["xgb"]
            proba_lgb = fval.get("lgb", None)

            if use_lgbm:
                norm = w_x + w_e + w_l
                ens_proba = w_x * proba_xgb + w_e * proba_et + w_l * (proba_lgb if proba_lgb is not None else 0)
            else:
                norm = w_x + w_e
                ens_proba = w_x * proba_xgb + w_e * proba_et
            if norm <= 0:
                continue
            ens_proba = ens_proba / norm
            pred_idx = ens_proba.argmax(axis=1)
            # Now true labels for this fold
            y_true.extend(y[val_idx].tolist())
            y_pred.extend(pred_idx.tolist())

        acc = accuracy_score(y_true, y_pred)
        f1m = f1_score(y_true, y_pred, average="macro")
        records.append({"w_xgb": w_x, "w_et": w_e, "w_lgb": w_l, "acc": acc, "macro_f1": f1m})
        if acc > best_acc:
            best_acc = acc
            best_f1 = f1m
            best = (w_x, w_e, w_l)

    rec_df = pd.DataFrame(records).sort_values(by=["acc", "macro_f1"], ascending=False)
    return best, rec_df


def fit_final_ensemble_and_predict(X, y, X_test, num_class, xgb_params, best_weights, use_lgbm, random_state):
    w_x, w_e, w_l = best_weights
    # fit ET on full X
    preproc = build_preprocessor(X)
    X_t = preproc.fit_transform(X)
    X_test_t = preproc.transform(X_test)

    et = ExtraTreesClassifier(n_estimators=1200, max_features="sqrt", n_jobs=-1, random_state=random_state, class_weight="balanced")
    et.fit(X_t, y)
    et_test = et.predict_proba(X_test_t)

    # XGB - we will fit with best params and set n_estimators around 1000
    xgb_clf = xgb.XGBClassifier(objective="multi:softprob", num_class=num_class, tree_method="hist", eval_metric="mlogloss", n_estimators=1500, n_jobs=-1, random_state=random_state + 11, **xgb_params)
    sw = None
    classes, counts = np.unique(y, return_counts=True)
    N, K = len(y), len(classes)
    wmap = {c: N / (K * cnt) for c, cnt in zip(classes, counts)}
    sw = np.array([wmap[c] for c in y])
    xgb_clf.fit(X_t, y, verbose=False, sample_weight=sw)
    xgb_test = xgb_clf.predict_proba(X_test_t)

    lgb_test = None
    if use_lgbm and HAS_LGBM:
        lgbm = lgb.LGBMClassifier(objective="multiclass", num_class=num_class, learning_rate=0.03, n_estimators=1000, subsample=0.85, colsample_bytree=0.9, reg_alpha=1e-3, reg_lambda=0.5, random_state=random_state + 22, n_jobs=-1, class_weight="balanced")
        lgbm.fit(X_t, y)
        lgb_test = lgbm.predict_proba(X_test_t)

    if use_lgbm and lgb_test is not None:
        ens_test = (w_x * xgb_test + w_e * et_test + w_l * lgb_test) / (w_x + w_e + w_l)
    else:
        ens_test = (w_x * xgb_test + w_e * et_test) / (w_x + w_e)
    return ens_test


def main():
    parser = argparse.ArgumentParser(description="Perform weight sweep for ensemble and generate final submission")
    parser.add_argument("--train", default="data_minihackathon_train.csv")
    parser.add_argument("--test", default="data_minihackathon_test.csv")
    parser.add_argument("--sample", default="sampleSubmission.csv")
    parser.add_argument("--xgb-search-report", default="cv_results_xgb_search_v2.csv")
    parser.add_argument("--output", default="submission_final.csv")
    parser.add_argument("--cv-report", default="cv_results_final.csv")
    parser.add_argument("--grid-step", type=float, default=0.1)
    parser.add_argument("--use-lgbm", action="store_true")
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

    folds_val, folds_test = fold_models_predict(X, y, X_test, num_class, xgb_params, args.use_lgbm, args.random_state)

    # attach y for each fold - the fold list contains val_idx so we'll map
    best, rec_df = new_search(folds_val, folds_test, y, le, args.use_lgbm, args.grid_step)
    rec_df.to_csv(args.cv_report, index=False)
    print(f"Saved search results to: {args.cv_report}")
    print(f"Best weights: {best}")

    # build final submission
    ens_test = fit_final_ensemble_and_predict(X, y, X_test, num_class, xgb_params, best, args.use_lgbm, args.random_state)

    test_pred_idx = ens_test.argmax(axis=1)
    test_pred_labels = le.inverse_transform(test_pred_idx)

    # Only use sample header, but align IDs from the test set
    if id_col in X_test.columns:
        sub = pd.DataFrame({id_col: X_test[id_col].values})
    else:
        sub = sample_df[[id_col]].copy()
    sub[target_col] = test_pred_labels
    sub.to_csv(args.output, index=False)
    print(f"Wrote final submission to: {args.output}")


if __name__ == '__main__':
    main()
