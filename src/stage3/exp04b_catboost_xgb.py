import os
import gc
import json
import time
import threading
import warnings
warnings.filterwarnings("ignore")
from datetime import date, timedelta
import numpy as np
import pandas as pd
import torch
import optuna
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss, brier_score_loss, f1_score
from catboost import CatBoostClassifier, CatBoostError
import xgboost as xgb

optuna.logging.set_verbosity(optuna.logging.WARNING)
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

os.makedirs("artifacts", exist_ok=True)
T0 = time.time()

_stop_hb = threading.Event()
def _hb():
    while not _stop_hb.wait(15.0):
        print(".", end="", flush=True)
threading.Thread(target=_hb, daemon=True).start()

FOLDS = [
    ("Fold 1 (Summer 22)", date(2021, 6, 1), date(2022, 5, 31), date(2022, 6, 15), date(2022, 8, 31)),
    ("Fold 2 (Autumn 22)", date(2021, 9, 1), date(2022, 8, 31), date(2022, 9, 15), date(2022, 11, 30)),
    ("Fold 3 (Winter 22-23)", date(2021, 12, 1), date(2022, 11, 30), date(2022, 12, 15), date(2023, 2, 28)),
    ("Fold 4 (Spring 23)", date(2022, 3, 1), date(2023, 2, 28), date(2023, 3, 15), date(2023, 5, 31)),
]

with open("artifacts/selected_features.json") as f:
    sel_info = json.load(f)
WIN_FEATURES = sel_info["features"]
BASE_CATS = ["AIRLINE_CODE", "ORIGIN", "DEST"]
CAT_COLS = [c for c in WIN_FEATURES if c in BASE_CATS]
NUM_COLS = [c for c in WIN_FEATURES if c not in CAT_COLS]
f0_cols_avail = pd.read_parquet("data/cache_folds/fold_0_va.parquet", columns=None).columns.tolist()
CB_EXTRA_CATS = ["AIRLINE_CODE", "ORIGIN", "DEST", "ROUTE", "ORIGIN_HOUR", "AIRLINE_ORIGIN"]
cb_cats = [c for c in CB_EXTRA_CATS if c in f0_cols_avail]
cb_feats = cb_cats + NUM_COLS

def load_fold(idx, cols, need_va=True):
    tr_cols = list(dict.fromkeys(cols + ["_meta_target", "_meta_sw", "FL_DATE"]))
    tr = pd.read_parquet(f"data/cache_folds/fold_{idx}_tr.parquet", columns=tr_cols)
    va = None
    if need_va:
        va_cols = list(dict.fromkeys(cols + ["_meta_target", "FL_DATE"]))
        va = pd.read_parquet(f"data/cache_folds/fold_{idx}_va.parquet", columns=va_cols)
    return tr, va

def best_thresh(y_true, y_prob):
    bf, bt = -1.0, 0.35
    for t in np.linspace(0.18, 0.52, 35):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > bf:
            bf, bt = f1, float(t)
    return bt

def eval_fold(y_true, y_prob, th=0.35):
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "pr_auc": float(average_precision_score(y_true, p)),
        "roc_auc": float(roc_auc_score(y_true, p)),
        "logloss": float(log_loss(y_true, p)),
        "brier": float(brier_score_loss(y_true, p)),
        "f1": float(f1_score(y_true, (p >= th).astype(int), zero_division=0)),
    }

def summarize(name, fm, runtime_s=0.0, extra=None):
    dfm = pd.DataFrame(fm)
    res = {
        "model": name,
        "pr_auc_mean": float(dfm["pr_auc"].mean()), "pr_auc_std": float(dfm["pr_auc"].std()),
        "roc_auc_mean": float(dfm["roc_auc"].mean()), "roc_auc_std": float(dfm["roc_auc"].std()),
        "logloss_mean": float(dfm["logloss"].mean()), "brier_mean": float(dfm["brier"].mean()),
        "f1_mean": float(dfm["f1"].mean()), "runtime_s": float(runtime_s), "per_fold": fm,
    }
    if extra:
        res.update(extra)
    print(f"[{name:32s}] PR-AUC={res['pr_auc_mean']:.4f}±{res['pr_auc_std']:.4f} | ROC-AUC={res['roc_auc_mean']:.4f} | LogLoss={res['logloss_mean']:.4f} | Brier={res['brier_mean']:.4f} | F1={res['f1_mean']:.4f} ({runtime_s:.1f}s)", flush=True)
    return res

model_results = []
oof_preds = {}

def fit_cb_safe(model_kwargs, X_tr_in, y_tr_in, sw_in, cat_feats, eval_set=None, es_rounds=None):
    fit_kw = {"sample_weight": sw_in, "cat_features": cat_feats, "verbose": False}
    if eval_set is not None:
        fit_kw["eval_set"] = eval_set
        fit_kw["early_stopping_rounds"] = es_rounds
    try:
        m = CatBoostClassifier(**model_kwargs)
        m.fit(X_tr_in, y_tr_in, **fit_kw)
        return m
    except CatBoostError:
        kw_fb = dict(model_kwargs)
        kw_fb["eval_metric"] = "AUC"
        m = CatBoostClassifier(**kw_fb)
        m.fit(X_tr_in, y_tr_in, **fit_kw)
        return m

def run_catboost(params):
    fm, oofs = [], []
    for idx, (_, _, tr_e, _, _) in enumerate(FOLDS):
        tr, va = load_fold(idx, cb_feats)
        X_tr = tr[cb_feats].copy()
        X_va = va[cb_feats].copy()
        y_tr, y_va = tr["_meta_target"].values, va["_meta_target"].values
        sw_tr = tr["_meta_sw"].values
        fl_tr = pd.to_datetime(tr["FL_DATE"])
        del tr, va
        gc.collect()
        for c in cb_cats:
            X_tr[c] = X_tr[c].astype(str)
            X_va[c] = X_va[c].astype(str)

        es_cut = pd.Timestamp(tr_e - timedelta(days=21))
        gap_cut = pd.Timestamp(tr_e - timedelta(days=28))
        m_itr, m_ies = fl_tr <= gap_cut, fl_tr >= es_cut

        p_es = dict(params)
        p_es["iterations"] = 2200
        m_es = fit_cb_safe(p_es, X_tr.loc[m_itr], y_tr[m_itr], sw_tr[m_itr], cb_cats, eval_set=(X_tr.loc[m_ies], y_tr[m_ies]), es_rounds=70)
        best_it = max(250, int((m_es.get_best_iteration() or 700) * 1.08))

        p_full = dict(params)
        p_full["iterations"] = best_it
        m_full = fit_cb_safe(p_full, X_tr, y_tr, sw_tr, cb_cats)
        p_tr = m_full.predict_proba(X_tr)[:, 1]
        p_va = m_full.predict_proba(X_va)[:, 1]
        fm.append(eval_fold(y_va, p_va, best_thresh(y_tr, p_tr)))
        oofs.append(p_va)
        del X_tr, X_va, m_es, m_full
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return fm, np.concatenate(oofs)

t0 = time.time()
cb_def_params = {"learning_rate": 0.055, "depth": 7, "l2_leaf_reg": 5.0, "task_type": "GPU", "random_seed": 42, "eval_metric": "PRAUC:use_weights=false"}
fm_cb_def, oof_cb_def = run_catboost(cb_def_params)
oof_preds["catboost_default"] = oof_cb_def
model_results.append(summarize("CatBoost_GPU_Default", fm_cb_def, time.time() - t0))

print("\nOptuna Tuning CatBoost GPU (12 trials on Fold 1 & Fold 3 Inner ES -> final fit on all 4 folds)...", flush=True)
t0 = time.time()
def cb_objective(trial):
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.09, log=True),
        "depth": trial.suggest_int("depth", 5, 9),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 25.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.1, 5.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.5),
        "task_type": "GPU", "random_seed": 42, "eval_metric": "PRAUC:use_weights=false",
    }
    aps = []
    for idx in [0, 2]:
        tr_e = FOLDS[idx][2]
        tr, _ = load_fold(idx, cb_feats, need_va=False)
        X_tr = tr[cb_feats].copy()
        y_tr = tr["_meta_target"].values
        sw_tr = tr["_meta_sw"].values
        fl_tr = pd.to_datetime(tr["FL_DATE"])
        del tr
        gc.collect()
        for c in cb_cats:
            X_tr[c] = X_tr[c].astype(str)
        es_cut = pd.Timestamp(tr_e - timedelta(days=21))
        gap_cut = pd.Timestamp(tr_e - timedelta(days=28))
        m_itr, m_ies = fl_tr <= gap_cut, fl_tr >= es_cut
        p_tr_cb = dict(params, iterations=1500)
        m = fit_cb_safe(p_tr_cb, X_tr.loc[m_itr], y_tr[m_itr], sw_tr[m_itr], cb_cats, eval_set=(X_tr.loc[m_ies], y_tr[m_ies]), es_rounds=50)
        aps.append(average_precision_score(y_tr[m_ies], m.predict_proba(X_tr.loc[m_ies])[:, 1]))
        del X_tr, m
        gc.collect()
    return float(np.mean(aps))

study_cb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
study_cb.optimize(cb_objective, n_trials=12)
best_cb_params = {**study_cb.best_params, "task_type": "GPU", "random_seed": 42, "eval_metric": "PRAUC:use_weights=false"}
print(f"Best CatBoost Optuna inner-ES PR-AUC={study_cb.best_value:.4f} | params={study_cb.best_params}", flush=True)

fm_cb_tuned, oof_cb_tuned = run_catboost(best_cb_params)
oof_preds["catboost_tuned"] = oof_cb_tuned
model_results.append(summarize("CatBoost_GPU_Optuna_Tuned", fm_cb_tuned, time.time() - t0, {"best_params": study_cb.best_params}))

def run_xgb(params):
    fm, oofs = [], []
    for idx, (_, _, tr_e, _, _) in enumerate(FOLDS):
        tr, va = load_fold(idx, WIN_FEATURES)
        X_tr = tr[WIN_FEATURES].copy()
        X_va = va[WIN_FEATURES].copy()
        for c in CAT_COLS:
            cat_type = pd.CategoricalDtype(categories=sorted(tr[c].astype(str).unique()))
            X_tr[c] = X_tr[c].astype(str).astype(cat_type)
            X_va[c] = X_va[c].astype(str).astype(cat_type)
        y_tr, y_va = tr["_meta_target"].values, va["_meta_target"].values
        sw_tr = tr["_meta_sw"].values

        es_cut = pd.Timestamp(tr_e - timedelta(days=21))
        gap_cut = pd.Timestamp(tr_e - timedelta(days=28))
        fl_tr = pd.to_datetime(tr["FL_DATE"])
        m_itr, m_ies = fl_tr <= gap_cut, fl_tr >= es_cut

        p_es = dict(params)
        p_es["n_estimators"] = 1400
        p_es["early_stopping_rounds"] = 50
        m_es = xgb.XGBClassifier(**p_es)
        m_es.fit(X_tr.loc[m_itr], y_tr[m_itr], sample_weight=sw_tr[m_itr], eval_set=[(X_tr.loc[m_ies], y_tr[m_ies])], verbose=False)
        best_n = max(150, int((m_es.best_iteration or 350) * 1.08))

        p_full = dict(params)
        p_full["n_estimators"] = best_n
        m_full = xgb.XGBClassifier(**p_full)
        m_full.fit(X_tr, y_tr, sample_weight=sw_tr, verbose=False)
        p_tr = m_full.predict_proba(X_tr)[:, 1]
        p_va = m_full.predict_proba(X_va)[:, 1]
        fm.append(eval_fold(y_va, p_va, best_thresh(y_tr, p_tr)))
        oofs.append(p_va)
        del tr, va, X_tr, X_va, m_es, m_full
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return fm, np.concatenate(oofs)

t0 = time.time()
xgb_def_params = {"learning_rate": 0.05, "max_depth": 7, "max_cat_threshold": 32, "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist", "device": "cuda", "enable_categorical": True, "eval_metric": "aucpr", "verbosity": 0, "random_state": 42}
fm_xgb_def, oof_xgb_def = run_xgb(xgb_def_params)
oof_preds["xgboost_default"] = oof_xgb_def
model_results.append(summarize("XGBoost_CUDA_Default", fm_xgb_def, time.time() - t0))

print("\nOptuna Tuning XGBoost CUDA (16 trials on Fold 1 & Fold 3 Inner ES -> final fit on all 4 folds)...", flush=True)
t0 = time.time()
def xgb_objective(trial):
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.08, log=True),
        "max_depth": trial.suggest_int("max_depth", 5, 9),
        "min_child_weight": trial.suggest_float("min_child_weight", 5.0, 200.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.95),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 20.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-1, 30.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 3.0),
        "max_cat_threshold": 32, "tree_method": "hist", "device": "cuda", "enable_categorical": True, "eval_metric": "aucpr", "verbosity": 0, "random_state": 42,
    }
    aps = []
    for idx in [0, 2]:
        tr_e = FOLDS[idx][2]
        tr, _ = load_fold(idx, WIN_FEATURES, need_va=False)
        X_tr = tr[WIN_FEATURES].copy()
        for c in CAT_COLS:
            X_tr[c] = X_tr[c].astype("category")
        y_tr = tr["_meta_target"].values
        sw_tr = tr["_meta_sw"].values
        es_cut = pd.Timestamp(tr_e - timedelta(days=21))
        gap_cut = pd.Timestamp(tr_e - timedelta(days=28))
        fl_tr = pd.to_datetime(tr["FL_DATE"])
        m_itr, m_ies = fl_tr <= gap_cut, fl_tr >= es_cut
        m = xgb.XGBClassifier(n_estimators=1200, early_stopping_rounds=40, **params)
        m.fit(X_tr.loc[m_itr], y_tr[m_itr], sample_weight=sw_tr[m_itr], eval_set=[(X_tr.loc[m_ies], y_tr[m_ies])], verbose=False)
        aps.append(average_precision_score(y_tr[m_ies], m.predict_proba(X_tr.loc[m_ies])[:, 1]))
        del tr, X_tr, m
        gc.collect()
    return float(np.mean(aps))

study_xgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
study_xgb.optimize(xgb_objective, n_trials=16)
best_xgb_params = {**study_xgb.best_params, "max_cat_threshold": 32, "tree_method": "hist", "device": "cuda", "enable_categorical": True, "eval_metric": "aucpr", "verbosity": 0, "random_state": 42}
print(f"Best XGBoost Optuna inner-ES PR-AUC={study_xgb.best_value:.4f} | params={study_xgb.best_params}", flush=True)

fm_xgb_tuned, oof_xgb_tuned = run_xgb(best_xgb_params)
oof_preds["xgboost_tuned"] = oof_xgb_tuned
model_results.append(summarize("XGBoost_CUDA_Optuna_Tuned", fm_xgb_tuned, time.time() - t0, {"best_params": study_xgb.best_params}))

pd.DataFrame(oof_preds).to_parquet("data/oof_04b.parquet", index=False)
with open("artifacts/res_04b.json", "w") as f:
    json.dump(model_results, f, indent=2)
with open("artifacts/optuna_cb_xgb.json", "w") as f:
    json.dump({
        "catboost": [{"trial": t.number, "value": t.value, "params": t.params} for t in study_cb.trials if t.value is not None],
        "xgboost": [{"trial": t.number, "value": t.value, "params": t.params} for t in study_xgb.trials if t.value is not None],
    }, f, indent=2)
_stop_hb.set()
print(f"Saved 04b outputs in {time.time()-T0:.1f}s!", flush=True)
