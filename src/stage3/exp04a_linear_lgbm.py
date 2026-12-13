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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import lightgbm as lgb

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

try:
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
    N_CPUS = os.cpu_count() or 2
    LOW_CPU = N_CPUS <= 2
    print(f"Exp04a Loaded WIN_FEATURES: {len(WIN_FEATURES)} (cats={len(CAT_COLS)}, nums={len(NUM_COLS)}, CPUs={N_CPUS})", flush=True)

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

    t0 = time.time()
    tr0, _ = load_fold(0, CAT_COLS + NUM_COLS, need_va=False)
    fl0 = pd.to_datetime(tr0["FL_DATE"])
    es_cut0 = pd.Timestamp(FOLDS[0][2] - timedelta(days=21))
    gap_cut0 = pd.Timestamp(FOLDS[0][2] - timedelta(days=28))
    tr0_itr = tr0.loc[fl0 <= gap_cut0].iloc[-400000:]
    tr0_ies = tr0.loc[fl0 >= es_cut0]
    med0 = tr0_itr[NUM_COLS].median()
    X_itr = tr0_itr[CAT_COLS + NUM_COLS].copy()
    X_ies = tr0_ies[CAT_COLS + NUM_COLS].copy()
    for c in CAT_COLS:
        X_itr[c] = X_itr[c].astype(str)
        X_ies[c] = X_ies[c].astype(str)
    X_itr[NUM_COLS] = X_itr[NUM_COLS].fillna(med0)
    X_ies[NUM_COLS] = X_ies[NUM_COLS].fillna(med0)

    c_scores = {}
    for c_val in [0.01, 0.1, 1.0, 5.0]:
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ])
        pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(C=c_val, max_iter=200, solver="lbfgs"))])
        pipe.fit(X_itr, tr0_itr["_meta_target"].values)
        c_scores[c_val] = float(average_precision_score(tr0_ies["_meta_target"].values, pipe.predict_proba(X_ies)[:, 1]))
    del tr0, tr0_itr, tr0_ies, X_itr, X_ies
    gc.collect()
    best_c = max(c_scores, key=c_scores.get)
    print(f"LogReg C tuning on inner-train ES: {c_scores} -> best C={best_c}", flush=True)

    fm_lr, oof_lr_list = [], []
    for idx in range(len(FOLDS)):
        tr, va = load_fold(idx, CAT_COLS + NUM_COLS)
        tr_sub = tr.iloc[-1200000:].reset_index(drop=True) if len(tr) > 1200000 else tr
        med = tr_sub[NUM_COLS].median()
        X_tr = tr_sub[CAT_COLS + NUM_COLS].copy()
        X_va = va[CAT_COLS + NUM_COLS].copy()
        for c in CAT_COLS:
            X_tr[c] = X_tr[c].astype(str)
            X_va[c] = X_va[c].astype(str)
        X_tr[NUM_COLS] = X_tr[NUM_COLS].fillna(med)
        X_va[NUM_COLS] = X_va[NUM_COLS].fillna(med)
        y_tr, y_va = tr_sub["_meta_target"].values, va["_meta_target"].values
        sw_tr = tr_sub["_meta_sw"].values
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ])
        pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(C=best_c, max_iter=250, solver="lbfgs"))])
        pipe.fit(X_tr, y_tr, clf__sample_weight=sw_tr)
        p_tr_tail = pipe.predict_proba(X_tr.iloc[-200000:])[:, 1]
        p_va = pipe.predict_proba(X_va)[:, 1]
        fm_lr.append(eval_fold(y_va, p_va, best_thresh(y_tr[-200000:], p_tr_tail)))
        oof_lr_list.append(p_va)
        del tr, va, tr_sub, X_tr, X_va, pipe
        gc.collect()
    oof_preds["logreg_selected"] = np.concatenate(oof_lr_list)
    model_results.append(summarize(f"LogReg_L2_Selected(C={best_c})", fm_lr, time.time() - t0, {"best_params": {"C": best_c}}))

    def run_lgbm(params, use_linear_tree=False, max_rows=None):
        fm, oofs = [], []
        feat_use = NUM_COLS if use_linear_tree else WIN_FEATURES
        cats_use = [] if use_linear_tree else CAT_COLS
        eff_max = max_rows
        if eff_max is None and LOW_CPU:
            eff_max = 1600000

        for idx, (_, _, tr_e, _, _) in enumerate(FOLDS):
            tr, va = load_fold(idx, feat_use)
            tr_sub = tr.iloc[-eff_max:].reset_index(drop=True) if (eff_max is not None and len(tr) > eff_max) else tr
            X_tr = tr_sub[feat_use].copy()
            X_va = va[feat_use].copy()
            if use_linear_tree:
                med = X_tr.median()
                X_tr = X_tr.fillna(med)
                X_va = X_va.fillna(med)
            else:
                for c in cats_use:
                    cat_type = pd.CategoricalDtype(categories=sorted(tr_sub[c].astype(str).unique()))
                    X_tr[c] = X_tr[c].astype(str).astype(cat_type)
                    X_va[c] = X_va[c].astype(str).astype(cat_type)
            y_tr, y_va = tr_sub["_meta_target"].values, va["_meta_target"].values
            sw_tr = tr_sub["_meta_sw"].values

            es_cut = pd.Timestamp(tr_e - timedelta(days=21))
            gap_cut = pd.Timestamp(tr_e - timedelta(days=28))
            fl_tr = pd.to_datetime(tr_sub["FL_DATE"])
            m_itr, m_ies = (fl_tr <= gap_cut).values, (fl_tr >= es_cut).values

            X_itr_es = X_tr.loc[m_itr]
            y_itr_es = y_tr[m_itr]
            sw_itr_es = sw_tr[m_itr]
            if LOW_CPU and len(X_itr_es) > 700000:
                X_itr_es = X_itr_es.iloc[-700000:]
                y_itr_es = y_itr_es[-700000:]
                sw_itr_es = sw_itr_es[-700000:]

            p_es = dict(params)
            p_es["n_estimators"] = 500 if use_linear_tree else 1400
            m_es = lgb.LGBMClassifier(**p_es)
            m_es.fit(X_itr_es, y_itr_es, sample_weight=sw_itr_es, eval_set=[(X_tr.loc[m_ies], y_tr[m_ies])], callbacks=[lgb.early_stopping(45, verbose=False)])
            best_n = max(120, int((m_es.best_iteration_ or 300) * 1.08))
            if use_linear_tree:
                best_n = min(best_n, 500)

            p_full = dict(params)
            p_full["n_estimators"] = best_n
            m_full = lgb.LGBMClassifier(**p_full)
            m_full.fit(X_tr, y_tr, sample_weight=sw_tr)
            p_tr_tail = m_full.predict_proba(X_tr.iloc[-200000:])[:, 1]
            p_va = m_full.predict_proba(X_va)[:, 1]
            fm.append(eval_fold(y_va, p_va, best_thresh(y_tr[-200000:], p_tr_tail)))
            oofs.append(p_va)
            del tr, va, tr_sub, X_tr, X_va, m_es, m_full
            gc.collect()
        return fm, np.concatenate(oofs)

    t0 = time.time()
    lgb_def_params = {"learning_rate": 0.05, "num_leaves": 63, "colsample_bytree": 0.8, "subsample": 0.8, "subsample_freq": 1, "force_col_wise": True, "random_state": 42, "n_jobs": -1, "verbose": -1}
    fm_lgb_def, oof_lgb_def = run_lgbm(lgb_def_params, use_linear_tree=False)
    oof_preds["lgbm_default"] = oof_lgb_def
    model_results.append(summarize("LightGBM_Default_Selected", fm_lgb_def, time.time() - t0))

    t0 = time.time()
    lgb_lin_params = {"linear_tree": True, "learning_rate": 0.04, "num_leaves": 31, "max_bin": 127, "min_child_samples": 400, "linear_lambda": 1.0, "colsample_bytree": 0.8, "subsample": 0.8, "subsample_freq": 1, "force_col_wise": True, "random_state": 42, "n_jobs": -1, "verbose": -1}
    fm_lgb_lin, oof_lgb_lin = run_lgbm(lgb_lin_params, use_linear_tree=True, max_rows=350000)
    oof_preds["lgbm_linear_tree"] = oof_lgb_lin
    model_results.append(summarize("LightGBM_LinearTree(ts9)", fm_lgb_lin, time.time() - t0))

    print("\nOptuna Tuning LightGBM (12 trials on Fold 1 & Fold 3 Inner ES)...", flush=True)
    t0 = time.time()
    def lgb_objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 140),
            "max_depth": trial.suggest_int("max_depth", 6, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 40, 400),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 20.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 30.0, log=True),
            "path_smooth": trial.suggest_float("path_smooth", 0.0, 10.0),
            "max_bin": 255, "force_col_wise": True, "random_state": 42, "n_jobs": -1, "verbose": -1,
        }
        aps = []
        for idx in [0, 2]:
            tr_e = FOLDS[idx][2]
            tr, _ = load_fold(idx, WIN_FEATURES, need_va=False)
            es_cut = pd.Timestamp(tr_e - timedelta(days=21))
            gap_cut = pd.Timestamp(tr_e - timedelta(days=28))
            fl_tr = pd.to_datetime(tr["FL_DATE"])
            m_itr, m_ies = fl_tr <= gap_cut, fl_tr >= es_cut
            tr_itr = tr.loc[m_itr].iloc[-250000:]
            tr_ies = tr.loc[m_ies]
            X_itr = tr_itr[WIN_FEATURES].copy()
            X_ies = tr_ies[WIN_FEATURES].copy()
            for c in CAT_COLS:
                cat_type = pd.CategoricalDtype(categories=sorted(tr_itr[c].astype(str).unique()))
                X_itr[c] = X_itr[c].astype(str).astype(cat_type)
                X_ies[c] = X_ies[c].astype(str).astype(cat_type)
            m = lgb.LGBMClassifier(n_estimators=900, **params)
            m.fit(X_itr, tr_itr["_meta_target"].values, sample_weight=tr_itr["_meta_sw"].values, eval_set=[(X_ies, tr_ies["_meta_target"].values)], callbacks=[lgb.early_stopping(35, verbose=False)])
            aps.append(average_precision_score(tr_ies["_meta_target"].values, m.predict_proba(X_ies)[:, 1]))
            del tr, tr_itr, tr_ies, X_itr, X_ies, m
            gc.collect()
        return float(np.mean(aps))

    study_lgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study_lgb.optimize(lgb_objective, n_trials=12)
    best_lgb_params = {**study_lgb.best_params, "subsample_freq": 1, "force_col_wise": True, "random_state": 42, "n_jobs": -1, "verbose": -1}
    print(f"Best LGBM Optuna inner-ES PR-AUC={study_lgb.best_value:.4f} | params={study_lgb.best_params}", flush=True)

    fm_lgb_tuned, oof_lgb_tuned = run_lgbm(best_lgb_params, use_linear_tree=False)
    oof_preds["lgbm_tuned"] = oof_lgb_tuned
    model_results.append(summarize("LightGBM_Optuna_Tuned", fm_lgb_tuned, time.time() - t0, {"best_params": study_lgb.best_params}))

    pd.DataFrame(oof_preds).to_parquet("data/oof_04a.parquet", index=False)
    with open("artifacts/res_04a.json", "w") as f:
        json.dump(model_results, f, indent=2)
    with open("artifacts/optuna_lgb.json", "w") as f:
        json.dump([{"trial": t.number, "value": t.value, "params": t.params} for t in study_lgb.trials if t.value is not None], f, indent=2)
    print(f"Saved 04a outputs in {time.time()-T0:.1f}s!", flush=True)
finally:
    _stop_hb.set()
