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
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss, brier_score_loss, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from scipy.stats import rankdata
from scipy.optimize import minimize
from scipy.special import expit

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

os.makedirs("artifacts", exist_ok=True)
T0 = time.time()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

def load_fold(idx, cols):
    tr_cols = list(dict.fromkeys(cols + ["_meta_target", "_meta_sw", "FL_DATE"]))
    va_cols = list(dict.fromkeys(cols + ["_meta_target", "FL_DATE"]))
    return (
        pd.read_parquet(f"data/cache_folds/fold_{idx}_tr.parquet", columns=tr_cols),
        pd.read_parquet(f"data/cache_folds/fold_{idx}_va.parquet", columns=va_cols),
    )

def logit(p):
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))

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

print(f"\nTraining PyTorch PeriodicEntityResNet on {DEVICE}...", flush=True)
class PeriodicEmbeddings(nn.Module):
    def __init__(self, n_num, n_bins=8, sigma=0.15):
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(n_num, n_bins) * sigma)
    def forward(self, x):
        v = 2 * np.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
        return torch.cat([torch.sin(v), torch.cos(v)], dim=-1).flatten(1)

class PeriodicEntityResNet(nn.Module):
    def __init__(self, card_sizes, emb_dims, n_num, hidden=384):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c + 1, d) for c, d in zip(card_sizes, emb_dims)])
        self.periodic = PeriodicEmbeddings(n_num, n_bins=8, sigma=0.15)
        in_dim = sum(emb_dims) + n_num * 16 + n_num
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Dropout(0.20),
                nn.Linear(hidden, hidden),
                nn.Dropout(0.10),
            ) for _ in range(3)
        ])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))

    def forward(self, x_cat, x_num):
        es = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        xp = self.periodic(x_num)
        h = self.in_proj(torch.cat(es + [x_num, xp], dim=1))
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).squeeze(1)

t0 = time.time()
nn_cats = ["AIRLINE_CODE", "ORIGIN", "DEST"]
fm_nn, oof_nn_list = [], []
for idx, (_, _, tr_e, _, _) in enumerate(FOLDS):
    torch.manual_seed(42 + idx)
    tr, va = load_fold(idx, list(dict.fromkeys(nn_cats + NUM_COLS)))
    med = tr[NUM_COLS].median()
    scaler = StandardScaler()
    X_num_tr = np.clip(scaler.fit_transform(tr[NUM_COLS].fillna(med).values).astype(np.float32), -10.0, 10.0)
    X_num_va = np.clip(scaler.transform(va[NUM_COLS].fillna(med).values).astype(np.float32), -10.0, 10.0)

    X_cat_tr = np.zeros((len(tr), len(nn_cats)), dtype=np.int64)
    X_cat_va = np.zeros((len(va), len(nn_cats)), dtype=np.int64)
    card_sizes, emb_dims = [], []
    for j, c in enumerate(nn_cats):
        uniq = sorted(tr[c].astype(str).unique())
        mp = {k: i + 1 for i, k in enumerate(uniq)}
        X_cat_tr[:, j] = tr[c].astype(str).map(mp).fillna(0).astype(np.int64).values
        X_cat_va[:, j] = va[c].astype(str).map(mp).fillna(0).astype(np.int64).values
        card_sizes.append(len(uniq))
        emb_dims.append(min(24, max(6, len(uniq) // 10)))

    y_tr = tr["_meta_target"].values.astype(np.float32)
    sw_tr = tr["_meta_sw"].values.astype(np.float32)
    y_va = va["_meta_target"].values.astype(np.float32)

    es_cut = pd.Timestamp(tr_e - timedelta(days=21))
    gap_cut = pd.Timestamp(tr_e - timedelta(days=28))
    fl_tr = pd.to_datetime(tr["FL_DATE"])
    m_itr = (fl_tr <= gap_cut).values
    m_ies = (fl_tr >= es_cut).values
    del tr, va
    gc.collect()

    ds_itr = TensorDataset(torch.from_numpy(X_cat_tr[m_itr]), torch.from_numpy(X_num_tr[m_itr]), torch.from_numpy(y_tr[m_itr]), torch.from_numpy(sw_tr[m_itr]))
    dl_itr = DataLoader(ds_itr, batch_size=16384, shuffle=True)

    net = PeriodicEntityResNet(card_sizes, emb_dims, len(NUM_COLS), hidden=384).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 8
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.5e-3, epochs=epochs, steps_per_epoch=len(dl_itr))
    crit = nn.BCEWithLogitsLoss(reduction="none")
    scaler_amp = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    best_ap, best_state = -1.0, None
    xc_es = torch.from_numpy(X_cat_tr[m_ies]).to(DEVICE)
    xn_es = torch.from_numpy(X_num_tr[m_ies]).to(DEVICE)
    y_es_np = y_tr[m_ies]

    for ep in range(epochs):
        net.train()
        for bc, bn, by, bsw in dl_itr:
            bc, bn, by, bsw = bc.to(DEVICE), bn.to(DEVICE), by.to(DEVICE), bsw.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                loss = (crit(net(bc, bn), by) * bsw).mean()
            scaler_amp.scale(loss).backward()
            scaler_amp.step(opt)
            scaler_amp.update()
            sched.step()
        net.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                p_es = torch.sigmoid(net(xc_es, xn_es)).float().cpu().numpy()
        ap = average_precision_score(y_es_np, p_es)
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    net.eval()

    def predict_nn(xc_np, xn_np):
        out = []
        with torch.no_grad():
            for s in range(0, len(xc_np), 65536):
                bc = torch.from_numpy(xc_np[s : s + 65536]).to(DEVICE)
                bn = torch.from_numpy(xn_np[s : s + 65536]).to(DEVICE)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    out.append(torch.sigmoid(net(bc, bn)).float().cpu().numpy())
        return np.concatenate(out)

    p_tr_tail = predict_nn(X_cat_tr[-200000:], X_num_tr[-200000:])
    p_va = predict_nn(X_cat_va, X_num_va)
    fm_nn.append(eval_fold(y_va, p_va, best_thresh(y_tr[-200000:], p_tr_tail)))
    oof_nn_list.append(p_va)
    del X_num_tr, X_num_va, X_cat_tr, X_cat_va, net, ds_itr, dl_itr
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

res_nn = summarize("PyTorch_PeriodicEntityResNet", fm_nn, time.time() - t0)

print("\n=== ENSEMBLING & PROBABILITY CALIBRATION ===", flush=True)
with open("artifacts/res_04a.json") as f:
    res_04a = json.load(f)
with open("artifacts/res_04b.json") as f:
    res_04b = json.load(f)
with open("artifacts/optuna_lgb.json") as f:
    opt_lgb = json.load(f)
with open("artifacts/optuna_cb_xgb.json") as f:
    opt_cb_xgb = json.load(f)

oof_04a = pd.read_parquet("data/oof_04a.parquet")
oof_04b = pd.read_parquet("data/oof_04b.parquet")
oof_tfm3 = pd.read_parquet("data/oof_tfm3_v3.parquet")

meta_rows = []
for idx, (fname, _, _, _, _) in enumerate(FOLDS):
    va = pd.read_parquet(f"data/cache_folds/fold_{idx}_va.parquet", columns=["FL_DATE", "dep_hour", "AIRLINE_CODE", "ORIGIN", "_meta_target"])
    meta_rows.append(pd.DataFrame({
        "fold_idx": idx,
        "fold_name": fname,
        "FL_DATE": va["FL_DATE"].values,
        "dep_hour": va["dep_hour"].values,
        "AIRLINE_CODE": va["AIRLINE_CODE"].astype(str).values,
        "ORIGIN": va["ORIGIN"].astype(str).values,
        "y_true": va["_meta_target"].values,
    }))
oof_df = pd.concat(meta_rows, ignore_index=True)
for c in oof_04a.columns:
    oof_df[f"p_{c}"] = oof_04a[c].values
for c in oof_04b.columns:
    oof_df[f"p_{c}"] = oof_04b[c].values
oof_df["p_pytorch_resnet"] = np.concatenate(oof_nn_list)
assert np.array_equal(oof_df["y_true"].values, oof_tfm3["y_true"].values), "oof_tfm3 row alignment mismatch!"
oof_df["p_tfm3_v3"] = oof_tfm3["p_tfm3_v3"].values

model_results = res_04a + res_04b + [res_nn]

def eval_oof_by_fold(name, prob_arr, extra=None):
    fm = []
    for f_i in range(len(FOLDS)):
        m_other = oof_df["fold_idx"].values != f_i
        m_this = oof_df["fold_idx"].values == f_i
        th = best_thresh(oof_df.loc[m_other, "y_true"].values, prob_arr[m_other])
        fm.append(eval_fold(oof_df.loc[m_this, "y_true"].values, prob_arr[m_this], th))
    return summarize(name, fm, 0.0, extra)

r_map_04 = {r["model"]: r["pr_auc_mean"] for r in model_results}
best_lgb_col = "p_lgbm_default" if r_map_04["LightGBM_Default_Selected"] >= r_map_04["LightGBM_Optuna_Tuned"] else "p_lgbm_tuned"
best_cb_col = "p_catboost_default" if r_map_04["CatBoost_GPU_Default"] >= r_map_04["CatBoost_GPU_Optuna_Tuned"] else "p_catboost_tuned"
best_xgb_col = "p_xgboost_default" if r_map_04["XGBoost_CUDA_Default"] >= r_map_04["XGBoost_CUDA_Optuna_Tuned"] else "p_xgboost_tuned"

p_gbdt_eq = (oof_df[best_lgb_col].values + oof_df[best_cb_col].values + oof_df[best_xgb_col].values) / 3.0
oof_df["p_ensemble_gbdt_eq"] = p_gbdt_eq
model_results.append(eval_oof_by_fold("Ensemble_GBDT_EqualMean", p_gbdt_eq))

p_rank = np.zeros(len(oof_df), dtype=np.float64)
for col, w in [(best_lgb_col, 0.30), (best_cb_col, 0.30), (best_xgb_col, 0.25), ("p_pytorch_resnet", 0.10), ("p_tfm3_v3", 0.05)]:
    p_rank += w * (rankdata(oof_df[col].values) / len(oof_df))
model_results.append(eval_oof_by_fold("Ensemble_5Class_RankAvg", p_rank))

blend_cols = ["p_lgbm_default", "p_lgbm_tuned", "p_catboost_tuned", "p_xgboost_tuned", "p_pytorch_resnet", "p_tfm3_v3", "p_logreg_selected"]
Z_all = np.column_stack([logit(oof_df[c].values) for c in blend_cols])
y_all = oof_df["y_true"].values

p_lofo_blend = np.zeros(len(oof_df), dtype=np.float64)
blend_weights_folds = []
for f_i in range(len(FOLDS)):
    m_other = oof_df["fold_idx"].values != f_i
    m_this = oof_df["fold_idx"].values == f_i
    lr_meta = LogisticRegression(C=1.0, max_iter=300)
    lr_meta.fit(Z_all[m_other], y_all[m_other])
    p_lofo_blend[m_this] = lr_meta.predict_proba(Z_all[m_this])[:, 1]
    blend_weights_folds.append(lr_meta.coef_[0].tolist())

mean_w = np.mean(blend_weights_folds, axis=0)
print(f"LOFO Log-Odds Blend Mean Coefs {blend_cols}: {[round(x, 4) for x in mean_w]}", flush=True)
oof_df["p_ensemble_lofo"] = p_lofo_blend
res_lofo = eval_oof_by_fold("Ensemble_Diverse_LogOdds_LOFO", p_lofo_blend, {"mean_coefs": dict(zip(blend_cols, mean_w.tolist()))})
model_results.append(res_lofo)

p_constr_blend = np.zeros(len(oof_df), dtype=np.float64)
constr_weights_folds = []
for f_i in range(len(FOLDS)):
    m_other = oof_df["fold_idx"].values != f_i
    m_this = oof_df["fold_idx"].values == f_i
    Z_o, y_o = Z_all[m_other], y_all[m_other]
    n_models = Z_o.shape[1]

    def _obj(wb):
        w = wb[:n_models]
        b = wb[n_models]
        p = np.clip(expit(Z_o @ w + b), 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_o, p) - 0.5 * average_precision_score(y_o, p))

    w0 = np.full(n_models + 1, 1.0 / n_models)
    w0[-1] = 0.0
    bounds = [(0.0, 1.0)] * n_models + [(-3.0, 3.0)]
    cons = {"type": "eq", "fun": lambda wb: np.sum(wb[:n_models]) - 1.0}
    opt_res = minimize(_obj, w0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 60, "ftol": 1e-5})
    w_opt = opt_res.x[:n_models]
    b_opt = opt_res.x[n_models]
    p_constr_blend[m_this] = expit(Z_all[m_this] @ w_opt + b_opt)
    constr_weights_folds.append(w_opt.tolist())

mean_cw = np.mean(constr_weights_folds, axis=0)
print(f"Constrained NonNeg LOFO Weights {blend_cols}: {[round(x, 4) for x in mean_cw]}", flush=True)
oof_df["p_ensemble_constrained"] = p_constr_blend
res_constr = eval_oof_by_fold("Ensemble_Constrained_Diverse_Blend", p_constr_blend, {"mean_weights": dict(zip(blend_cols, mean_cw.tolist()))})
model_results.append(res_constr)

best_blend_name = "Ensemble_Constrained_Diverse_Blend" if res_constr["pr_auc_mean"] >= res_lofo["pr_auc_mean"] else "Ensemble_Diverse_LogOdds_LOFO"
p_win_blend = p_constr_blend if best_blend_name == "Ensemble_Constrained_Diverse_Blend" else p_lofo_blend
print(f"Calibrating winning blend: {best_blend_name} (PR-AUC={max(res_constr['pr_auc_mean'], res_lofo['pr_auc_mean']):.4f})", flush=True)

p_iso = np.zeros(len(oof_df), dtype=np.float64)
p_platt = np.zeros(len(oof_df), dtype=np.float64)
for f_i in range(len(FOLDS)):
    m_other = oof_df["fold_idx"].values != f_i
    m_this = oof_df["fold_idx"].values == f_i
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_win_blend[m_other], y_all[m_other])
    p_iso[m_this] = iso.transform(p_win_blend[m_this])

    platt = LogisticRegression(C=10.0)
    platt.fit(logit(p_win_blend[m_other]).reshape(-1, 1), y_all[m_other])
    p_platt[m_this] = platt.predict_proba(logit(p_win_blend[m_this]).reshape(-1, 1))[:, 1]

oof_df["p_ensemble_isotonic"] = p_iso
oof_df["p_ensemble_platt"] = p_platt
model_results.append(eval_oof_by_fold("Ensemble_LOFO_IsotonicCalib", p_iso))
model_results.append(eval_oof_by_fold("Ensemble_LOFO_PlattCalib", p_platt))

optuna_hist = {"lgbm": opt_lgb, "catboost": opt_cb_xgb["catboost"], "xgboost": opt_cb_xgb["xgboost"]}
with open("artifacts/optuna_histories.json", "w") as f:
    json.dump(optuna_hist, f, indent=2)
with open("artifacts/exp04_models_results.json", "w") as f:
    json.dump(model_results, f, indent=2)
oof_df.to_parquet("data/oof_all_models.parquet", index=False)
_stop_hb.set()
print(f"ALL EXP04 COMPLETE in {time.time()-T0:.1f}s!", flush=True)
