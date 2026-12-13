"""
Stage 4: Model Interpretation (SHAP & LIME), Cross-Model Comparison (XGBoost vs LogReg),
Error Analysis, Subgroup/Temporal Slicing, and Data Drift Diagnostics (PSI / KS).

Reads pre-trained Stage 3/4 handoff artifacts from models/ and artifacts/, computes
all explainability, error, slice, and drift analyses on the isolated Holdout Test set
(2023-06-15 .. 2023-08-31, 150,369 flights), and outputs:
  - artifacts/stage4_interpretation_results.json
  - figures/stage4/01_shap_global_and_dependence.png
  - figures/stage4/02_shap_vs_logreg_comparison.png
  - figures/stage4/03_local_explanations_shap_lime.png
  - figures/stage4/04_error_analysis_and_calibration.png
  - figures/stage4/05_slices_airlines_airports_hours.png
  - figures/stage4/06_temporal_stability_and_drift.png
"""

import json
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

os.environ.setdefault("MPLBACKEND", "Agg")
import joblib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import xgboost as xgb
from lime.lime_tabular import LimeTabularExplainer
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ---------------------------------------------------------------------------
# Paths & global style (matches Stages 1-3 visual conventions)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
ART_DIR = ROOT / "artifacts"
FIG_DIR = ROOT / "figures" / "stage4"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["font.size"] = 9.5
sns.set_theme(style="whitegrid", palette="muted")

PALETTE = {
    "blue": "#4C72B0",
    "red": "#C44E52",
    "green": "#55A868",
    "orange": "#DD8452",
    "purple": "#8172B3",
    "gray": "#666666",
    "dark": "#222222",
    "teal": "#4C9A9A",
}

RANDOM_STATE = 42
SHAP_SAMPLE_N = 20_000
LOCAL_AGREEMENT_N = 2_000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def feature_family(name: str) -> str:
    if name.startswith("aux_delay_"):
        return "Aux-регрессоры (Huber/q82)"
    if name.startswith("tfm3_"):
        return "Google TimesFM 3.0"
    if name.startswith("te_"):
        return "OOF Target Encoding"
    if name in ("AIRLINE_CODE", "ORIGIN", "DEST"):
        return "Категории (а/к, аэропорты)"
    if any(k in name for k in ("fracdiff", "haar", "egarch", "spec_entropy")):
        return "Продвинутые TS (FracDiff/Haar/EGARCH)"
    if any(
        k in name
        for k in ("_lag", "_roll", "_mom_", "_same_dow", "ao_roll", "route_roll")
    ):
        return "Каузальные D-1 лаги и отмены"
    if any(
        k in name
        for k in (
            "sched_",
            "cum_day",
            "load_ratio",
            "DISTANCE",
            "tz_diff",
            "DEST_TZ",
            "arr_min_of_day",
            "dep_hour",
        )
    ):
        return "Физика расписания и загрузка"
    return "Календарь и сезонность"


FAMILY_COLORS = {
    "Aux-регрессоры (Huber/q82)": "#C44E52",
    "Google TimesFM 3.0": "#8172B3",
    "Каузальные D-1 лаги и отмены": "#4C72B0",
    "OOF Target Encoding": "#DD8452",
    "Физика расписания и загрузка": "#55A868",
    "Продвинутые TS (FracDiff/Haar/EGARCH)": "#4C9A9A",
    "Календарь и сезонность": "#CCB974",
    "Категории (а/к, аэропорты)": "#64B5CD",
}


def eval_slice(y: np.ndarray, p: np.ndarray, th: float) -> dict:
    n = int(len(y))
    pos = int(y.sum())
    pos_rate = float(pos / n) if n > 0 else np.nan
    out = {
        "n": n,
        "pos_rate": round(pos_rate, 5),
        "mean_pred": round(float(np.mean(p)), 5),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "logloss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 5),
    }
    if 0 < pos < n:
        out["pr_auc"] = round(float(average_precision_score(y, p)), 5)
        out["roc_auc"] = round(float(roc_auc_score(y, p)), 5)
        pred_bin = (p >= th).astype(int)
        out["f1"] = round(float(f1_score(y, pred_bin, zero_division=0)), 5)
        out["precision"] = round(float(precision_score(y, pred_bin, zero_division=0)), 5)
        out["recall"] = round(float(recall_score(y, pred_bin, zero_division=0)), 5)
    else:
        out["pr_auc"] = None
        out["roc_auc"] = None
        out["f1"] = None
        out["precision"] = None
        out["recall"] = None
    return out


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info = []
    n_total = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float(y[mask].mean())
        conf = float(p[mask].mean())
        ece += (cnt / n_total) * abs(acc - conf)
        bins_info.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}]",
                "n": cnt,
                "mean_pred": round(conf, 5),
                "frac_pos": round(acc, 5),
                "gap": round(acc - conf, 5),
            }
        )
    return float(ece), bins_info


def psi_numeric(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    qs = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    if len(qs) < 3:
        vals = np.union1d(np.unique(ref), np.unique(cur))
        pa = np.array([(ref == v).mean() for v in vals])
        pb = np.array([(cur == v).mean() for v in vals])
    else:
        qs[0], qs[-1] = -np.inf, np.inf
        pa = np.histogram(ref, bins=qs)[0] / len(ref)
        pb = np.histogram(cur, bins=qs)[0] / len(cur)
    pa = np.clip(pa, 1e-6, None)
    pb = np.clip(pb, 1e-6, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    va = ref.astype(str).value_counts(normalize=True)
    vb = cur.astype(str).value_counts(normalize=True)
    idx = va.index.union(vb.index)
    pa = np.clip(va.reindex(idx, fill_value=0.0).values, 1e-6, None)
    pb = np.clip(vb.reindex(idx, fill_value=0.0).values, 1e-6, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def prepare_xgb_df(df: pd.DataFrame, win_feats: list[str], cat_cols: list[str], cat_levels: dict) -> pd.DataFrame:
    X = df[win_feats].copy()
    for c in cat_cols:
        X[c] = pd.Categorical(X[c].astype(str), categories=cat_levels[c])
    return X


def prepare_lr_df(df: pd.DataFrame, lr_pack: dict) -> pd.DataFrame:
    X = df[lr_pack["cat_cols"] + lr_pack["num_cols"]].copy()
    for c in lr_pack["cat_cols"]:
        X[c] = X[c].astype(str)
    for c, med in lr_pack["num_medians"].items():
        X[c] = X[c].fillna(med)
    return X


def aggregate_logreg_shap(
    sv_ohe: np.ndarray,
    ohe_feature_names: np.ndarray,
    win_feats: list[str],
    cat_cols: list[str],
) -> np.ndarray:
    """Aggregate OneHot+Scaled LinearExplainer SHAP values back to the exact 75 win_features."""
    n = sv_ohe.shape[0]
    out = np.zeros((n, len(win_feats)), dtype=np.float64)
    feat_to_idx = {f: i for i, f in enumerate(win_feats)}

    for j, raw_name in enumerate(ohe_feature_names):
        if raw_name.startswith("num__"):
            base = raw_name[len("num__") :]
            if base in feat_to_idx:
                out[:, feat_to_idx[base]] += sv_ohe[:, j]
        elif raw_name.startswith("cat__"):
            rest = raw_name[len("cat__") :]
            matched = None
            for c in cat_cols:
                if rest.startswith(c + "_"):
                    matched = c
                    break
            if matched is not None and matched in feat_to_idx:
                out[:, feat_to_idx[matched]] += sv_ohe[:, j]
    return out


def main() -> None:
    t_start = time.time()
    log("=== Stage 4: Model Interpretation, Error Analysis, Slicing & Drift ===")

    # -----------------------------------------------------------------------
    # 1. Load data, metadata, and trained models
    # -----------------------------------------------------------------------
    with open(MODEL_DIR / "feature_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    with open(ART_DIR / "stage4_holdout_metrics.json", encoding="utf-8") as f:
        ho_metrics = json.load(f)
    with open(ART_DIR / "exp04_models_results.json", encoding="utf-8") as f:
        exp04 = json.load(f)

    win_feats = meta["win_features"]
    cat_cols = meta["cat_cols"]
    num_cols = meta["num_cols"]
    cat_levels = meta["cat_levels"]
    th_platt = float(meta["th_platt"])
    th_xgb = float(meta["th_xgb"])
    th_lr = float(ho_metrics["metrics"]["LogReg_L2_Selected"]["threshold"])
    th_b0 = float(ho_metrics["metrics"]["B0_LogReg_Raw"]["threshold"])

    ho = pd.read_parquet(MODEL_DIR / "holdout_eval_bundle.parquet")
    bg = pd.read_parquet(MODEL_DIR / "train_background_sample.parquet")
    ho["FL_DATE"] = pd.to_datetime(ho["FL_DATE"])
    bg["FL_DATE"] = pd.to_datetime(bg["FL_DATE"])

    log(f"Loaded Holdout: {len(ho):,} flights | Train background: {len(bg):,} flights")

    booster = xgb.Booster()
    booster.load_model(str(MODEL_DIR / "xgb_final.ubj"))
    lr_pack = joblib.load(MODEL_DIR / "logreg_final.joblib")
    ens_pack = joblib.load(MODEL_DIR / "ensemble_meta.joblib")
    pipe_lr = lr_pack["pipeline"]
    pre_lr = pipe_lr.named_steps["pre"]
    clf_lr = pipe_lr.named_steps["clf"]

    # -----------------------------------------------------------------------
    # 2. Global SHAP (XGBoost TreeSHAP + LogReg LinearExplainer on 20k sample)
    # -----------------------------------------------------------------------
    log(f"Computing exact TreeSHAP (XGBoost) & LinearSHAP (LogReg) on {SHAP_SAMPLE_N:,} Holdout flights...")
    rng = np.random.default_rng(RANDOM_STATE)
    samp_idx = np.sort(rng.choice(len(ho), size=SHAP_SAMPLE_N, replace=False))
    ho_samp = ho.iloc[samp_idx].reset_index(drop=True)

    X_xgb_samp = prepare_xgb_df(ho_samp, win_feats, cat_cols, cat_levels)
    dmat_samp = xgb.DMatrix(X_xgb_samp, enable_categorical=True)
    contribs_xgb = booster.predict(dmat_samp, pred_contribs=True)
    shap_xgb = contribs_xgb[:, :-1]
    base_xgb = float(contribs_xgb[0, -1])

    # Sanity check exact reproduction
    margin_xgb = booster.predict(dmat_samp, output_margin=True)
    additivity_err = float(np.max(np.abs(contribs_xgb.sum(axis=1) - margin_xgb)))
    pred_diff_xgb = float(np.max(np.abs(booster.predict(dmat_samp) - ho_samp["p_xgboost_tuned"].values)))
    log(f"  XGBoost TreeSHAP verified: additivity_err={additivity_err:.2e}, pred_diff={pred_diff_xgb:.2e}")

    # LinearExplainer for LogReg on full 5,000-row background
    X_bg_lr = prepare_lr_df(bg, lr_pack)
    Xt_bg_lr = pre_lr.transform(X_bg_lr)
    lin_expl = shap.LinearExplainer(clf_lr, shap.maskers.Independent(Xt_bg_lr, max_samples=len(bg)))
    ohe_names = pre_lr.get_feature_names_out()

    X_samp_lr = prepare_lr_df(ho_samp, lr_pack)
    Xt_samp_lr = pre_lr.transform(X_samp_lr)
    sv_lr_ohe = lin_expl.shap_values(Xt_samp_lr)
    shap_lr = aggregate_logreg_shap(sv_lr_ohe, ohe_names, win_feats, cat_cols)
    base_lr = float(lin_expl.expected_value)
    log(f"  LogReg LinearSHAP aggregated to 75 features OK (base={base_lr:.4f})")

    # Global importance tables
    imp_rows = []
    for j, feat in enumerate(win_feats):
        s_x = shap_xgb[:, j]
        s_l = shap_lr[:, j]
        if feat in num_cols:
            vals = ho_samp[feat].to_numpy(dtype=float)
            valid_m = np.isfinite(vals)
            corr_v = float(np.corrcoef(vals[valid_m], s_x[valid_m])[0, 1]) if valid_m.sum() > 10 and np.std(vals[valid_m]) > 0 else 0.0
        else:
            corr_v = None
        imp_rows.append(
            {
                "feature": feat,
                "family": feature_family(feat),
                "xgb_mean_abs_shap": float(np.mean(np.abs(s_x))),
                "xgb_mean_shap": float(np.mean(s_x)),
                "xgb_std_shap": float(np.std(s_x)),
                "lr_mean_abs_shap": float(np.mean(np.abs(s_l))),
                "lr_mean_shap": float(np.mean(s_l)),
                "corr_val_shap": None if corr_v is None else round(corr_v, 4),
            }
        )
    imp_df = pd.DataFrame(imp_rows).sort_values("xgb_mean_abs_shap", ascending=False).reset_index(drop=True)
    imp_df["xgb_rank"] = np.arange(1, len(imp_df) + 1)
    imp_df["lr_rank"] = imp_df["lr_mean_abs_shap"].rank(ascending=False, method="min").astype(int)
    imp_df["rank_diff"] = imp_df["lr_rank"] - imp_df["xgb_rank"]  # >0 means XGB ranks higher than LogReg

    spearman_global = stats.spearmanr(imp_df["xgb_mean_abs_shap"], imp_df["lr_mean_abs_shap"])
    pearson_global = stats.pearsonr(imp_df["xgb_mean_abs_shap"], imp_df["lr_mean_abs_shap"])
    top15_xgb = set(imp_df.head(15)["feature"])
    top15_lr = set(imp_df.sort_values("lr_mean_abs_shap", ascending=False).head(15)["feature"])
    top10_xgb = set(imp_df.head(10)["feature"])
    top10_lr = set(imp_df.sort_values("lr_mean_abs_shap", ascending=False).head(10)["feature"])

    # Family-level aggregated SHAP share
    fam_df = (
        imp_df.groupby("family", as_index=False)[["xgb_mean_abs_shap", "lr_mean_abs_shap"]]
        .sum()
        .assign(
            xgb_share_pct=lambda d: d["xgb_mean_abs_shap"] / d["xgb_mean_abs_shap"].sum() * 100.0,
            lr_share_pct=lambda d: d["lr_mean_abs_shap"] / d["lr_mean_abs_shap"].sum() * 100.0,
        )
        .sort_values("xgb_share_pct", ascending=False)
    )

    # Local SHAP cosine similarity & Spearman between XGBoost and LogReg across 2,000 flights
    cos_sims = []
    sp_locals = []
    for i in range(LOCAL_AGREEMENT_N):
        vx, vl = shap_xgb[i], shap_lr[i]
        denom = np.linalg.norm(vx) * np.linalg.norm(vl)
        if denom > 1e-12:
            cos_sims.append(float(np.dot(vx, vl) / denom))
            sp_locals.append(float(stats.spearmanr(vx, vl).statistic))

    # Disagreement zone analysis on ALL 150,369 Holdout flights
    diff_p = ho["p_xgboost_tuned"].values - ho["p_logreg_selected"].values
    abs_diff = np.abs(diff_p)
    dis_mask = abs_diff >= 0.10
    strong_dis_mask = abs_diff >= 0.15
    y_ho = ho["_meta_target"].values
    dis_stats = {
        "n_diff_ge_010": int(dis_mask.sum()),
        "pct_diff_ge_010": round(float(dis_mask.mean() * 100), 2),
        "n_diff_ge_015": int(strong_dis_mask.sum()),
        "pct_diff_ge_015": round(float(strong_dis_mask.mean() * 100), 2),
        "on_ge_010_xgb": eval_slice(y_ho[dis_mask], ho["p_xgboost_tuned"].values[dis_mask], th_xgb),
        "on_ge_010_lr": eval_slice(y_ho[dis_mask], ho["p_logreg_selected"].values[dis_mask], th_lr),
        "on_ge_010_ens": eval_slice(y_ho[dis_mask], ho["p_ensemble_platt"].values[dis_mask], th_platt),
        "xgb_higher_pos_rate": round(float(y_ho[diff_p >= 0.10].mean()), 4),
        "lr_higher_pos_rate": round(float(y_ho[diff_p <= -0.10].mean()), 4),
    }
    log(
        f"  XGB vs LogReg global Spearman={spearman_global.statistic:.3f}, "
        f"Top-15 overlap={len(top15_xgb & top15_lr)}/15, "
        f"Local cosine={np.mean(cos_sims):.3f}"
    )

    # -----------------------------------------------------------------------
    # 3. Local Case Studies: 4 Diagnostic Flights (TP, TN, FP, FN) — SHAP + LIME
    # -----------------------------------------------------------------------
    log("Selecting 4 diagnostic Holdout flights (TP, TN, FP, FN) and running SHAP + LIME...")

    # Pick interpretable, non-extreme-missing flights from busy hubs
    major_hubs = {"ATL", "DFW", "DEN", "ORD", "EWR", "JFK", "LGA", "LAX", "CLT", "LAS", "MCO", "SFO", "BOS"}
    in_hub = ho["ORIGIN"].isin(major_hubs) & ho["DEST"].isin(major_hubs)

    tp_cand = ho[in_hub & (ho["_meta_target"] == 1) & (ho["_meta_arr_delay"].between(45, 180)) & (ho["p_ensemble_platt"] >= 0.55) & (ho["p_xgboost_tuned"] >= 0.55)]
    tn_cand = ho[in_hub & (ho["_meta_target"] == 0) & (ho["_meta_arr_delay"].between(-25, -5)) & (ho["p_ensemble_platt"] <= 0.10) & (ho["p_xgboost_tuned"] <= 0.10)]
    fp_cand = ho[in_hub & (ho["_meta_target"] == 0) & (ho["_meta_arr_delay"] <= 0) & (ho["p_ensemble_platt"] >= 0.55) & (ho["p_xgboost_tuned"] >= 0.55)]
    fn_cand = ho[in_hub & (ho["_meta_target"] == 1) & (ho["_meta_arr_delay"].between(60, 200)) & (ho["p_ensemble_platt"] <= 0.12) & (ho["p_xgboost_tuned"] <= 0.12)]

    case_rows = {
        "TP": tp_cand.sort_values("p_ensemble_platt", ascending=False).iloc[5],
        "TN": tn_cand.sort_values("p_ensemble_platt", ascending=True).iloc[5],
        "FP": fp_cand.sort_values("p_ensemble_platt", ascending=False).iloc[3],
        "FN": fn_cand.sort_values("_meta_arr_delay", ascending=False).iloc[5],
    }

    # Prepare LIME Tabular Explainer on train_background_sample (5,000 rows)
    cat_indices = [win_feats.index(c) for c in cat_cols]
    cat_names_map = {win_feats.index(c): cat_levels[c] for c in cat_cols}
    cat_val_to_code = {c: {v: idx for idx, v in enumerate(cat_levels[c])} for c in cat_cols}

    def df_to_lime_matrix(df_in: pd.DataFrame) -> np.ndarray:
        mat = np.zeros((len(df_in), len(win_feats)), dtype=np.float64)
        for j, feat in enumerate(win_feats):
            if feat in cat_cols:
                mapping = cat_val_to_code[feat]
                mat[:, j] = [mapping.get(str(v), 0) for v in df_in[feat].values]
            else:
                med = meta["num_medians"][feat]
                vals = df_in[feat].to_numpy(dtype=np.float64)
                vals = np.where(np.isfinite(vals), vals, med)
                mat[:, j] = vals
        return mat

    X_lime_bg = df_to_lime_matrix(bg)

    def lime_matrix_to_df(arr: np.ndarray) -> pd.DataFrame:
        data = {}
        for j, feat in enumerate(win_feats):
            if feat in cat_cols:
                levels = cat_levels[feat]
                codes = np.clip(np.round(arr[:, j]).astype(int), 0, len(levels) - 1)
                data[feat] = pd.Categorical.from_codes(codes, categories=levels)
            else:
                data[feat] = arr[:, j].astype(np.float32)
        return pd.DataFrame(data)

    def xgb_predict_proba_lime(arr: np.ndarray) -> np.ndarray:
        df_tmp = lime_matrix_to_df(arr)
        p = booster.predict(xgb.DMatrix(df_tmp, enable_categorical=True))
        return np.column_stack([1.0 - p, p])

    def lr_predict_proba_lime(arr: np.ndarray) -> np.ndarray:
        df_tmp = lime_matrix_to_df(arr)
        X_lr_tmp = prepare_lr_df(df_tmp, lr_pack)
        return pipe_lr.predict_proba(X_lr_tmp)

    lime_explainer = LimeTabularExplainer(
        training_data=X_lime_bg,
        feature_names=win_feats,
        class_names=["On-Time (<15m)", "Delayed (>=15m)"],
        categorical_features=cat_indices,
        categorical_names=cat_names_map,
        discretize_continuous=True,
        random_state=RANDOM_STATE,
    )

    local_cases_out = {}
    for label, row in case_rows.items():
        row_df = pd.DataFrame([row])
        # Exact XGB SHAP
        X_x1 = prepare_xgb_df(row_df, win_feats, cat_cols, cat_levels)
        c_x1 = booster.predict(xgb.DMatrix(X_x1, enable_categorical=True), pred_contribs=True)[0]
        sv_x1 = c_x1[:-1]
        # Exact LogReg SHAP
        Xt_l1 = pre_lr.transform(prepare_lr_df(row_df, lr_pack))
        sv_l1 = aggregate_logreg_shap(lin_expl.shap_values(Xt_l1), ohe_names, win_feats, cat_cols)[0]
        # LIME for XGBoost & LogReg
        x_vec = df_to_lime_matrix(row_df)[0]
        exp_lime_xgb = lime_explainer.explain_instance(
            x_vec, xgb_predict_proba_lime, num_features=12, num_samples=2500
        )
        exp_lime_lr = lime_explainer.explain_instance(
            x_vec, lr_predict_proba_lime, num_features=12, num_samples=2500
        )

        # Map LIME feature indices to base feature names & weights
        lime_xgb_map = {win_feats[idx]: float(w) for idx, w in exp_lime_xgb.as_map()[1]}
        lime_lr_map = {win_feats[idx]: float(w) for idx, w in exp_lime_lr.as_map()[1]}
        lime_xgb_list = [
            {"rule": rule, "feature": win_feats[idx], "weight": round(float(w), 5)}
            for (rule, _), (idx, w) in zip(exp_lime_xgb.as_list(label=1), exp_lime_xgb.as_map()[1])
        ]
        lime_lr_list = [
            {"rule": rule, "feature": win_feats[idx], "weight": round(float(w), 5)}
            for (rule, _), (idx, w) in zip(exp_lime_lr.as_list(label=1), exp_lime_lr.as_map()[1])
        ]

        # Top-10 SHAP for XGB and LogReg
        top_x_idx = np.argsort(np.abs(sv_x1))[::-1][:10]
        top_l_idx = np.argsort(np.abs(sv_l1))[::-1][:10]

        def fmt_val(feat: str):
            v = row[feat]
            return str(v) if feat in cat_cols else (None if pd.isna(v) else round(float(v), 4))

        shap_xgb_top = [
            {"feature": win_feats[j], "value": fmt_val(win_feats[j]), "shap": round(float(sv_x1[j]), 5)}
            for j in top_x_idx
        ]
        shap_lr_top = [
            {"feature": win_feats[j], "value": fmt_val(win_feats[j]), "shap": round(float(sv_l1[j]), 5)}
            for j in top_l_idx
        ]

        # Sign agreement between XGB SHAP & XGB LIME on LIME's top features
        sign_matches = sum(
            1 for f, w in lime_xgb_map.items() if np.sign(w) == np.sign(sv_x1[win_feats.index(f)])
        )
        cos_xl = float(np.dot(sv_x1, sv_l1) / (np.linalg.norm(sv_x1) * np.linalg.norm(sv_l1) + 1e-12))

        local_cases_out[label] = {
            "flight_info": {
                "fl_date": str(row["FL_DATE"].date()),
                "airline": str(row["AIRLINE_CODE"]),
                "fl_number": int(row["FL_NUMBER"]),
                "origin": str(row["ORIGIN"]),
                "dest": str(row["DEST"]),
                "dep_hour": int(row["dep_hour"]),
                "distance": float(row["DISTANCE"]),
                "actual_arr_delay": float(row["_meta_arr_delay"]),
                "y_true": int(row["_meta_target"]),
                "p_ensemble_platt": round(float(row["p_ensemble_platt"]), 4),
                "p_xgboost": round(float(row["p_xgboost_tuned"]), 4),
                "p_logreg": round(float(row["p_logreg_selected"]), 4),
            },
            "shap_xgb_top10": shap_xgb_top,
            "shap_lr_top10": shap_lr_top,
            "lime_xgb_top12": lime_xgb_list,
            "lime_lr_top12": lime_lr_list,
            "lime_xgb_r2": round(float(exp_lime_xgb.score), 4),
            "lime_lr_r2": round(float(exp_lime_lr.score), 4),
            "shap_lime_sign_agreement": f"{sign_matches}/{len(lime_xgb_map)}",
            "shap_xgb_vs_lr_cosine": round(cos_xl, 4),
        }
        log(
            f"  Case {label}: {row['AIRLINE_CODE']}{int(row['FL_NUMBER'])} {row['ORIGIN']}->{row['DEST']} "
            f"({row['FL_DATE'].date()}, {int(row['dep_hour']):02d}h) | delay={row['_meta_arr_delay']:+.0f}m | "
            f"P_ens={row['p_ensemble_platt']:.3f}, P_xgb={row['p_xgboost_tuned']:.3f}, P_lr={row['p_logreg_selected']:.3f} | "
            f"LIME R2={exp_lime_xgb.score:.3f}, SHAP-LIME sign={sign_matches}/{len(lime_xgb_map)}"
        )

    # -----------------------------------------------------------------------
    # 4. Systematic Error Analysis & Calibration (all 150,369 Holdout flights)
    # -----------------------------------------------------------------------
    log("Running systematic error analysis & calibration diagnostics...")
    p_ens = ho["p_ensemble_platt"].values
    p_xgb = ho["p_xgboost_tuned"].values
    p_lr = ho["p_logreg_selected"].values
    p_b0 = ho["p_b0_logreg_raw"].values
    p_lofo = ho["p_ensemble_lofo"].values

    pred_ens = (p_ens >= th_platt).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_ho, pred_ens).ravel()

    # Recall by actual delay severity bucket
    arr_d = ho["_meta_arr_delay"].values
    delay_buckets = [
        ("Раньше срока (<0 мин)", arr_d < 0),
        ("В норме (0–14 мин)", (arr_d >= 0) & (arr_d < 15)),
        ("Пограничная (15–29 мин)", (arr_d >= 15) & (arr_d < 30)),
        ("Умеренная (30–59 мин)", (arr_d >= 30) & (arr_d < 60)),
        ("Сильная (60–119 мин)", (arr_d >= 60) & (arr_d < 120)),
        ("Экстремальная (≥120 мин)", arr_d >= 120),
    ]
    severity_rows = []
    for lbl, mask in delay_buckets:
        cnt = int(mask.sum())
        is_pos = bool(y_ho[mask].mean() > 0.5)
        severity_rows.append(
            {
                "bucket": lbl,
                "n": cnt,
                "share_pct": round(cnt / len(ho) * 100, 2),
                "is_delayed_class": is_pos,
                "mean_p_ens": round(float(p_ens[mask].mean()), 4),
                "mean_p_xgb": round(float(p_xgb[mask].mean()), 4),
                "pred_pos_rate_at_th": round(float(pred_ens[mask].mean()), 4),
            }
        )

    # Calibration metrics (ECE & reliability curves)
    calib_summary = {}
    for m_name, p_arr in [
        ("Ensemble_LOFO_PlattCalib", p_ens),
        ("Ensemble_Diverse_LogOdds_LOFO", p_lofo),
        ("XGBoost_Optuna_Tuned", p_xgb),
        ("LogReg_L2_Selected", p_lr),
        ("B0_LogReg_Raw", p_b0),
    ]:
        ece_val, bins_inf = compute_ece(y_ho, p_arr, n_bins=10)
        calib_summary[m_name] = {
            "ece": round(ece_val, 5),
            "brier": round(float(brier_score_loss(y_ho, p_arr)), 5),
            "mean_pred": round(float(p_arr.mean()), 5),
            "actual_rate": round(float(y_ho.mean()), 5),
            "bias_pp": round(float((p_arr.mean() - y_ho.mean()) * 100), 2),
            "bins": bins_inf,
        }

    # Feature profile by error quadrant (TP / FP / FN / TN)
    quad_labels = np.where(
        (y_ho == 1) & (pred_ens == 1),
        "TP",
        np.where((y_ho == 0) & (pred_ens == 1), "FP", np.where((y_ho == 1) & (pred_ens == 0), "FN", "TN")),
    )
    profile_feats = [
        "aux_delay_huber",
        "aux_delay_q82",
        "dep_hour",
        "tfm3_air_vs_roll7",
        "us_roll7_dr",
        "orig_lag1_dr",
        "dest_lag1_dr",
        "air_lag1_cancel",
        "te_DEST_HOUR",
        "DISTANCE",
    ]
    ho_q = ho[profile_feats].copy()
    ho_q["quadrant"] = quad_labels
    quad_profile = ho_q.groupby("quadrant")[profile_feats].mean().loc[["TP", "FP", "FN", "TN"]].round(4)

    # -----------------------------------------------------------------------
    # 5. Subgroup Slicing (Airlines, Airports, Tiers, Hours, DOW, Distance)
    # -----------------------------------------------------------------------
    log("Computing subgroup quality slices across 150,369 Holdout flights...")

    def slice_table(group_series: pd.Series, min_n: int = 100) -> list[dict]:
        rows = []
        for g_val, idx in ho.groupby(group_series, observed=True).groups.items():
            if len(idx) < min_n:
                continue
            y_g = y_ho[idx]
            r = {"group": str(g_val)}
            r["ens"] = eval_slice(y_g, p_ens[idx], th_platt)
            r["xgb"] = eval_slice(y_g, p_xgb[idx], th_xgb)
            r["lr"] = eval_slice(y_g, p_lr[idx], th_lr)
            r["b0"] = eval_slice(y_g, p_b0[idx], th_b0)
            rows.append(r)
        return rows

    slices_airline = sorted(slice_table(ho["AIRLINE_CODE"], min_n=100), key=lambda r: r["ens"]["pr_auc"], reverse=True)

    top15_orig = ho["ORIGIN"].value_counts().head(15).index.tolist()
    slices_orig_top15 = sorted(
        slice_table(ho["ORIGIN"].where(ho["ORIGIN"].isin(top15_orig)), min_n=500),
        key=lambda r: r["ens"]["pr_auc"],
        reverse=True,
    )

    # Airport tiers by Holdout traffic rank
    ap_rank = ho["ORIGIN"].value_counts()
    top10_ap = set(ap_rank.head(10).index)
    top30_ap = set(ap_rank.iloc[10:30].index)
    top75_ap = set(ap_rank.iloc[30:75].index)
    tier_series = ho["ORIGIN"].astype(str).map(
        lambda a: "1. Мега-хабы (Топ-10)"
        if a in top10_ap
        else ("2. Крупные (11–30)" if a in top30_ap else ("3. Средние (31–75)" if a in top75_ap else "4. Региональные (76+)"))
    )
    slices_tier = sorted(slice_table(tier_series, min_n=100), key=lambda r: r["group"])

    # Time of day blocks & hourly
    def tod_block(h: int) -> str:
        if 5 <= h <= 9:
            return "1. Утро (05–09)"
        if 10 <= h <= 14:
            return "2. День (10–14)"
        if 15 <= h <= 19:
            return "3. Вечер (15–19)"
        return "4. Поздний вечер/ночь (20–04)"

    slices_tod = sorted(slice_table(ho["dep_hour"].map(tod_block), min_n=100), key=lambda r: r["group"])
    slices_hour = sorted(
        slice_table(ho["dep_hour"].where(ho["dep_hour"] >= 5), min_n=500),
        key=lambda r: int(float(r["group"])),
    )

    dow_names = {1: "1. Пн", 2: "2. Вт", 3: "3. Ср", 4: "4. Чт", 5: "5. Пт", 6: "6. Сб", 7: "7. Вс"}
    slices_dow = sorted(slice_table(ho["dow"].map(dow_names), min_n=100), key=lambda r: r["group"])

    dist_bins = pd.cut(
        ho["DISTANCE"],
        bins=[0, 500, 1000, 2000, 10000],
        labels=["1. Короткие (<500 миль)", "2. Средние (500–1000)", "3. Дальние (1000–2000)", "4. Сверхдальние (>2000)"],
    )
    slices_dist = sorted(slice_table(dist_bins, min_n=100), key=lambda r: r["group"])

    # -----------------------------------------------------------------------
    # 6. Temporal Slices (Months & Weeks) + CV vs Holdout + PSI/KS Drift
    # -----------------------------------------------------------------------
    log("Computing temporal slices (months, weeks) and PSI/KS data drift across 75 features...")
    ym_series = ho["FL_DATE"].dt.to_period("M").astype(str).map(
        {"2023-06": "2023-06 (15–30 июн)", "2023-07": "2023-07 (июль)", "2023-08": "2023-08 (август)"}
    )
    slices_month = sorted(slice_table(ym_series, min_n=100), key=lambda r: r["group"])

    week_series = (ho["FL_DATE"] - pd.to_timedelta(ho["FL_DATE"].dt.dayofweek, unit="D")).dt.strftime("%Y-%m-%d")
    slices_week = sorted(slice_table(week_series, min_n=500), key=lambda r: r["group"])

    # CV folds (from exp04_models_results.json) vs Holdout
    exp04_map = {item["model"]: item for item in exp04}
    fold_names = ["Fold 1 (Лето 22)", "Fold 2 (Осень 22)", "Fold 3 (Зима 22-23)", "Fold 4 (Весна 23)"]
    cv_ens_folds = exp04_map["Ensemble_LOFO_PlattCalib"]["per_fold"]
    cv_xgb_folds = exp04_map["XGBoost_CUDA_Optuna_Tuned"]["per_fold"]
    cv_lr_folds = exp04_map["LogReg_L2_Selected(C=0.01)"]["per_fold"]
    cv_vs_ho = []
    for f_name, fe, fx, fl in zip(fold_names, cv_ens_folds, cv_xgb_folds, cv_lr_folds):
        cv_vs_ho.append(
            {
                "period": f_name,
                "split": "CV",
                "ens_pr_auc": round(fe["pr_auc"], 4),
                "ens_roc_auc": round(fe["roc_auc"], 4),
                "ens_brier": round(fe["brier"], 4),
                "xgb_pr_auc": round(fx["pr_auc"], 4),
                "lr_pr_auc": round(fl["pr_auc"], 4),
            }
        )
    cv_vs_ho.append(
        {
            "period": "Holdout (Summer 23)",
            "split": "Holdout",
            "ens_pr_auc": round(ho_metrics["metrics"]["Ensemble_LOFO_PlattCalib"]["pr_auc"], 4),
            "ens_roc_auc": round(ho_metrics["metrics"]["Ensemble_LOFO_PlattCalib"]["roc_auc"], 4),
            "ens_brier": round(ho_metrics["metrics"]["Ensemble_LOFO_PlattCalib"]["brier"], 4),
            "xgb_pr_auc": round(ho_metrics["metrics"]["XGBoost_Optuna_Tuned"]["pr_auc"], 4),
            "lr_pr_auc": round(ho_metrics["metrics"]["LogReg_L2_Selected"]["pr_auc"], 4),
        }
    )

    # PSI & KS drift across all 75 features (Train 5k bg vs Holdout 150k)
    drift_rows = []
    shap_map = dict(zip(imp_df["feature"], imp_df["xgb_mean_abs_shap"]))
    for feat in win_feats:
        if feat in cat_cols:
            psi_val = psi_categorical(bg[feat], ho[feat])
            ks_stat, ks_p = None, None
            train_mean, ho_mean = None, None
        else:
            ref_v = bg[feat].to_numpy(dtype=float)
            cur_v = ho[feat].to_numpy(dtype=float)
            psi_val = psi_numeric(ref_v, cur_v, n_bins=10)
            r_fin, c_fin = ref_v[np.isfinite(ref_v)], cur_v[np.isfinite(cur_v)]
            ks_res = stats.ks_2samp(r_fin, c_fin)
            ks_stat, ks_p = float(ks_res.statistic), float(ks_res.pvalue)
            train_mean, ho_mean = float(np.mean(r_fin)), float(np.mean(c_fin))
        sev = "Сильный (>=0.25)" if psi_val >= 0.25 else ("Умеренный (0.10–0.25)" if psi_val >= 0.10 else "Стабильный (<0.10)")
        drift_rows.append(
            {
                "feature": feat,
                "family": feature_family(feat),
                "psi": round(psi_val, 4),
                "ks_stat": None if ks_stat is None else round(ks_stat, 4),
                "ks_pvalue": None if ks_p is None else float(f"{ks_p:.2e}"),
                "severity": sev,
                "xgb_mean_abs_shap": round(float(shap_map[feat]), 5),
                "train_mean": None if train_mean is None else round(train_mean, 4),
                "holdout_mean": None if ho_mean is None else round(ho_mean, 4),
            }
        )
    drift_df = pd.DataFrame(drift_rows).sort_values("psi", ascending=False).reset_index(drop=True)

    # -----------------------------------------------------------------------
    # 7. Save JSON artifact
    # -----------------------------------------------------------------------
    results = {
        "meta": {
            "holdout_period": ho_metrics["holdout_period"],
            "holdout_n_flights": int(len(ho)),
            "holdout_pos_rate": round(float(y_ho.mean()), 5),
            "train_bg_n_flights": int(len(bg)),
            "train_bg_pos_rate": round(float(bg["_meta_target"].mean()), 5),
            "shap_sample_n": SHAP_SAMPLE_N,
            "th_platt": th_platt,
            "th_xgb": th_xgb,
            "th_lr": th_lr,
            "xgb_shap_additivity_err": additivity_err,
            "xgb_pred_repro_diff": pred_diff_xgb,
        },
        "global_shap_all": imp_df.to_dict(orient="records"),
        "family_shap": fam_df.round(4).to_dict(orient="records"),
        "xgb_vs_logreg": {
            "global_spearman_rho": round(float(spearman_global.statistic), 4),
            "global_spearman_p": float(f"{spearman_global.pvalue:.2e}"),
            "global_pearson_r": round(float(pearson_global.statistic), 4),
            "top10_overlap": len(top10_xgb & top10_lr),
            "top15_overlap": len(top15_xgb & top15_lr),
            "local_cosine_mean": round(float(np.mean(cos_sims)), 4),
            "local_cosine_median": round(float(np.median(cos_sims)), 4),
            "local_spearman_mean": round(float(np.mean(sp_locals)), 4),
            "top_xgb_higher_than_lr": imp_df.sort_values("rank_diff", ascending=False).head(8)[
                ["feature", "family", "xgb_rank", "lr_rank", "rank_diff", "xgb_mean_abs_shap", "lr_mean_abs_shap"]
            ].to_dict(orient="records"),
            "top_lr_higher_than_xgb": imp_df.sort_values("rank_diff", ascending=True).head(8)[
                ["feature", "family", "xgb_rank", "lr_rank", "rank_diff", "xgb_mean_abs_shap", "lr_mean_abs_shap"]
            ].to_dict(orient="records"),
            "disagreement_analysis": dis_stats,
        },
        "local_cases": local_cases_out,
        "error_analysis": {
            "ensemble_confusion": {
                "threshold": th_platt,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "precision": round(float(tp / (tp + fp)), 4),
                "recall": round(float(tp / (tp + fn)), 4),
                "specificity": round(float(tn / (tn + fp)), 4),
                "f1": round(float(2 * tp / (2 * tp + fp + fn)), 4),
            },
            "by_delay_severity": severity_rows,
            "calibration": calib_summary,
            "quadrant_feature_profile": quad_profile.to_dict(orient="index"),
        },
        "slices": {
            "by_airline": slices_airline,
            "by_origin_top15": slices_orig_top15,
            "by_airport_tier": slices_tier,
            "by_time_of_day": slices_tod,
            "by_dep_hour": slices_hour,
            "by_dow": slices_dow,
            "by_distance": slices_dist,
        },
        "temporal_and_drift": {
            "by_month": slices_month,
            "by_week": slices_week,
            "cv_vs_holdout": cv_vs_ho,
            "drift_summary": {
                "n_strong_ge_025": int((drift_df["psi"] >= 0.25).sum()),
                "n_moderate_010_025": int(((drift_df["psi"] >= 0.10) & (drift_df["psi"] < 0.25)).sum()),
                "n_stable_lt_010": int((drift_df["psi"] < 0.10).sum()),
                "median_psi": round(float(drift_df["psi"].median()), 4),
                "max_psi": round(float(drift_df["psi"].max()), 4),
                "max_psi_feature": str(drift_df.iloc[0]["feature"]),
                "psi_vs_shap_spearman": round(float(stats.spearmanr(drift_df["psi"], drift_df["xgb_mean_abs_shap"]).statistic), 4),
            },
            "drift_all_features": drift_df.to_dict(orient="records"),
        },
    }

    def _sanitize_json(obj):
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json(v) for v in obj]
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return obj

    out_json = ART_DIR / "stage4_interpretation_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(_sanitize_json(results), f, ensure_ascii=False, indent=2, allow_nan=False)
    log(f"Saved {out_json}")

    # -----------------------------------------------------------------------
    # 8. Generate 6 Publication-Grade Visualizations in figures/stage4/
    # -----------------------------------------------------------------------
    log("Generating 6 visualizations in figures/stage4/...")

    # --- Figure 1: Global SHAP Beeswarm + Family Share + 3 SHAP Dependence Plots ---
    fig = plt.figure(figsize=(16.2, 10.2))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.22, 1.0], hspace=0.36)
    gs_top = gs_outer[0].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.58)
    gs_bot = gs_outer[1].subgridspec(1, 3, wspace=0.38)

    # Panel A: Beeswarm (Top-15 XGBoost features, numeric colored by percentile, cat in teal)
    ax_bee = fig.add_subplot(gs_top[0, 0])
    top15 = imp_df.head(15)["feature"].tolist()[::-1]
    bee_n = 2500
    bee_idx = np.linspace(0, SHAP_SAMPLE_N - 1, bee_n, dtype=int)
    cmap = plt.cm.coolwarm
    for y_i, feat in enumerate(top15):
        j = win_feats.index(feat)
        sv = shap_xgb[bee_idx, j]
        jitter = rng.normal(0, 0.13, size=bee_n)
        if feat in num_cols:
            vals = ho_samp[feat].to_numpy(dtype=float)[bee_idx]
            lo, hi = np.nanpercentile(vals, [2, 98])
            norm_v = np.clip((vals - lo) / (hi - lo + 1e-9), 0, 1)
            norm_v = np.where(np.isfinite(norm_v), norm_v, 0.5)
            colors = cmap(norm_v)
        else:
            colors = PALETTE["teal"]
        ax_bee.scatter(sv, y_i + jitter, c=colors, s=4.5, alpha=0.45, edgecolors="none", rasterized=True)
    ax_bee.axvline(0, color="#222222", lw=0.9, ls="--")
    ax_bee.set_yticks(range(len(top15)))
    ax_bee.set_yticklabels(top15, fontsize=8.4)
    ax_bee.set_xlabel("SHAP-вклад в log-odds задержки (XGBoost)")
    ax_bee.set_title("A. SHAP Beeswarm: Топ-15 признаков (20 000 рейсов Holdout)", fontweight="bold")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_bee, pad=0.02, aspect=28, fraction=0.04)
    cbar.set_ticks([0.05, 0.95])
    cbar.set_ticklabels(["Низк.", "Выс."])
    cbar.set_label("Значение", fontsize=8)

    # Panel B: Grouped SHAP share by feature family (XGBoost vs LogReg)
    ax_fam = fig.add_subplot(gs_top[0, 1])
    fam_plot = fam_df.iloc[::-1]
    y_f = np.arange(len(fam_plot))
    ax_fam.barh(y_f + 0.18, fam_plot["xgb_share_pct"], height=0.35, color=PALETTE["blue"], label="XGBoost (нелинейная)")
    ax_fam.barh(y_f - 0.18, fam_plot["lr_share_pct"], height=0.35, color=PALETTE["orange"], alpha=0.85, label="LogReg L2 (линейная)")
    for yi, (vx, vl) in enumerate(zip(fam_plot["xgb_share_pct"], fam_plot["lr_share_pct"])):
        ax_fam.text(vx + 0.4, yi + 0.18, f"{vx:.1f}%", va="center", fontsize=7.8, color=PALETTE["blue"], fontweight="bold")
        ax_fam.text(vl + 0.4, yi - 0.18, f"{vl:.1f}%", va="center", fontsize=7.5, color="#A85A2A")
    ax_fam.set_yticks(y_f)
    ax_fam.set_yticklabels(fam_plot["family"], fontsize=8.2)
    ax_fam.set_xlabel("Доля суммарного |SHAP| (%)")
    ax_fam.set_xlim(0, max(fam_plot["xgb_share_pct"].max(), fam_plot["lr_share_pct"].max()) * 1.18)
    ax_fam.set_title("B. Вклад семейств признаков: XGBoost vs LogReg", fontweight="bold")
    ax_fam.legend(loc="lower right", fontsize=8.5)

    # Panel C, D, E: 3 SHAP Dependence plots showing non-linear effects
    dep_specs = [
        ("aux_delay_q82", "dep_hour", "C. Главный драйвер aux_delay_q82 (#1)\n(цвет = час вылета)", (-5, 90)),
        ("aux_delay_huber", "dep_hour", "D. Нелинейность aux_delay_huber (#2)\n(цвет = час вылета)", (-18, 35)),
        ("tfm3_air_vs_roll7", "us_roll7_dr", "E. Сигнал TimesFM 3.0: tfm3_air_vs_roll7 (#6)\n(цвет = us_roll7_dr)", (-0.12, 0.12)),
    ]
    for k, (f_main, f_color, title_d, xlim_d) in enumerate(dep_specs):
        ax_d = fig.add_subplot(gs_bot[0, k])
        j_m = win_feats.index(f_main)
        x_v = ho_samp[f_main].to_numpy(dtype=float)[bee_idx]
        s_v = shap_xgb[bee_idx, j_m]
        c_v = ho_samp[f_color].to_numpy(dtype=float)[bee_idx]
        c_lo, c_hi = np.nanpercentile(c_v, [5, 95])
        sc = ax_d.scatter(x_v, s_v, c=np.clip(c_v, c_lo, c_hi), cmap="viridis", s=6, alpha=0.45, edgecolors="none", rasterized=True)
        m_valid = np.isfinite(x_v) & (x_v >= xlim_d[0]) & (x_v <= xlim_d[1])
        bins_x = np.linspace(xlim_d[0], xlim_d[1], 18)
        bx, by = [], []
        for b0, b1 in zip(bins_x[:-1], bins_x[1:]):
            mb = m_valid & (x_v >= b0) & (x_v < b1)
            if mb.sum() >= 20:
                bx.append(0.5 * (b0 + b1))
                by.append(np.median(s_v[mb]))
        ax_d.plot(bx, by, color="#C44E52", lw=2.2, label="Медианный тренд")
        ax_d.axhline(0, color="#333", lw=0.8, ls="--")
        ax_d.set_xlim(xlim_d)
        ax_d.set_xlabel(f_main, fontsize=8.5)
        ax_d.set_ylabel("SHAP (log-odds)" if k == 0 else "")
        ax_d.set_title(title_d, fontweight="bold", fontsize=8.9)
        ax_d.legend(loc="upper left", fontsize=7.5)
        cb_d = fig.colorbar(sc, ax=ax_d, pad=0.02, aspect=22, fraction=0.045)
        cb_d.ax.tick_params(labelsize=7.5)

    fig.suptitle("Этап 4: Глобальная интерпретация XGBoost_Optuna_Tuned (SHAP на Holdout)", fontsize=12.5, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "01_shap_global_and_dependence.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Cross-Model Explanation Comparison (XGBoost vs LogReg) ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6))

    # Left: Scatter of mean(|SHAP|) XGBoost vs LogReg
    ax = axes[0]
    for fam, grp in imp_df.groupby("family"):
        ax.scatter(
            grp["lr_mean_abs_shap"],
            grp["xgb_mean_abs_shap"],
            s=44,
            alpha=0.85,
            color=FAMILY_COLORS.get(fam, "#555"),
            label=fam,
            edgecolors="white",
            linewidth=0.5,
        )
    lim_max = max(imp_df["xgb_mean_abs_shap"].max(), imp_df["lr_mean_abs_shap"].max()) * 1.08
    ax.plot([0, lim_max], [0, lim_max], ls="--", color="#888", lw=1)
    annot_offsets = {
        "aux_delay_q82": (6, -3),
        "aux_delay_huber": (6, -3),
        "us_roll7_dr": (-4, 8),
        "te_DEST_HOUR": (6, 4),
        "ao_roll30_dr": (6, -9),
        "AIRLINE_CODE": (6, -10),
        "te_AIRLINE_HOUR": (6, -6),
        "tfm3_air_vs_roll7": (-58, 9),
        "orig_fracdiff": (-45, -12),
    }
    for feat_a, (dx, dy) in annot_offsets.items():
        r = imp_df[imp_df["feature"] == feat_a].iloc[0]
        ax.annotate(
            feat_a,
            (r["lr_mean_abs_shap"], r["xgb_mean_abs_shap"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            fontweight="bold" if feat_a in ("aux_delay_q82", "aux_delay_huber", "us_roll7_dr") else "normal",
            color="#222",
            arrowprops=dict(arrowstyle="-", color="#999", lw=0.6) if abs(dx) > 15 or abs(dy) > 8 else None,
        )
    ax.set_xlim(-0.01, 0.30)
    ax.set_ylim(-0.01, 0.41)
    ax.set_xlabel("LogReg_L2_Selected: mean(|SHAP|)")
    ax.set_ylabel("XGBoost_Optuna_Tuned: mean(|SHAP|)")
    ax.set_title(
        f"A. Согласованность важности (75 фич)\nSpearman ρ = {spearman_global.statistic:.3f} | Top-15 overlap = {len(top15_xgb & top15_lr)}/15",
        fontweight="bold",
        fontsize=9.5,
    )
    ax.legend(fontsize=6.9, loc="upper left", frameon=True, framealpha=0.92)

    # Middle: Paired top-15 comparison (sorted by max importance)
    ax = axes[1]
    top_cmp = (
        imp_df.assign(max_s=lambda d: np.maximum(d["xgb_mean_abs_shap"], d["lr_mean_abs_shap"]))
        .sort_values("max_s", ascending=False)
        .head(15)
        .iloc[::-1]
    )
    y_c = np.arange(len(top_cmp))
    ax.barh(y_c + 0.18, top_cmp["xgb_mean_abs_shap"], height=0.35, color=PALETTE["blue"], label="XGBoost")
    ax.barh(y_c - 0.18, top_cmp["lr_mean_abs_shap"], height=0.35, color=PALETTE["orange"], alpha=0.88, label="LogReg L2")
    ax.set_yticks(y_c)
    ax.set_yticklabels(top_cmp["feature"], fontsize=8)
    ax.set_xlabel("mean(|SHAP|), log-odds")
    ax.set_title("B. Топ-15 признаков: XGBoost vs LogReg", fontweight="bold", fontsize=9.5)
    ax.legend(loc="lower right", fontsize=8.5)

    # Right: Where models disagree (|p_xgb - p_lr|)
    ax = axes[2]
    diff_bins = [
        ("LogReg >> XGB\n(Δ ≤ −0.10)", diff_p <= -0.10),
        ("LogReg > XGB\n(−0.10..−0.04)", (diff_p > -0.10) & (diff_p <= -0.04)),
        ("Согласны\n(|Δ| < 0.04)", np.abs(diff_p) < 0.04),
        ("XGB > LogReg\n(+0.04..+0.10)", (diff_p >= 0.04) & (diff_p < 0.10)),
        ("XGB >> LogReg\n(Δ ≥ +0.10)", diff_p >= 0.10),
    ]
    d_lbls, d_fact, d_xgb, d_lr, d_cnts = [], [], [], [], []
    for lb, m in diff_bins:
        d_lbls.append(f"{lb}\n(n={m.sum():,})")
        d_fact.append(y_ho[m].mean() * 100)
        d_xgb.append(p_xgb[m].mean() * 100)
        d_lr.append(p_lr[m].mean() * 100)
        d_cnts.append(m.sum())
    x_d = np.arange(len(d_lbls))
    w_b = 0.25
    ax.bar(x_d - w_b, d_fact, width=w_b, color=PALETTE["green"], label="Факт задержек (%)")
    ax.bar(x_d, d_xgb, width=w_b, color=PALETTE["blue"], label="Прогноз XGBoost (%)")
    ax.bar(x_d + w_b, d_lr, width=w_b, color=PALETTE["orange"], label="Прогноз LogReg (%)")
    for xi, (vf, vx, vl) in enumerate(zip(d_fact, d_xgb, d_lr)):
        ax.text(xi - w_b, vf + 1.0, f"{vf:.0f}%", ha="center", fontsize=7, fontweight="bold", color="#2E7D32")
    ax.set_xticks(x_d)
    ax.set_xticklabels(d_lbls, fontsize=7.3)
    ax.set_ylabel("Вероятность / доля задержек (%)")
    ax.set_ylim(0, max(max(d_fact), max(d_xgb), max(d_lr)) * 1.18)
    ax.set_title(
        f"C. Расхождения прогнозов (|Δ|≥0.10: {dis_stats['pct_diff_ge_010']:.1f}% рейсов)\nКто точнее при споре моделей?",
        fontweight="bold",
        fontsize=9.5,
    )
    ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("Сопоставление объяснений и решений: XGBoost_Optuna_Tuned vs LogReg_L2_Selected", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_shap_vs_logreg_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Local Explanations (SHAP + LIME + LogReg) on 4 Cases (TP, TN, FP, FN) ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    quad_titles = {
        "TP": ("TP — Верно предсказанная задержка", "#2E7D32"),
        "TN": ("TN — Верно предсказанный рейс вовремя", "#4C72B0"),
        "FP": ("FP — Ложная тревога (ошибка 1-го рода)", "#DD8452"),
        "FN": ("FN — Пропущенная задержка (ошибка 2-го рода)", "#C44E52"),
    }
    for ax, label in zip(axes.flat, ["TP", "TN", "FP", "FN"]):
        c = local_cases_out[label]
        fi = c["flight_info"]
        # Merge top-8 XGB SHAP features with their LogReg SHAP & LIME weights (normalized to same scale for visual direction)
        top8 = c["shap_xgb_top10"][:8][::-1]
        lr_dict = {d["feature"]: d["shap"] for d in c["shap_lr_top10"]}
        # Also pull exact LogReg SHAP for all 8 features directly
        row_df = pd.DataFrame([case_rows[label]])
        Xt_l1 = pre_lr.transform(prepare_lr_df(row_df, lr_pack))
        sv_l1_full = aggregate_logreg_shap(lin_expl.shap_values(Xt_l1), ohe_names, win_feats, cat_cols)[0]
        lime_dict = {d["feature"]: d["weight"] for d in c["lime_xgb_top12"]}

        feats_lbl = [f"{d['feature']} = {d['value']}" for d in top8]
        v_xgb = [d["shap"] for d in top8]
        v_lr = [float(sv_l1_full[win_feats.index(d["feature"])]) for d in top8]
        # Scale LIME prob-weights (~dP) to log-odds equivalent: d(logit) ≈ dP / (p*(1-p))
        p_c = np.clip(fi["p_xgboost"], 0.05, 0.95)
        scale_lo = 1.0 / (p_c * (1.0 - p_c))
        v_lime = [lime_dict.get(d["feature"], 0.0) * scale_lo for d in top8]

        y_l = np.arange(len(top8))
        h = 0.25
        ax.barh(y_l + h, v_xgb, height=h, color=PALETTE["blue"], label="XGBoost SHAP (log-odds)")
        ax.barh(y_l, v_lime, height=h, color=PALETTE["red"], alpha=0.85, label="XGBoost LIME (≈log-odds)")
        ax.barh(y_l - h, v_lr, height=h, color=PALETTE["orange"], alpha=0.85, label="LogReg SHAP (log-odds)")
        ax.axvline(0, color="#222", lw=0.9)
        ax.set_yticks(y_l)
        ax.set_yticklabels(feats_lbl, fontsize=8.1)
        ax.set_xlabel("Локальный вклад в риск задержки (→ выше риск)")

        t_main, t_col = quad_titles[label]
        subtitle = (
            f"{fi['airline']}{fi['fl_number']} {fi['origin']}→{fi['dest']} | {fi['fl_date']}, {fi['dep_hour']:02d}:00 | "
            f"Факт: {fi['actual_arr_delay']:+.0f} мин\n"
            f"P(Ens)={fi['p_ensemble_platt']:.2f} | P(XGB)={fi['p_xgboost']:.2f} | P(LogReg)={fi['p_logreg']:.2f} | "
            f"LIME R²={c['lime_xgb_r2']:.2f} | Знаки SHAP/LIME: {c['shap_lime_sign_agreement']}"
        )
        ax.set_title(f"{t_main}\n{subtitle}", fontweight="bold", fontsize=9.2, color=t_col)
        if label == "TP":
            ax.legend(loc="lower right", fontsize=7.8)

    fig.suptitle("Локальные объяснения (SHAP + LIME + сопоставление с LogReg) для 4 кейсов Holdout", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_local_explanations_shap_lime.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Error Analysis & Calibration ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Panel A: Confusion matrix
    ax = axes[0, 0]
    cm = np.array([[tn, fp], [fn, tp]])
    cm_pct = cm / cm.sum() * 100.0
    annot = np.array(
        [
            [f"TN\n{tn:,}\n({cm_pct[0,0]:.1f}%)", f"FP (Ложная тревога)\n{fp:,}\n({cm_pct[0,1]:.1f}%)"],
            [f"FN (Пропуск)\n{fn:,}\n({cm_pct[1,0]:.1f}%)", f"TP (Поймано)\n{tp:,}\n({cm_pct[1,1]:.1f}%)"],
        ]
    )
    sns.heatmap(cm_pct, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax, annot_kws={"size": 10, "weight": "bold"})
    ax.set_xticklabels(["Прогноз: Вовремя", "Прогноз: Задержка (≥0.21)"])
    ax.set_yticklabels(["Факт: Вовремя (<15м)", "Факт: Задержка (≥15м)"], rotation=0)
    ax.set_title(
        f"A. Матрица ошибок Ensemble_LOFO_PlattCalib (n={len(ho):,})\n"
        f"Precision={tp/(tp+fp):.3f} | Recall={tp/(tp+fn):.3f} | F1={2*tp/(2*tp+fp+fn):.3f}",
        fontweight="bold",
    )

    # Panel B: Detection rate & mean prob by actual ARR_DELAY severity
    ax = axes[0, 1]
    sev_df = pd.DataFrame(severity_rows)
    x_s = np.arange(len(sev_df))
    colors_s = [PALETTE["blue"] if not b else PALETTE["red"] for b in sev_df["is_delayed_class"]]
    bars = ax.bar(x_s, sev_df["pred_pos_rate_at_th"] * 100, color=colors_s, alpha=0.82, width=0.58, label="Доля срабатываний P≥0.21 (%)")
    ax.plot(x_s, sev_df["mean_p_ens"] * 100, "o-", color="#222222", lw=2, ms=6, label="Средняя прогнозная P (%)")
    for b, r in zip(bars, sev_df.itertuples()):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{r.pred_pos_rate_at_th*100:.1f}%\n(n={r.n:,})", ha="center", fontsize=7.3)
    ax.axvline(1.5, color="#555", ls="--", lw=1.1)
    ax.text(2.0, 94, "← Вовремя  |  Задержка (≥15м) →", fontsize=8, fontweight="bold", color="#444", ha="center")
    ax.set_xticks(x_s)
    ax.set_xticklabels(sev_df["bucket"], rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Процент (%)")
    ax.set_ylim(0, 105)
    ax.set_title("B. Чувствительность модели к тяжести задержки (ARR_DELAY)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # Panel C: Calibration / Reliability diagram
    ax = axes[1, 0]
    ax.plot([0, 0.85], [0, 0.85], "k--", lw=1.1, label="Идеальная калибровка")
    cal_models = [
        ("Ensemble_LOFO_PlattCalib", p_ens, PALETTE["red"], "-o", 2.2),
        ("XGBoost_Optuna_Tuned", p_xgb, PALETTE["blue"], "-s", 1.7),
        ("LogReg_L2_Selected", p_lr, PALETTE["orange"], "--^", 1.5),
        ("B0_LogReg_Raw", p_b0, PALETTE["gray"], ":d", 1.4),
    ]
    for m_lbl, p_arr, col, sty, lw in cal_models:
        prob_true, prob_pred = calibration_curve(y_ho, p_arr, n_bins=12, strategy="quantile")
        ece_v = calib_summary[m_lbl]["ece"]
        brier_v = calib_summary[m_lbl]["brier"]
        ax.plot(prob_pred, prob_true, sty, color=col, lw=lw, ms=4.5, label=f"{m_lbl} (ECE={ece_v:.3f}, Brier={brier_v:.4f})")
    ax.set_xlabel("Средняя предсказанная вероятность")
    ax.set_ylabel("Фактическая доля задержек (лето 2023)")
    ax.set_xlim(0, 0.85)
    ax.set_ylim(0, 0.85)
    ax.set_title("C. Калибровка на Holdout (сдвиг базы 18.3% → 26.2%)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.6)

    # Panel D: Feature profile of TP vs FP vs FN vs TN (standardized z-scores)
    ax = axes[1, 1]
    z_feats = ["aux_delay_huber", "dep_hour", "tfm3_air_vs_roll7", "us_roll7_dr", "orig_lag1_dr", "air_lag1_cancel", "te_DEST_HOUR", "DISTANCE"]
    z_mat = pd.DataFrame(index=["TP", "FP", "FN", "TN"], columns=z_feats, dtype=float)
    for f in z_feats:
        mu, sd = ho[f].mean(), ho[f].std() + 1e-9
        for q in ["TP", "FP", "FN", "TN"]:
            z_mat.loc[q, f] = (quad_profile.loc[q, f] - mu) / sd
    sns.heatmap(z_mat, annot=True, fmt="+.2f", cmap="RdBu_r", center=0, vmin=-0.8, vmax=0.8, ax=ax, cbar_kws={"label": "Отклонение от среднего (z-score)"})
    ax.set_xticklabels(z_feats, rotation=28, ha="right", fontsize=8)
    ax.set_title("D. Профиль признаков в квадрантах ошибок (TP / FP / FN / TN)", fontweight="bold")

    fig.suptitle("Этап 4: Анализ ошибок, тяжести задержек и калибровки на Holdout", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_error_analysis_and_calibration.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 5: Subgroup Slicing (Airlines, Top-15 Airports, Departure Hour, Tiers/Distance) ---
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))

    # Panel A: Airlines PR-AUC (Ensemble vs B0 baseline) + Base rate
    ax = axes[0, 0]
    air_df = pd.DataFrame(
        [
            {
                "airline": r["group"],
                "n": r["ens"]["n"],
                "pr_ens": r["ens"]["pr_auc"],
                "pr_b0": r["b0"]["pr_auc"],
                "roc_ens": r["ens"]["roc_auc"],
                "base": r["ens"]["pos_rate"],
            }
            for r in slices_airline
        ]
    ).sort_values("pr_ens", ascending=True)
    y_a = np.arange(len(air_df))
    ax.barh(y_a + 0.17, air_df["pr_ens"], height=0.34, color=PALETTE["blue"], label="Ensemble PR-AUC")
    ax.barh(y_a - 0.17, air_df["pr_b0"], height=0.34, color="#BBBBBB", label="B0_LogReg_Raw PR-AUC")
    ax.scatter(air_df["base"], y_a, color=PALETTE["red"], s=28, zorder=5, label="Доля задержек (Base Rate)")
    for yi, r in enumerate(air_df.itertuples()):
        ax.text(r.pr_ens + 0.008, yi + 0.17, f"{r.pr_ens:.3f} (ROC {r.roc_ens:.2f})", va="center", fontsize=7.3)
    ax.set_yticks(y_a)
    ax.set_yticklabels([f"{r.airline} ({r.n:,})" for r in air_df.itertuples()], fontsize=8)
    ax.set_xlim(0, 0.72)
    ax.set_xlabel("PR-AUC / Base Rate")
    ax.set_title("A. Качество по 15 авиакомпаниям Holdout", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel B: Top-15 Origin Airports (PR-AUC vs Base Rate & ROC-AUC)
    ax = axes[0, 1]
    ap_df = pd.DataFrame(
        [
            {
                "ap": r["group"],
                "n": r["ens"]["n"],
                "pr_ens": r["ens"]["pr_auc"],
                "roc_ens": r["ens"]["roc_auc"],
                "base": r["ens"]["pos_rate"],
                "gain": r["ens"]["pr_auc"] - r["b0"]["pr_auc"],
            }
            for r in slices_orig_top15
        ]
    )
    sc = ax.scatter(ap_df["base"] * 100, ap_df["pr_ens"], s=ap_df["n"] / 22, c=ap_df["roc_ens"], cmap="viridis", alpha=0.88, edgecolors="#222", lw=0.7)
    ap_offsets = {
        "MCO": (-28, -14),
        "DEN": (6, 4),
        "CLT": (6, -6),
        "LAS": (-16, 8),
        "BOS": (7, -10),
        "DFW": (6, 6),
        "ATL": (-36, -12),
        "ORD": (7, -4),
        "LGA": (7, 4),
        "DCA": (-36, 4),
        "PHX": (6, 3),
        "DTW": (6, -5),
        "LAX": (6, 4),
        "SEA": (7, 2),
        "SFO": (7, -8),
    }
    for r in ap_df.itertuples():
        dx, dy = ap_offsets.get(r.ap, (5, 3))
        ax.annotate(f"{r.ap} ({r.roc_ens:.2f})", (r.base * 100, r.pr_ens), xytext=(dx, dy), textcoords="offset points", fontsize=7.3, fontweight="bold")
    ax.set_xlim(19.5, 43.0)
    ax.set_ylim(0.28, 0.71)
    ax.set_xlabel("Базовая доля задержек в аэропорту (%)")
    ax.set_ylabel("Holdout PR-AUC (Ensemble)")
    ax.set_title("B. Топ-15 аэропортов вылета (размер = трафик, цвет = ROC-AUC)", fontweight="bold")
    fig.colorbar(sc, ax=ax, pad=0.02, label="ROC-AUC")

    # Panel C: Quality by Departure Hour (05..23)
    ax = axes[1, 0]
    hr_df = pd.DataFrame(
        [
            {
                "hour": int(float(r["group"])),
                "pr_ens": r["ens"]["pr_auc"],
                "pr_b0": r["b0"]["pr_auc"],
                "roc_ens": r["ens"]["roc_auc"],
                "base": r["ens"]["pos_rate"],
            }
            for r in slices_hour
        ]
    )
    ax.plot(hr_df["hour"], hr_df["pr_ens"], "o-", color=PALETTE["blue"], lw=2.2, label="Ensemble PR-AUC")
    ax.plot(hr_df["hour"], hr_df["pr_b0"], "s--", color="#999999", lw=1.5, label="B0_LogReg_Raw PR-AUC")
    ax.plot(hr_df["hour"], hr_df["roc_ens"], "^-", color=PALETTE["green"], lw=1.9, label="Ensemble ROC-AUC")
    ax.fill_between(hr_df["hour"], 0, hr_df["base"], color=PALETTE["red"], alpha=0.14, label="Доля задержек (Base Rate)")
    ax.set_xticks(range(5, 24, 2))
    ax.set_xlabel("Час вылета (местное время)")
    ax.set_ylabel("Метрика / Доля")
    ax.set_ylim(0, 0.80)
    ax.set_title("C. Качество по часам суток (внутрисуточный каскад)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8)

    # Panel D: Airport Tiers & Distance Buckets (ROC-AUC + PR-AUC lift over B0)
    ax = axes[1, 1]
    comb_rows = []
    for r in slices_tier:
        comb_rows.append(("Тир: " + r["group"][3:], r["ens"]["roc_auc"], r["xgb"]["roc_auc"], r["lr"]["roc_auc"], r["b0"]["roc_auc"]))
    for r in slices_dist:
        comb_rows.append(("Дист: " + r["group"][3:], r["ens"]["roc_auc"], r["xgb"]["roc_auc"], r["lr"]["roc_auc"], r["b0"]["roc_auc"]))
    c_df = pd.DataFrame(comb_rows, columns=["slice", "ens", "xgb", "lr", "b0"]).iloc[::-1]
    y_t = np.arange(len(c_df))
    ax.barh(y_t + 0.22, c_df["ens"], height=0.22, color=PALETTE["red"], label="Ensemble_LOFO_Platt")
    ax.barh(y_t, c_df["xgb"], height=0.22, color=PALETTE["blue"], label="XGBoost_Optuna")
    ax.barh(y_t - 0.22, c_df["b0"], height=0.22, color="#BBBBBB", label="B0_LogReg_Raw")
    for yi, r in enumerate(c_df.itertuples()):
        ax.text(r.ens + 0.003, yi + 0.22, f"{r.ens:.3f}", va="center", fontsize=7.5, fontweight="bold", color=PALETTE["red"])
    ax.set_yticks(y_t)
    ax.set_yticklabels(c_df["slice"], fontsize=8.2)
    ax.set_xlim(0.60, 0.76)
    ax.set_xlabel("Holdout ROC-AUC")
    ax.set_title("D. Устойчивость по размеру аэропорта и дальности перелёта", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)

    fig.suptitle("Этап 4: Разброс качества по группам объектов (авиакомпании, хабы, время, дальность)", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "05_slices_airlines_airports_hours.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 6: Temporal Stability & Data Drift (PSI / KS) ---
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10))

    # Panel A: Weekly Holdout dynamics (Delay rate vs Mean Pred + ROC-AUC & PR-AUC)
    ax = axes[0, 0]
    wk_df = pd.DataFrame(
        [
            {
                "wk": pd.Timestamp(r["group"]),
                "dr": r["ens"]["pos_rate"],
                "mp": r["ens"]["mean_pred"],
                "pr": r["ens"]["pr_auc"],
                "roc": r["ens"]["roc_auc"],
                "brier": r["ens"]["brier"],
                "n": r["ens"]["n"],
            }
            for r in slices_week
        ]
    )
    ax.plot(wk_df["wk"], wk_df["dr"] * 100, "o-", color=PALETTE["red"], lw=2.2, label="Факт задержек (%)")
    ax.plot(wk_df["wk"], wk_df["mp"] * 100, "s--", color=PALETTE["blue"], lw=2.0, label="Средний прогноз Ensemble (%)")
    ax.fill_between(wk_df["wk"], wk_df["mp"] * 100, wk_df["dr"] * 100, color=PALETTE["orange"], alpha=0.18, label="Калибровочный разрыв")
    ax_r = ax.twinx()
    ax_r.plot(wk_df["wk"], wk_df["roc"], "^-", color=PALETTE["green"], lw=1.8, alpha=0.85, label="ROC-AUC (правая ось)")
    ax_r.set_ylim(0.55, 0.80)
    ax_r.set_ylabel("ROC-AUC", color=PALETTE["green"])
    ax_r.spines["top"].set_visible(False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.set_ylabel("Доля задержек / Прогноз (%)")
    ax.set_title("A. Понедельная динамика Holdout (июнь–август 2023)", fontweight="bold")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_r.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=7.6)

    # Panel B: CV Folds (Summer 22..Spring 23) vs Holdout (Summer 23)
    ax = axes[0, 1]
    cvh_df = pd.DataFrame(cv_vs_ho)
    x_cv = np.arange(len(cvh_df))
    w = 0.25
    ax.bar(x_cv - w, cvh_df["ens_pr_auc"], width=w, color=PALETTE["red"], label="Ensemble PR-AUC")
    ax.bar(x_cv, cvh_df["xgb_pr_auc"], width=w, color=PALETTE["blue"], label="XGBoost PR-AUC")
    ax.bar(x_cv + w, cvh_df["lr_pr_auc"], width=w, color=PALETTE["orange"], label="LogReg PR-AUC")
    ax.plot(x_cv, cvh_df["ens_roc_auc"], "D-", color="#222222", lw=2, ms=6, label="Ensemble ROC-AUC")
    for xi, r in enumerate(cvh_df.itertuples()):
        ax.text(xi - w, r.ens_pr_auc + 0.01, f"{r.ens_pr_auc:.3f}", ha="center", fontsize=7.4, fontweight="bold", color=PALETTE["red"])
        ax.text(xi, r.ens_roc_auc + 0.015, f"{r.ens_roc_auc:.3f}", ha="center", fontsize=7.6, fontweight="bold")
    ax.axvline(3.5, color="#444", ls="--", lw=1.2)
    ax.set_xticks(x_cv)
    ax.set_xticklabels(cvh_df["period"], rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0.25, 0.80)
    ax.set_ylabel("PR-AUC / ROC-AUC")
    ax.set_title("B. Стабильность по сезонам: 4-Fold CV → Holdout (Лето 2023)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel C: Top-15 Drifted Features by PSI (Train vs Holdout)
    ax = axes[1, 0]
    top_dr = drift_df.head(15).iloc[::-1]
    cols_dr = [PALETTE["red"] if v >= 0.25 else (PALETTE["orange"] if v >= 0.10 else PALETTE["blue"]) for v in top_dr["psi"]]
    y_dr = np.arange(len(top_dr))
    ax.barh(y_dr, top_dr["psi"], color=cols_dr, height=0.68)
    ax.axvline(0.10, color=PALETTE["orange"], ls="--", lw=1.1, label="Умеренный сдвиг (0.10)")
    ax.axvline(0.25, color=PALETTE["red"], ls="--", lw=1.1, label="Сильный сдвиг (0.25)")
    for yi, r in enumerate(top_dr.itertuples()):
        ax.text(r.psi + 0.03, yi, f"{r.psi:.2f}", va="center", fontsize=7.5)
    ax.set_yticks(y_dr)
    ax.set_yticklabels(top_dr["feature"], fontsize=8)
    ax.set_xlim(0, top_dr["psi"].max() * 1.15)
    ax.set_xlabel("PSI (Train 2019–2023 → Holdout Лето 2023)")
    ax.set_title("C. Топ-15 признаков с наибольшим сдвигом (PSI)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)

    # Panel D: Impact vs Drift quadrant (PSI vs XGBoost mean(|SHAP|))
    ax = axes[1, 1]
    for fam, grp in drift_df.groupby("family"):
        ax.scatter(
            grp["psi"],
            grp["xgb_mean_abs_shap"],
            s=48,
            alpha=0.85,
            color=FAMILY_COLORS.get(fam, "#555"),
            label=fam,
            edgecolors="white",
            lw=0.5,
        )
    ax.axvline(0.25, color=PALETTE["red"], ls="--", lw=1.0)
    ax.axhline(drift_df["xgb_mean_abs_shap"].quantile(0.85), color="#555", ls=":", lw=1.0)
    # Annotate key story points cleanly
    drift_annot = {
        "aux_delay_q82": (7, -3),
        "aux_delay_huber": (7, -3),
        "te_DEST_HOUR": (7, 4),
        "ao_roll30_dr": (7, -4),
        "tfm3_air_vs_roll7": (7, -8),
        "us_roll7_dr": (-12, 8),
        "vonmises_summer_peak": (-110, 8),
        "us_egarch_vol": (6, 8),
        "tfm3_orig_q50": (6, -12),
    }
    for feat_d, (dx, dy) in drift_annot.items():
        r = drift_df[drift_df["feature"] == feat_d].iloc[0]
        ax.annotate(
            feat_d,
            (r["psi"], r["xgb_mean_abs_shap"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            fontweight="bold" if feat_d in ("aux_delay_q82", "aux_delay_huber", "us_roll7_dr", "vonmises_summer_peak") else "normal",
            arrowprops=dict(arrowstyle="-", color="#999", lw=0.6) if abs(dx) > 15 or abs(dy) > 7 else None,
        )
    ax.set_xlim(-0.2, 9.8)
    ax.set_ylim(-0.015, 0.405)
    ax.set_xlabel("Covariate Shift (PSI, Train → Holdout)")
    ax.set_ylabel("Важность признака: XGBoost mean(|SHAP|)")
    ax.set_title("D. Карта риска дрифта: Важность (SHAP) vs Сдвиг (PSI)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.8)

    fig.suptitle("Этап 4: Устойчивость по периодам и диагностика сдвига данных (PSI / KS)", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "06_temporal_stability_and_drift.png", bbox_inches="tight")
    plt.close(fig)

    log(f"All 6 figures saved to {FIG_DIR}. Total runtime: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
