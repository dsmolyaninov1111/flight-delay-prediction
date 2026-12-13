"""
Stage 4: Final Model Training (up to 2023-05-31) & Single-Shot Holdout Evaluation (2023-06-15 .. 2023-08-31).

Saves:
  - models/xgb_final.ubj, lgbm_default_final.txt, lgbm_optuna_final.txt, cb_final.cbm,
    logreg_final.joblib, resnet_final.pt, ensemble_meta.joblib, feature_metadata.json
  - models/holdout_eval_bundle.parquet   (150k Holdout flights: metadata + 75 features + all model probs)
  - models/train_background_sample.parquet (5k train sample: for LIME background & PSI/KS drift analysis)
  - artifacts/stage4_holdout_metrics.json  (complete Holdout evaluation metrics)
"""

import gc
import json
import os
import sys
import time
import warnings
from datetime import date, timedelta
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import xgboost as xgb
from arch import arch_model
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.tsa.seasonal import MSTL
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_START = date(2019, 1, 1)
TRAIN_END = date(2023, 5, 31)
HOLDOUT_START = date(2023, 6, 15)  # 14-day embargo gap (2023-06-01..14)
HOLDOUT_END = date(2023, 8, 31)

T0 = time.time()
N_CPUS = os.cpu_count() or 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(min(12, N_CPUS))

def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)

def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))

def best_thresh(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    bf, bt = -1.0, 0.35
    for t in np.linspace(0.18, 0.52, 35):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > bf:
            bf, bt = f1, float(t)
    return bt

def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, th: float) -> dict:
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "pr_auc": float(average_precision_score(y_true, p)),
        "roc_auc": float(roc_auc_score(y_true, p)),
        "logloss": float(log_loss(y_true, p)),
        "brier": float(brier_score_loss(y_true, p)),
        "f1": float(f1_score(y_true, (p >= th).astype(int), zero_division=0)),
        "threshold": float(th),
    }

def get_ffd_weights(d: float = 0.40, thres: float = 0.01) -> np.ndarray:
    w, k = [1.0], 1
    while True:
        w_ = -w[-1] / k * (d - k + 1)
        if abs(w_) < thres:
            break
        w.append(w_)
        k += 1
    return np.array(w[::-1], dtype=np.float64)

FFD_W = get_ffd_weights(0.40, 0.01)

def apply_causal_ffd(arr: np.ndarray) -> np.ndarray:
    n, wlen = len(arr), len(FFD_W)
    out = np.full(n, np.nan, dtype=np.float32)
    if n < wlen:
        return out
    conv = np.convolve(arr.astype(np.float64), FFD_W[::-1], mode="valid")
    out[wlen - 1 :] = conv.astype(np.float32)
    return out

def apply_causal_haar_wavelets(arr: np.ndarray):
    """Exact pure-NumPy 3-level Haar DWT on trailing 16-day window (matches pywt.wavedec level=3)."""
    n = len(arr)
    e2 = np.zeros(n, dtype=np.float32)
    e4 = np.zeros(n, dtype=np.float32)
    e8 = np.zeros(n, dtype=np.float32)
    ratio = np.ones(n, dtype=np.float32)
    a = arr.astype(np.float64)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for t in range(15, n):
        s0 = a[t - 15 : t + 1]
        cD1 = (s0[0::2] - s0[1::2]) * inv_sqrt2
        cA1 = (s0[0::2] + s0[1::2]) * inv_sqrt2
        cD2 = (cA1[0::2] - cA1[1::2]) * inv_sqrt2
        cA2 = (cA1[0::2] + cA1[1::2]) * inv_sqrt2
        cD3 = (cA2[0::2] - cA2[1::2]) * inv_sqrt2
        v2 = float(np.mean(cD1 ** 2))
        v4 = float(np.mean(cD2 ** 2))
        v8 = float(np.mean(cD3 ** 2))
        e2[t], e4[t], e8[t] = v2, v4, v8
        ratio[t] = (v2 + 1e-6) / (v8 + 1e-6)
    return e2, e4, e8, ratio

def spec_entropy(ts: np.ndarray) -> float:
    ts = ts[~np.isnan(ts)]
    if len(ts) < 30 or np.std(ts) < 1e-8:
        return 0.9
    x = ts - np.mean(ts)
    psd = np.abs(np.fft.rfft(x)) ** 2
    psd = psd[1:]
    s = np.sum(psd)
    if s <= 0:
        return 0.9
    p = psd / s
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)) / np.log(max(2, len(psd))))

def fit_egarch_and_filter(us_series_pd: pd.DataFrame, tr_e: date, va_e: date) -> pd.DataFrame:
    s_all = us_series_pd.set_index("FL_DATE")["us_lag1_dr"].sort_index()
    s_tr = s_all.loc[s_all.index <= pd.Timestamp(tr_e)]
    mu = float(s_tr.mean())
    r_tr = (s_tr - mu) * 100.0
    try:
        res = arch_model(r_tr, vol="EGARCH", p=1, o=1, q=1, dist="normal", rescale=False).fit(
            disp="off", show_warning=False
        )
        params = res.params
        omega = float(params.get("omega", -0.5))
        alpha = float(params.get("alpha[1]", 0.2))
        gamma = float(params.get("gamma[1]", 0.05))
        beta = float(params.get("beta[1]", 0.85))
    except Exception:
        omega, alpha, gamma, beta = -0.3, 0.2, 0.05, 0.85

    s_sub = s_all.loc[s_all.index <= pd.Timestamp(va_e)]
    vals = (s_sub.values - mu) * 100.0
    log_var = np.zeros(len(vals), dtype=np.float64)
    log_var[0] = np.log(max(1e-4, np.var(r_tr)))
    c_norm = np.sqrt(2.0 / np.pi)
    for t in range(1, len(vals)):
        sig_prev = np.exp(0.5 * np.clip(log_var[t - 1], -10.0, 10.0))
        z_prev = np.clip(vals[t - 1] / max(1e-3, sig_prev), -6.0, 6.0)
        lv = omega + alpha * (abs(z_prev) - c_norm) + gamma * z_prev + beta * log_var[t - 1]
        log_var[t] = np.clip(lv, -10.0, 10.0)
    sigma = np.exp(0.5 * log_var) / 100.0
    return pd.DataFrame({"FL_DATE": s_sub.index.date, "us_egarch_vol": sigma.astype(np.float32)})

def extend_tfm3_with_causal_surrogate(
    tfm_df: pl.DataFrame,
    ent_ts: pl.DataFrame,
    key_col: str,
    ts_key_col: str,
    prefix: str,
    target_cols: list[str],
    top24: list[str] | None,
) -> tuple[pl.DataFrame, str]:
    """Use real TimesFM 3.0 features where available (<= 2023-05-31); if Holdout dates are missing,
    extend causally using a Ridge surrogate fitted strictly on train <= 2023-05-31."""
    max_d = tfm_df["FL_DATE"].max()
    if max_d >= HOLDOUT_END:
        return tfm_df, "google_timesfm3_v3"

    log(f"  TimesFM3 ({key_col}) ends at {max_d} < {HOLDOUT_END}; fitting causal D-1 Ridge surrogate on <= {TRAIN_END}...")
    lag_cols = [
        f"{prefix}_lag1_dr", f"{prefix}_lag2_dr", f"{prefix}_lag7_dr",
        f"{prefix}_roll3_dr", f"{prefix}_roll7_dr", f"{prefix}_roll14_dr",
        f"{prefix}_roll30_dr", f"{prefix}_ewma03_dr", f"{prefix}_same_dow4w_dr",
    ]
    if top24 is not None:
        agg_ts = (
            ent_ts.with_columns(
                pl.when(pl.col(ts_key_col).is_in(top24))
                .then(pl.col(ts_key_col))
                .otherwise(pl.lit("REST_US"))
                .alias(key_col)
            )
            .group_by([key_col, "FL_DATE"])
            .agg([pl.col(c).mean().alias(c) for c in lag_cols])
        )
    else:
        agg_ts = ent_ts.select([key_col, "FL_DATE"] + lag_cols)

    tr_join = tfm_df.join(agg_ts, on=[key_col, "FL_DATE"], how="inner").filter(pl.col("FL_DATE") <= TRAIN_END).to_pandas()
    fut_df = agg_ts.filter(pl.col("FL_DATE") > max_d).to_pandas()

    X_tr = np.nan_to_num(tr_join[lag_cols].values.astype(np.float64), nan=0.183)
    X_fut = np.nan_to_num(fut_df[lag_cols].values.astype(np.float64), nan=0.183)

    out_fut = fut_df[["FL_DATE", key_col]].copy()
    for tc in target_cols:
        reg = Ridge(alpha=10.0)
        reg.fit(X_tr, tr_join[tc].values.astype(np.float64))
        pred = np.clip(reg.predict(X_fut), 0.005, 0.995).astype(np.float32)
        out_fut[tc] = pred

    ext_pl = pl.from_pandas(out_fut).with_columns(pl.col("FL_DATE").cast(pl.Date))
    # Ensure exact column order and types match tfm_df
    ext_pl = ext_pl.select([pl.col(c).cast(tfm_df.schema[c]) for c in tfm_df.columns])
    return pl.concat([tfm_df, ext_pl], how="vertical"), "causal_ridge_surrogate_holdout"

class PeriodicEmbeddings(nn.Module):
    def __init__(self, n_num: int, n_bins: int = 8, sigma: float = 0.15):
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
            )
            for _ in range(3)
        ])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x_cat, x_num):
        e = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        p = self.periodic(x_num)
        h = self.in_proj(torch.cat(e + [p, x_num], dim=1))
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).squeeze(1)

def main() -> None:
    log(f"Starting Stage 4 Final Training & Holdout Pipeline (CPUs={N_CPUS}, Device={DEVICE})")

    with open(ART_DIR / "selected_features.json", encoding="utf-8") as f:
        WIN_FEATURES = json.load(f)["features"]
    with open(ART_DIR / "optuna_histories.json", encoding="utf-8") as f:
        opt_hist = json.load(f)

    BASE_CATS = ["AIRLINE_CODE", "ORIGIN", "DEST"]
    CAT_COLS = [c for c in WIN_FEATURES if c in BASE_CATS]
    NUM_COLS = [c for c in WIN_FEATURES if c not in CAT_COLS]
    log(f"Loaded {len(WIN_FEATURES)} selected features ({len(CAT_COLS)} cat, {len(NUM_COLS)} num)")

    # 1. Load full data through HOLDOUT_END (2023-08-31)
    df_all = pl.read_parquet(DATA_DIR / "flights_completed.parquet").filter(pl.col("FL_DATE") <= HOLDOUT_END)
    sched_all = pl.read_parquet(DATA_DIR / "raw_schedule_and_disruptions.parquet").filter(pl.col("FL_DATE") <= HOLDOUT_END)
    tfm3_air = pl.read_parquet(ART_DIR / "tfm3_features/tfm3_air_features.parquet")
    tfm3_orig = pl.read_parquet(ART_DIR / "tfm3_features/tfm3_orig_features.parquet")
    tfm3_dest = pl.read_parquet(ART_DIR / "tfm3_features/tfm3_dest_features.parquet")

    pre_counts_orig = df_all.filter(pl.col("FL_DATE") <= date(2021, 5, 31)).group_by("ORIGIN").len().sort("len", descending=True)
    TOP24_ORIG = pre_counts_orig.head(24)["ORIGIN"].to_list()
    pre_counts_dest = df_all.filter(pl.col("FL_DATE") <= date(2021, 5, 31)).group_by("DEST").len().sort("len", descending=True)
    TOP24_DEST = pre_counts_dest.head(24)["DEST"].to_list()

    log("Building F0, F1 (Schedule Physics & Congestion), F2 (Fourier/VonMises/Holidays)...")
    orig_hour_sched = sched_all.group_by(["ORIGIN", "FL_DATE", "dep_hour"]).agg(pl.col("n_sched_flights").sum().alias("orig_sched_hour"))
    dest_hour_sched = sched_all.group_by(["DEST", "FL_DATE", "arr_hour"]).agg(pl.col("n_sched_flights").sum().alias("dest_sched_arr_hour"))
    orig_day_sched = sched_all.group_by(["ORIGIN", "FL_DATE"]).agg(pl.col("n_sched_flights").sum().alias("orig_sched_day"))
    dest_day_sched = sched_all.group_by(["DEST", "FL_DATE"]).agg(pl.col("n_sched_flights").sum().alias("dest_sched_day"))
    air_day_sched = sched_all.group_by(["AIRLINE_CODE", "FL_DATE"]).agg(pl.col("n_sched_flights").sum().alias("air_sched_day"))
    route_day_sched = sched_all.group_by(["ORIGIN", "DEST", "FL_DATE"]).agg(pl.col("n_sched_flights").sum().alias("route_sched_day"))

    orig_cum_hour = (
        orig_hour_sched.sort(["ORIGIN", "FL_DATE", "dep_hour"])
        .with_columns(pl.col("orig_sched_hour").cum_sum().over(["ORIGIN", "FL_DATE"]).alias("orig_cum_day_flights"))
        .select(["ORIGIN", "FL_DATE", "dep_hour", "orig_sched_hour", "orig_cum_day_flights"])
    )

    df_feat = df_all.with_columns([
        (pl.col("CRS_DEP_TIME") // 100).clip(0, 23).cast(pl.Int8).alias("dep_hour"),
        (pl.col("CRS_ARR_TIME") // 100).clip(0, 23).cast(pl.Int8).alias("arr_hour"),
        pl.col("FL_DATE").dt.weekday().cast(pl.Int8).alias("dow"),
        pl.col("FL_DATE").dt.month().cast(pl.Int8).alias("month"),
        (pl.col("FL_DATE") - TRAIN_START).dt.total_days().cast(pl.Int32).alias("_day_idx"),
        ((pl.col("CRS_DEP_TIME") // 100) * 60 + (pl.col("CRS_DEP_TIME") % 100)).cast(pl.Int16).alias("dep_min_of_day"),
        ((pl.col("CRS_ARR_TIME") // 100) * 60 + (pl.col("CRS_ARR_TIME") % 100)).cast(pl.Int16).alias("arr_min_of_day"),
        (pl.col("DEST_TZ") - pl.col("ORIGIN_TZ")).cast(pl.Int8).alias("tz_diff"),
        pl.concat_str(["ORIGIN", "DEST"], separator="_").alias("ROUTE"),
        pl.when(pl.col("ORIGIN").is_in(TOP24_ORIG)).then(pl.col("ORIGIN")).otherwise(pl.lit("REST_US")).alias("ORIGIN_GRP"),
        pl.when(pl.col("DEST").is_in(TOP24_DEST)).then(pl.col("DEST")).otherwise(pl.lit("REST_US")).alias("DEST_GRP"),
    ]).with_columns([
        pl.concat_str(["ORIGIN", pl.col("dep_hour").cast(pl.String)], separator="_").alias("ORIGIN_HOUR"),
        pl.concat_str(["DEST", pl.col("arr_hour").cast(pl.String)], separator="_").alias("DEST_HOUR"),
        pl.concat_str(["AIRLINE_CODE", pl.col("dep_hour").cast(pl.String)], separator="_").alias("AIRLINE_HOUR"),
        pl.concat_str(["AIRLINE_CODE", "ORIGIN"], separator="_").alias("AIRLINE_ORIGIN"),
        pl.concat_str(["AIRLINE_CODE", pl.col("FL_NUMBER").cast(pl.String)], separator="_").alias("AIRLINE_FLNUM"),
    ])

    df_feat = (
        df_feat
        .join(orig_cum_hour, on=["ORIGIN", "FL_DATE", "dep_hour"], how="left")
        .join(dest_hour_sched, on=["DEST", "FL_DATE", "arr_hour"], how="left")
        .join(orig_day_sched, on=["ORIGIN", "FL_DATE"], how="left")
        .join(dest_day_sched, on=["DEST", "FL_DATE"], how="left")
        .join(air_day_sched, on=["AIRLINE_CODE", "FL_DATE"], how="left")
        .join(route_day_sched, on=["ORIGIN", "DEST", "FL_DATE"], how="left")
        .with_columns([
            (pl.col("orig_cum_day_flights") / pl.col("orig_sched_day").clip(1)).cast(pl.Float32).alias("orig_cum_day_frac"),
        ])
    )

    # F2 Fourier + VonMises + Split US Holidays
    t_h = pl.col("dep_min_of_day").cast(pl.Float64) / 1440.0
    t_w = (pl.col("dow").cast(pl.Float64) - 1.0) / 7.0
    t_y = pl.col("_day_idx").cast(pl.Float64) / 365.24
    m_c = pl.col("FL_DATE").dt.month()
    d_c = pl.col("FL_DATE").dt.day()
    df_feat = df_feat.with_columns([
        (2 * np.pi * 1 * t_h).sin().cast(pl.Float32).alias("f_hour_sin1"),
        (2 * np.pi * 2 * t_h).cos().cast(pl.Float32).alias("f_hour_cos2"),
        (2 * np.pi * 3 * t_h).sin().cast(pl.Float32).alias("f_hour_sin3"),
        (2 * np.pi * 1 * t_w).sin().cast(pl.Float32).alias("f_dow_sin1"),
        (2 * np.pi * 3 * t_y).sin().cast(pl.Float32).alias("f_year_sin3"),
        (2 * np.pi * 3 * t_y).cos().cast(pl.Float32).alias("f_year_cos3"),
        ((3.0 * (2 * np.pi * (t_y - 0.54)).cos()).exp() / np.exp(3.0)).cast(pl.Float32).alias("vonmises_summer_peak"),
        (((m_c == 12) & (d_c >= 20)) | ((m_c == 1) & (d_c <= 3))).cast(pl.Int8).alias("in_xmas_ny"),
        (((m_c == 5) & (d_c >= 25)) | ((m_c == 9) & (d_c <= 7))).cast(pl.Int8).alias("in_memorial_labor"),
    ]).with_columns([
        (pl.col("f_hour_sin1") * pl.col("f_dow_sin1")).cast(pl.Float32).alias("f_hour1_x_dow_sin1"),
    ])

    # 2. Causal D-1 Rolling, FracDiff, Haar Wavelets (strictly reveal_date <= FL_DATE)
    log("Building F3 (Causal D-1 Rolling/EWMA) & F4 (FracDiff + Haar Wavelets)...")
    all_dates_df = pl.DataFrame({"FL_DATE": pl.date_range(TRAIN_START, HOLDOUT_END, "1d", eager=True)})
    df_rev = df_all.with_columns([
        pl.when(pl.col("_meta_crosses_midnight"))
        .then(pl.col("FL_DATE") + pl.duration(days=2))
        .otherwise(pl.col("FL_DATE") + pl.duration(days=1))
        .alias("reveal_date"),
        pl.col("_meta_arr_delay").clip(-35.0, 190.0).alias("_delay_win"),
    ])

    def build_entity_ts(group_cols: list[str], prefix: str, add_adv: bool = False, prior: float = 0.183, m_smooth: float = 20.0) -> pl.DataFrame:
        daily = (
            df_rev.group_by(group_cols + ["reveal_date"])
            .agg([
                pl.len().cast(pl.Float32).alias("_n"),
                pl.col("_meta_target").sum().cast(pl.Float32).alias("_s"),
                pl.col("_delay_win").quantile(0.90).cast(pl.Float32).alias("_dp90"),
            ])
            .rename({"reveal_date": "FL_DATE"})
        )
        ents = df_all.select(group_cols).unique()
        grid = ents.join(all_dates_df, how="cross").join(daily, on=group_cols + ["FL_DATE"], how="left")
        grid = grid.with_columns([
            pl.col("_n").fill_null(0.0),
            pl.col("_s").fill_null(0.0),
            pl.col("_dp90").fill_null(0.0),
        ]).sort(group_cols + ["FL_DATE"])

        grid = grid.with_columns([
            ((pl.col("_s") + m_smooth * prior) / (pl.col("_n") + m_smooth)).cast(pl.Float32).alias(f"{prefix}_lag1_dr"),
        ])
        grid = grid.with_columns([
            pl.col(f"{prefix}_lag1_dr").shift(1).over(group_cols).fill_null(prior).alias(f"{prefix}_lag2_dr"),
            pl.col(f"{prefix}_lag1_dr").shift(6).over(group_cols).fill_null(prior).alias(f"{prefix}_lag7_dr"),
            ((pl.col("_s").rolling_sum(3, min_samples=1).over(group_cols) + m_smooth * prior) / (pl.col("_n").rolling_sum(3, min_samples=1).over(group_cols) + m_smooth)).cast(pl.Float32).alias(f"{prefix}_roll3_dr"),
            ((pl.col("_s").rolling_sum(7, min_samples=1).over(group_cols) + m_smooth * prior) / (pl.col("_n").rolling_sum(7, min_samples=1).over(group_cols) + m_smooth)).cast(pl.Float32).alias(f"{prefix}_roll7_dr"),
            ((pl.col("_s").rolling_sum(14, min_samples=1).over(group_cols) + m_smooth * prior) / (pl.col("_n").rolling_sum(14, min_samples=1).over(group_cols) + m_smooth)).cast(pl.Float32).alias(f"{prefix}_roll14_dr"),
            ((pl.col("_s").rolling_sum(30, min_samples=1).over(group_cols) + m_smooth * prior) / (pl.col("_n").rolling_sum(30, min_samples=1).over(group_cols) + m_smooth)).cast(pl.Float32).alias(f"{prefix}_roll30_dr"),
            pl.col(f"{prefix}_lag1_dr").ewm_mean(alpha=0.30, adjust=False).over(group_cols).cast(pl.Float32).alias(f"{prefix}_ewma03_dr"),
            pl.col(f"{prefix}_lag1_dr").rolling_std(7, min_samples=2).over(group_cols).fill_null(0.0).cast(pl.Float32).alias(f"{prefix}_roll7_std_dr"),
            (
                (
                    pl.col(f"{prefix}_lag1_dr").shift(6).over(group_cols).fill_null(prior)
                    + pl.col(f"{prefix}_lag1_dr").shift(13).over(group_cols).fill_null(prior)
                    + pl.col(f"{prefix}_lag1_dr").shift(20).over(group_cols).fill_null(prior)
                    + pl.col(f"{prefix}_lag1_dr").shift(27).over(group_cols).fill_null(prior)
                ) / 4.0
            ).cast(pl.Float32).alias(f"{prefix}_same_dow4w_dr"),
            pl.col("_dp90").rolling_mean(14, min_samples=1).over(group_cols).cast(pl.Float32).alias(f"{prefix}_roll14_delay_p90"),
        ]).with_columns([
            (pl.col(f"{prefix}_roll7_dr") - pl.col(f"{prefix}_roll30_dr")).cast(pl.Float32).alias(f"{prefix}_mom_7_30"),
        ])

        keep = group_cols + ["FL_DATE"] + [c for c in grid.columns if c.startswith(f"{prefix}_")]
        if add_adv:
            pdf = grid.select(keep).to_pandas()
            gkey = group_cols[0]
            ffd = np.zeros(len(pdf), dtype=np.float32)
            w2 = np.zeros(len(pdf), dtype=np.float32)
            w4 = np.zeros(len(pdf), dtype=np.float32)
            wrat = np.ones(len(pdf), dtype=np.float32)
            for _, grp in pdf.groupby(gkey, sort=False):
                idx = grp.index.values
                arr = grp[f"{prefix}_lag1_dr"].values
                ffd[idx] = np.nan_to_num(apply_causal_ffd(arr), nan=0.0)
                e2, e4, _, wr = apply_causal_haar_wavelets(arr)
                w2[idx], w4[idx], wrat[idx] = e2, e4, wr
            pdf[f"{prefix}_fracdiff"] = ffd
            pdf[f"{prefix}_haar_e2"] = w2
            pdf[f"{prefix}_haar_e4"] = w4
            pdf[f"{prefix}_haar_fast_slow"] = wrat
            return pl.from_pandas(pdf).with_columns(pl.col("FL_DATE").cast(pl.Date))
        return grid.select(keep)

    orig_ts = build_entity_ts(["ORIGIN"], "orig", add_adv=True)
    dest_ts = build_entity_ts(["DEST"], "dest", add_adv=False)
    air_ts = build_entity_ts(["AIRLINE_CODE"], "air", add_adv=True)

    # Extend TimesFM 3.0 parquets to Holdout if needed
    tfm3_air, src_air = extend_tfm3_with_causal_surrogate(
        tfm3_air, air_ts, "AIRLINE_CODE", "AIRLINE_CODE", "air",
        ["tfm3_air_q50", "tfm3_air_q20", "tfm3_air_q80", "tfm3_air_q90", "tfm3_air_iqr"], None
    )
    tfm3_orig, src_orig = extend_tfm3_with_causal_surrogate(
        tfm3_orig, orig_ts, "ORIGIN_GRP", "ORIGIN", "orig",
        ["tfm3_orig_q50", "tfm3_orig_q80", "tfm3_orig_q90", "tfm3_orig_iqr"], TOP24_ORIG
    )
    tfm3_dest, src_dest = extend_tfm3_with_causal_surrogate(
        tfm3_dest, dest_ts, "DEST_GRP", "DEST", "dest",
        ["tfm3_dest_q50", "tfm3_dest_q80", "tfm3_dest_iqr"], TOP24_DEST
    )
    tfm3_source = src_air

    def build_pair_rolling(group_cols: list[str], prefix: str) -> pl.DataFrame:
        daily = (
            df_rev.group_by(group_cols + ["reveal_date"])
            .agg([pl.len().cast(pl.Float32).alias("_n"), pl.col("_meta_target").sum().cast(pl.Float32).alias("_s")])
            .rename({"reveal_date": "FL_DATE"})
            .with_columns(pl.col("FL_DATE").cast(pl.Datetime))
            .sort(group_cols + ["FL_DATE"])
        )
        r7 = daily.rolling(index_column="FL_DATE", period="7d", group_by=group_cols).agg([pl.col("_s").sum().alias("_s7"), pl.col("_n").sum().alias("_n7")])
        r30 = daily.rolling(index_column="FL_DATE", period="30d", group_by=group_cols).agg([pl.col("_s").sum().alias("_s30"), pl.col("_n").sum().alias("_n30")])
        return r7.join(r30, on=group_cols + ["FL_DATE"], how="left").with_columns([
            pl.col("FL_DATE").cast(pl.Date),
            ((pl.col("_s7") + 15.0 * 0.183) / (pl.col("_n7") + 15.0)).cast(pl.Float32).alias(f"{prefix}_roll7_dr"),
            ((pl.col("_s30") + 15.0 * 0.183) / (pl.col("_n30") + 15.0)).cast(pl.Float32).alias(f"{prefix}_roll30_dr"),
        ]).select(group_cols + ["FL_DATE", f"{prefix}_roll7_dr", f"{prefix}_roll30_dr"])

    route_ts = build_pair_rolling(["ORIGIN", "DEST"], "route")
    ao_ts = build_pair_rolling(["AIRLINE_CODE", "ORIGIN"], "ao")

    us_rev = df_rev.group_by("reveal_date").agg([pl.len().cast(pl.Float32).alias("_n"), pl.col("_meta_target").sum().cast(pl.Float32).alias("_s")]).rename({"reveal_date": "FL_DATE"})
    sched_rev = sched_all.with_columns((pl.col("FL_DATE") + pl.duration(days=1)).alias("reveal_date")).group_by("reveal_date").agg([pl.col("n_sched_flights").sum().cast(pl.Float32).alias("_ns"), pl.col("_meta_n_cancelled").sum().cast(pl.Float32).alias("_nc")]).rename({"reveal_date": "FL_DATE"})
    us_grid = all_dates_df.join(us_rev, on="FL_DATE", how="left").join(sched_rev, on="FL_DATE", how="left").fill_null(0.0).sort("FL_DATE")
    us_grid = us_grid.with_columns([
        (pl.col("_s") / pl.col("_n").clip(1.0)).cast(pl.Float32).alias("us_lag1_dr"),
        (pl.col("_nc") / pl.col("_ns").clip(1.0)).cast(pl.Float32).alias("us_lag1_cancel"),
    ]).with_columns([
        pl.col("us_lag1_dr").rolling_mean(7, min_samples=1).cast(pl.Float32).alias("us_roll7_dr"),
        pl.col("us_lag1_cancel").rolling_mean(7, min_samples=1).cast(pl.Float32).alias("us_roll7_cancel"),
    ])
    us_pd = us_grid.to_pandas()
    us_pd["us_fracdiff"] = np.nan_to_num(apply_causal_ffd(us_pd["us_lag1_dr"].values), nan=0.0)
    ue2, ue4, _, _ = apply_causal_haar_wavelets(us_pd["us_lag1_dr"].values)
    us_pd["us_haar_e2"], us_pd["us_haar_e4"] = ue2, ue4
    us_ts = pl.from_pandas(us_pd).with_columns(pl.col("FL_DATE").cast(pl.Date)).select([
        "FL_DATE", "us_lag1_dr", "us_roll7_dr", "us_roll7_cancel", "us_fracdiff", "us_haar_e2", "us_haar_e4"
    ])

    def build_cancel_ts(col: str, pref: str) -> pl.DataFrame:
        c_daily = (
            sched_all.with_columns((pl.col("FL_DATE") + pl.duration(days=1)).alias("reveal_date"))
            .group_by([col, "reveal_date"])
            .agg([pl.col("n_sched_flights").sum().cast(pl.Float32).alias("_ns"), pl.col("_meta_n_cancelled").sum().cast(pl.Float32).alias("_nc")])
            .rename({"reveal_date": "FL_DATE"})
        )
        ents = df_all.select(col).unique()
        g = ents.join(all_dates_df, how="cross").join(c_daily, on=[col, "FL_DATE"], how="left").fill_null(0.0).sort([col, "FL_DATE"])
        return g.with_columns([
            ((pl.col("_nc") + 0.5) / (pl.col("_ns") + 25.0)).cast(pl.Float32).alias(f"{pref}_lag1_cancel"),
            ((pl.col("_nc").rolling_sum(7, min_samples=1).over(col) + 0.5) / (pl.col("_ns").rolling_sum(7, min_samples=1).over(col) + 25.0)).cast(pl.Float32).alias(f"{pref}_roll7_cancel"),
        ]).select([col, "FL_DATE", f"{pref}_lag1_cancel", f"{pref}_roll7_cancel"])

    orig_can = build_cancel_ts("ORIGIN", "orig")
    air_can = build_cancel_ts("AIRLINE_CODE", "air")

    df_feat = (
        df_feat
        .join(orig_ts, on=["ORIGIN", "FL_DATE"], how="left")
        .join(dest_ts, on=["DEST", "FL_DATE"], how="left")
        .join(air_ts, on=["AIRLINE_CODE", "FL_DATE"], how="left")
        .join(orig_can, on=["ORIGIN", "FL_DATE"], how="left")
        .join(air_can, on=["AIRLINE_CODE", "FL_DATE"], how="left")
        .join(us_ts, on="FL_DATE", how="left")
        .join(tfm3_air, on=["FL_DATE", "AIRLINE_CODE"], how="left")
        .join(tfm3_orig, on=["FL_DATE", "ORIGIN_GRP"], how="left")
        .join(tfm3_dest, on=["FL_DATE", "DEST_GRP"], how="left")
        .with_columns([
            (pl.col("tfm3_air_q50") - pl.col("air_roll7_dr")).cast(pl.Float32).alias("tfm3_air_vs_roll7"),
            (pl.col("tfm3_orig_q50") - pl.col("orig_roll7_dr")).cast(pl.Float32).alias("tfm3_orig_vs_roll7"),
            (pl.col("tfm3_dest_q50") - pl.col("dest_roll7_dr")).cast(pl.Float32).alias("tfm3_dest_vs_roll7"),
        ])
    )

    df_feat = df_feat.sort(["ORIGIN", "DEST", "FL_DATE"]).join_asof(route_ts.sort(["ORIGIN", "DEST", "FL_DATE"]), on="FL_DATE", by=["ORIGIN", "DEST"], strategy="backward")
    df_feat = df_feat.sort(["AIRLINE_CODE", "ORIGIN", "FL_DATE"]).join_asof(ao_ts.sort(["AIRLINE_CODE", "ORIGIN", "FL_DATE"]), on="FL_DATE", by=["AIRLINE_CODE", "ORIGIN"], strategy="backward")
    df_feat = df_feat.with_columns([
        pl.col("route_roll7_dr").fill_null(0.183),
        pl.col("route_roll30_dr").fill_null(0.183),
        pl.col("ao_roll7_dr").fill_null(0.183),
        pl.col("ao_roll30_dr").fill_null(0.183),
    ]).sort(["FL_DATE", "CRS_DEP_TIME", "AIRLINE_CODE", "FL_NUMBER"])

    del df_all, sched_all, df_rev, orig_ts, dest_ts, air_ts, route_ts, ao_ts, orig_can, air_can
    del orig_cum_hour, orig_hour_sched, dest_hour_sched, orig_day_sched, dest_day_sched, air_day_sched, route_day_sched
    del tfm3_air, tfm3_orig, tfm3_dest
    gc.collect()

    # 3. Split Train (<= 2023-05-31) vs Holdout (2023-06-15 .. 2023-08-31)
    log("Splitting Train (<= 2023-05-31) vs Holdout (2023-06-15..2023-08-31) & fitting train-only transforms...")
    tr_pl = df_feat.filter((pl.col("FL_DATE") >= TRAIN_START) & (pl.col("FL_DATE") <= TRAIN_END))
    ho_pl = df_feat.filter((pl.col("FL_DATE") >= HOLDOUT_START) & (pl.col("FL_DATE") <= HOLDOUT_END))
    del df_feat
    gc.collect()

    # H2c Storm weights strictly on train
    daily_tr = tr_pl.group_by("FL_DATE").agg(pl.col("_meta_target").mean().alias("dr")).sort("FL_DATE").to_pandas()
    daily_tr["FL_DATE"] = pd.to_datetime(daily_tr["FL_DATE"])
    s_tr = daily_tr.set_index("FL_DATE")["dr"].asfreq("D").ffill()
    res_tr = MSTL(s_tr, periods=[7], stl_kwargs={"robust": True}).fit().resid
    med_r = np.median(res_tr)
    mad_r = np.median(np.abs(res_tr - med_r)) * 1.4826 + 1e-9
    ao_list = list(res_tr[np.abs((res_tr - med_r) / mad_r) > 3.5].index.date)
    log(f"  H2c MSTL AO storm days in train_final: {len(ao_list)} days downweighted to w=0.3")
    tr_pl = tr_pl.with_columns(
        pl.when(pl.col("FL_DATE").is_in(ao_list)).then(pl.lit(0.3, dtype=pl.Float32)).otherwise(pl.lit(1.0, dtype=pl.Float32)).alias("_meta_sw")
    )

    # Schedule padding & dest_hour_load_ratio fitted strictly on train
    med_route = tr_pl.group_by(["ORIGIN", "DEST"]).agg([pl.col("CRS_ELAPSED_TIME").median().alias("rt_med_el")])
    glob_med_el = float(tr_pl["CRS_ELAPSED_TIME"].median())
    dest_cap = tr_pl.select(["DEST", "FL_DATE", "arr_hour", "dest_sched_arr_hour"]).unique().group_by("DEST").agg(pl.col("dest_sched_arr_hour").mean().alias("dest_hr_base"))

    def apply_sched(dpl: pl.DataFrame) -> pl.DataFrame:
        return (
            dpl.join(med_route, on=["ORIGIN", "DEST"], how="left")
            .join(dest_cap, on="DEST", how="left")
            .with_columns([
                pl.col("CRS_ELAPSED_TIME").fill_null(pl.col("rt_med_el")).fill_null(glob_med_el),
                pl.col("rt_med_el").fill_null(glob_med_el),
            ])
            .with_columns([
                (pl.col("CRS_ELAPSED_TIME") - pl.col("rt_med_el")).cast(pl.Float32).alias("sched_pad_min"),
                (pl.col("dest_sched_arr_hour") / pl.col("dest_hr_base").fill_null(1.0).clip(0.5)).cast(pl.Float32).alias("dest_hour_load_ratio"),
            ])
            .drop(["rt_med_el", "dest_hr_base"])
        )

    tr_pl = apply_sched(tr_pl)
    ho_pl = apply_sched(ho_pl)

    # EGARCH volatility fitted on train, filtered causally to Holdout
    egarch_df = pl.from_pandas(fit_egarch_and_filter(us_ts.to_pandas(), TRAIN_END, HOLDOUT_END)).with_columns(pl.col("FL_DATE").cast(pl.Date))
    tr_pl = tr_pl.join(egarch_df, on="FL_DATE", how="left")
    ho_pl = ho_pl.join(egarch_df, on="FL_DATE", how="left")
    del us_ts
    gc.collect()

    # Train-only spectral entropy passports
    orig_daily_tr = tr_pl.group_by(["ORIGIN", "FL_DATE"]).agg(pl.col("_meta_target").mean().alias("dr")).sort(["ORIGIN", "FL_DATE"]).to_pandas()
    pass_orig_pl = pl.DataFrame(
        [(o, spec_entropy(g["dr"].values)) for o, g in orig_daily_tr.groupby("ORIGIN")],
        schema=["ORIGIN", "orig_spec_entropy"], orient="row",
    ).with_columns(pl.col("orig_spec_entropy").cast(pl.Float32))

    air_daily_tr = tr_pl.group_by(["AIRLINE_CODE", "FL_DATE"]).agg(pl.col("_meta_target").mean().alias("dr")).sort(["AIRLINE_CODE", "FL_DATE"]).to_pandas()
    pass_air_pl = pl.DataFrame(
        [(a, spec_entropy(g["dr"].values)) for a, g in air_daily_tr.groupby("AIRLINE_CODE")],
        schema=["AIRLINE_CODE", "air_spec_entropy"], orient="row",
    ).with_columns(pl.col("air_spec_entropy").cast(pl.Float32))

    tr_pl = tr_pl.join(pass_orig_pl, on="ORIGIN", how="left").join(pass_air_pl, on="AIRLINE_CODE", how="left").with_columns([
        pl.col("orig_spec_entropy").fill_null(0.9), pl.col("air_spec_entropy").fill_null(0.9)
    ])
    ho_pl = ho_pl.join(pass_orig_pl, on="ORIGIN", how="left").join(pass_air_pl, on="AIRLINE_CODE", how="left").with_columns([
        pl.col("orig_spec_entropy").fill_null(0.9), pl.col("air_spec_entropy").fill_null(0.9)
    ])

    # Keep only needed columns before converting to pandas to stay RAM-safe
    meta_cols = [
        "FL_DATE", "FL_NUMBER", "CRS_ELAPSED_TIME", "month", "orig_sched_hour",
        "orig_roll7_dr", "air_roll7_dr", "dest_roll7_dr",
        "tfm3_dest_q50", "tfm3_orig_iqr", "_meta_target", "_meta_arr_delay",
    ]
    te_raw_cols = ["ORIGIN_HOUR", "DEST_HOUR", "AIRLINE_HOUR", "AIRLINE_ORIGIN", "ROUTE", "AIRLINE_FLNUM"]
    keep_tr = list(dict.fromkeys([c for c in WIN_FEATURES if not c.startswith("te_") and not c.startswith("aux_")] + meta_cols + te_raw_cols + ["_meta_sw"]))
    keep_ho = list(dict.fromkeys([c for c in WIN_FEATURES if not c.startswith("te_") and not c.startswith("aux_")] + meta_cols + te_raw_cols))

    tr = tr_pl.select(keep_tr).to_pandas()
    ho = ho_pl.select(keep_ho).to_pandas()
    del tr_pl, ho_pl
    gc.collect()
    log(f"Materialized train_final={len(tr):,} rows, holdout_test={len(ho):,} rows (pos_rate={ho['_meta_target'].mean():.4f})")

    # 5-fold OOF Smoothed Target Encoding (F5)
    log("Computing 5-fold OOF Target Encoding (F5)...")
    prior = float(tr["_meta_target"].mean())
    m_te = 50.0
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_tr_all = tr["_meta_target"].values
    for col in te_raw_cols:
        oof_te = np.full(len(tr), prior, dtype=np.float32)
        vals = tr[col].values
        for i_in, i_out in kf.split(tr):
            s_in = pd.DataFrame({"k": vals[i_in], "y": y_tr_all[i_in]}).groupby("k")["y"].agg(["count", "sum"])
            enc = (s_in["sum"] + m_te * prior) / (s_in["count"] + m_te)
            oof_te[i_out] = pd.Series(vals[i_out]).map(enc).fillna(prior).values.astype(np.float32)
        tr[f"te_{col}"] = oof_te
        s_full = pd.DataFrame({"k": vals, "y": y_tr_all}).groupby("k")["y"].agg(["count", "sum"])
        enc_full = (s_full["sum"] + m_te * prior) / (s_full["count"] + m_te)
        ho[f"te_{col}"] = ho[col].map(enc_full).fillna(prior).values.astype(np.float32)
    tr.drop(columns=te_raw_cols, inplace=True)
    ho.drop(columns=te_raw_cols, inplace=True)

    # Auxiliary Huber & q82 OOF Regressors (F6_aux)
    log("Computing 5-fold OOF Auxiliary Regressors (aux_delay_huber, aux_delay_q82)...")
    aux_base_cols = [
        "dep_hour", "dow", "month", "DISTANCE", "CRS_ELAPSED_TIME", "tz_diff", "sched_pad_min",
        "orig_sched_hour", "dest_sched_arr_hour", "orig_roll7_dr", "dest_roll7_dr", "air_roll7_dr",
        "te_ORIGIN_HOUR", "te_AIRLINE_HOUR", "te_ROUTE",
    ]
    y_delay_tr = np.clip(tr["_meta_arr_delay"].values, -40.0, 180.0).astype(np.float32)
    oof_huber = np.zeros(len(tr), dtype=np.float32)
    oof_q82 = np.zeros(len(tr), dtype=np.float32)
    ho_huber = np.zeros(len(ho), dtype=np.float32)
    ho_q82 = np.zeros(len(ho), dtype=np.float32)
    X_aux_tr = tr[aux_base_cols].astype(np.float32).values
    X_aux_ho = ho[aux_base_cols].astype(np.float32).values
    for fold_k, (i_in, i_out) in enumerate(kf.split(tr)):
        mh = xgb.XGBRegressor(objective="reg:pseudohubererror", huber_slope=15.0, n_estimators=220, learning_rate=0.06, max_depth=6, tree_method="hist", n_jobs=-1, verbosity=0, random_state=42 + fold_k)
        mh.fit(X_aux_tr[i_in], y_delay_tr[i_in], verbose=False)
        oof_huber[i_out] = mh.predict(X_aux_tr[i_out])
        ho_huber += mh.predict(X_aux_ho) / 5.0

        mq = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.82, n_estimators=220, learning_rate=0.06, max_depth=6, tree_method="hist", n_jobs=-1, verbosity=0, random_state=42 + fold_k)
        mq.fit(X_aux_tr[i_in], y_delay_tr[i_in], verbose=False)
        oof_q82[i_out] = mq.predict(X_aux_tr[i_out])
        ho_q82 += mq.predict(X_aux_ho) / 5.0
        log(f"  Aux fold {fold_k + 1}/5 done")
    tr["aux_delay_huber"], ho["aux_delay_huber"] = oof_huber, ho_huber
    tr["aux_delay_q82"], ho["aux_delay_q82"] = oof_q82, ho_q82
    del X_aux_tr, X_aux_ho, oof_huber, oof_q82
    gc.collect()

    # Save 5,000-row stratified train background sample for teammate's LIME & Drift analysis
    rng = np.random.RandomState(42)
    bg_idx = rng.choice(len(tr), size=min(5000, len(tr)), replace=False)
    bg_cols = list(dict.fromkeys(["FL_DATE", "_meta_target", "_meta_arr_delay"] + WIN_FEATURES))
    tr.iloc[bg_idx][bg_cols].to_parquet(MODEL_DIR / "train_background_sample.parquet", index=False)
    log("Saved models/train_background_sample.parquet (5,000 rows)")

    # Prepare consistent categorical types & numeric medians
    cat_levels = {}
    for c in CAT_COLS:
        levels = sorted(tr[c].astype(str).unique().tolist())
        cat_levels[c] = levels
        ctype = pd.CategoricalDtype(categories=levels)
        tr[c] = tr[c].astype(str).astype(ctype)
        ho[c] = ho[c].astype(str).astype(ctype)

    num_medians = tr[NUM_COLS].median().to_dict()
    y_tr = tr["_meta_target"].values.astype(np.int8)
    sw_tr = tr["_meta_sw"].values.astype(np.float32)
    y_ho = ho["_meta_target"].values.astype(np.int8)
    fl_tr = pd.to_datetime(tr["FL_DATE"])

    es_cut = pd.Timestamp(TRAIN_END - timedelta(days=21))
    gap_cut = pd.Timestamp(TRAIN_END - timedelta(days=28))
    m_itr = (fl_tr <= gap_cut).values
    m_ies = (fl_tr >= es_cut).values

    holdout_preds = {}
    holdout_metrics = {}

    # 4. Baselines on Holdout (B0_LogReg_Raw & B1_LGBM_Raw on 8 raw features)
    log("Training Baselines (B0_LogReg_Raw, B1_LGBM_Raw) on 8 raw pre-departure features...")
    RAW_CATS = ["AIRLINE_CODE", "ORIGIN", "DEST"]
    RAW_NUMS = ["dep_hour", "dow", "month", "DISTANCE", "CRS_ELAPSED_TIME"]
    tr_sub_lr = tr.iloc[-1200000:]
    X_b0_tr = tr_sub_lr[RAW_CATS + RAW_NUMS].copy()
    X_b0_ho = ho[RAW_CATS + RAW_NUMS].copy()
    for c in RAW_CATS:
        X_b0_tr[c], X_b0_ho[c] = X_b0_tr[c].astype(str), X_b0_ho[c].astype(str)
    b0_med = X_b0_tr[RAW_NUMS].median()
    X_b0_tr[RAW_NUMS], X_b0_ho[RAW_NUMS] = X_b0_tr[RAW_NUMS].fillna(b0_med), X_b0_ho[RAW_NUMS].fillna(b0_med)
    pipe_b0 = Pipeline([
        ("pre", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), RAW_CATS), ("num", StandardScaler(), RAW_NUMS)])),
        ("clf", LogisticRegression(C=0.1, max_iter=200, solver="lbfgs")),
    ])
    pipe_b0.fit(X_b0_tr, tr_sub_lr["_meta_target"].values)
    th_b0 = best_thresh(tr_sub_lr["_meta_target"].values[-200000:], pipe_b0.predict_proba(X_b0_tr.iloc[-200000:])[:, 1])
    p_b0 = pipe_b0.predict_proba(X_b0_ho)[:, 1]
    holdout_preds["p_b0_logreg_raw"] = p_b0
    holdout_metrics["B0_LogReg_Raw"] = eval_metrics(y_ho, p_b0, th_b0)
    log(f"  [B0_LogReg_Raw] Holdout PR-AUC={holdout_metrics['B0_LogReg_Raw']['pr_auc']:.4f} | ROC={holdout_metrics['B0_LogReg_Raw']['roc_auc']:.4f}")
    del X_b0_tr, X_b0_ho, pipe_b0

    m_b1 = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, verbosity=-1, random_state=42)
    m_b1.fit(tr[RAW_CATS + RAW_NUMS], y_tr, categorical_feature=RAW_CATS)
    th_b1 = best_thresh(y_tr[-200000:], m_b1.predict_proba(tr[RAW_CATS + RAW_NUMS].iloc[-200000:])[:, 1])
    p_b1 = m_b1.predict_proba(ho[RAW_CATS + RAW_NUMS])[:, 1]
    holdout_preds["p_b1_lgbm_raw"] = p_b1
    holdout_metrics["B1_LGBM_Raw"] = eval_metrics(y_ho, p_b1, th_b1)
    log(f"  [B1_LGBM_Raw]   Holdout PR-AUC={holdout_metrics['B1_LGBM_Raw']['pr_auc']:.4f} | ROC={holdout_metrics['B1_LGBM_Raw']['roc_auc']:.4f}")
    del m_b1
    gc.collect()

    # 5. Model 1: LogReg_L2_Selected (C=0.01) — key linear reference for SHAP/LIME comparison
    log("Training Model 1/7: LogReg_L2_Selected (C=0.01)...")
    X_lr_tr = tr_sub_lr[CAT_COLS + NUM_COLS].copy()
    X_lr_ho = ho[CAT_COLS + NUM_COLS].copy()
    for c in CAT_COLS:
        X_lr_tr[c], X_lr_ho[c] = X_lr_tr[c].astype(str), X_lr_ho[c].astype(str)
    lr_med = X_lr_tr[NUM_COLS].median()
    X_lr_tr[NUM_COLS], X_lr_ho[NUM_COLS] = X_lr_tr[NUM_COLS].fillna(lr_med), X_lr_ho[NUM_COLS].fillna(lr_med)
    pipe_lr = Pipeline([
        ("pre", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT_COLS), ("num", StandardScaler(), NUM_COLS)])),
        ("clf", LogisticRegression(C=0.01, max_iter=250, solver="lbfgs")),
    ])
    pipe_lr.fit(X_lr_tr, tr_sub_lr["_meta_target"].values, clf__sample_weight=tr_sub_lr["_meta_sw"].values)
    th_lr = best_thresh(tr_sub_lr["_meta_target"].values[-200000:], pipe_lr.predict_proba(X_lr_tr.iloc[-200000:])[:, 1])
    p_lr = pipe_lr.predict_proba(X_lr_ho)[:, 1]
    joblib.dump({"pipeline": pipe_lr, "num_medians": lr_med.to_dict(), "cat_cols": CAT_COLS, "num_cols": NUM_COLS}, MODEL_DIR / "logreg_final.joblib")
    holdout_preds["p_logreg_selected"] = p_lr
    holdout_metrics["LogReg_L2_Selected"] = eval_metrics(y_ho, p_lr, th_lr)
    log(f"  [LogReg_L2_Selected] Holdout PR-AUC={holdout_metrics['LogReg_L2_Selected']['pr_auc']:.4f} | ROC={holdout_metrics['LogReg_L2_Selected']['roc_auc']:.4f}")
    del X_lr_tr, X_lr_ho, pipe_lr, tr_sub_lr
    gc.collect()

    # 6. Model 2: TimesFM 3.0 V3 Standalone Logistic Meta-Model
    log("Training Model 2/7: TFM3_V3_Standalone...")
    tr_post = tr[fl_tr >= pd.Timestamp(date(2021, 6, 1))]
    prior_p = float(tr_post["_meta_target"].mean())
    hd_grp = tr_post.groupby(["dep_hour", "dow"])["_meta_target"].agg(["count", "sum"]).reset_index()
    hd_grp["hd_prior"] = (hd_grp["sum"] + 20 * prior_p) / (hd_grp["count"] + 20)
    tr_p_m = tr_post[["dep_hour", "dow", "tfm3_air_q50", "tfm3_orig_q50", "tfm3_dest_q50", "tfm3_orig_iqr", "_meta_target"]].merge(hd_grp[["dep_hour", "dow", "hd_prior"]], on=["dep_hour", "dow"], how="left")
    ho_p_m = ho[["dep_hour", "dow", "tfm3_air_q50", "tfm3_orig_q50", "tfm3_dest_q50", "tfm3_orig_iqr"]].merge(hd_grp[["dep_hour", "dow", "hd_prior"]], on=["dep_hour", "dow"], how="left")
    tr_p_m["hd_prior"] = tr_p_m["hd_prior"].fillna(prior_p)
    ho_p_m["hd_prior"] = ho_p_m["hd_prior"].fillna(prior_p)
    X_tfm_tr = np.column_stack([
        logit(np.nan_to_num(tr_p_m["tfm3_air_q50"].values, nan=prior_p)),
        logit(np.nan_to_num(tr_p_m["tfm3_orig_q50"].values, nan=prior_p)),
        logit(np.nan_to_num(tr_p_m["tfm3_dest_q50"].values, nan=prior_p)),
        np.nan_to_num(tr_p_m["tfm3_orig_iqr"].values, nan=0.1),
        logit(tr_p_m["hd_prior"].values),
    ])
    X_tfm_ho = np.column_stack([
        logit(np.nan_to_num(ho_p_m["tfm3_air_q50"].values, nan=prior_p)),
        logit(np.nan_to_num(ho_p_m["tfm3_orig_q50"].values, nan=prior_p)),
        logit(np.nan_to_num(ho_p_m["tfm3_dest_q50"].values, nan=prior_p)),
        np.nan_to_num(ho_p_m["tfm3_orig_iqr"].values, nan=0.1),
        logit(ho_p_m["hd_prior"].values),
    ])
    lr_tfm = LogisticRegression(C=1.0, max_iter=200)
    lr_tfm.fit(X_tfm_tr, tr_p_m["_meta_target"].values)
    p_tfm = lr_tfm.predict_proba(X_tfm_ho)[:, 1]
    th_tfm = best_thresh(tr_p_m["_meta_target"].values[-200000:], lr_tfm.predict_proba(X_tfm_tr[-200000:])[:, 1])
    holdout_preds["p_tfm3_v3"] = p_tfm
    holdout_metrics["TFM3_V3_Standalone"] = eval_metrics(y_ho, p_tfm, th_tfm)
    log(f"  [TFM3_V3_Standalone] Holdout PR-AUC={holdout_metrics['TFM3_V3_Standalone']['pr_auc']:.4f} | ROC={holdout_metrics['TFM3_V3_Standalone']['roc_auc']:.4f}")
    del tr_post, tr_p_m, ho_p_m, X_tfm_tr, X_tfm_ho
    gc.collect()

    # 7. Model 3 & 4: LightGBM Default & Optuna Tuned
    X_tr_win = tr[WIN_FEATURES]
    X_ho_win = ho[WIN_FEATURES]

    def fit_lgbm_final(name: str, params: dict, save_path: Path):
        log(f"Training {name}...")
        m_es = lgb.LGBMClassifier(**dict(params, n_estimators=1500))
        m_es.fit(
            X_tr_win.loc[m_itr].iloc[-1000000:], y_tr[m_itr][-1000000:],
            sample_weight=sw_tr[m_itr][-1000000:],
            eval_set=[(X_tr_win.loc[m_ies], y_tr[m_ies])],
            categorical_feature=CAT_COLS,
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        best_n = max(200, int((m_es.best_iteration_ or 500) * 1.08))
        del m_es
        gc.collect()

        m_full = lgb.LGBMClassifier(**dict(params, n_estimators=best_n))
        m_full.fit(X_tr_win, y_tr, sample_weight=sw_tr, categorical_feature=CAT_COLS)
        m_full.booster_.save_model(str(save_path))
        th = best_thresh(y_tr[-200000:], m_full.predict_proba(X_tr_win.iloc[-200000:])[:, 1])
        p_ho = m_full.predict_proba(X_ho_win)[:, 1]
        met = eval_metrics(y_ho, p_ho, th)
        log(f"  [{name}] trees={best_n} | Holdout PR-AUC={met['pr_auc']:.4f} | ROC={met['roc_auc']:.4f}")
        del m_full
        gc.collect()
        return p_ho, met

    lgb_def_params = {"learning_rate": 0.05, "num_leaves": 63, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "min_child_samples": 100, "n_jobs": -1, "verbosity": -1, "random_state": 42}
    best_lgb_trial = max(opt_hist["lgbm"], key=lambda x: x["value"])["params"]
    lgb_opt_params = dict(best_lgb_trial, subsample_freq=1, n_jobs=-1, verbosity=-1, random_state=42)

    holdout_preds["p_lgbm_default"], holdout_metrics["LightGBM_Default_Selected"] = fit_lgbm_final("LightGBM_Default_Selected", lgb_def_params, MODEL_DIR / "lgbm_default_final.txt")
    holdout_preds["p_lgbm_tuned"], holdout_metrics["LightGBM_Optuna_Tuned"] = fit_lgbm_final("LightGBM_Optuna_Tuned", lgb_opt_params, MODEL_DIR / "lgbm_optuna_final.txt")

    # 8. Model 5: XGBoost Optuna Tuned (primary model for SHAP/LIME!)
    log("Training Model 5/7: XGBoost_Optuna_Tuned...")
    best_xgb_trial = max(opt_hist["xgboost"], key=lambda x: x["value"])["params"]
    xgb_params = dict(
        best_xgb_trial,
        max_cat_threshold=32,
        tree_method="hist",
        device="cuda" if torch.cuda.is_available() else "cpu",
        enable_categorical=True,
        eval_metric="aucpr",
        n_jobs=-1,
        verbosity=0,
        random_state=42,
    )
    m_xgb_es = xgb.XGBClassifier(**dict(xgb_params, n_estimators=1400, early_stopping_rounds=45))
    m_xgb_es.fit(
        X_tr_win.loc[m_itr].iloc[-1000000:], y_tr[m_itr][-1000000:],
        sample_weight=sw_tr[m_itr][-1000000:],
        eval_set=[(X_tr_win.loc[m_ies], y_tr[m_ies])],
        verbose=False,
    )
    best_n_xgb = max(200, int((m_xgb_es.best_iteration or 450) * 1.08))
    del m_xgb_es
    gc.collect()

    m_xgb = xgb.XGBClassifier(**dict(xgb_params, n_estimators=best_n_xgb))
    m_xgb.fit(X_tr_win, y_tr, sample_weight=sw_tr, verbose=False)
    m_xgb.save_model(str(MODEL_DIR / "xgb_final.ubj"))
    th_xgb = best_thresh(y_tr[-200000:], m_xgb.predict_proba(X_tr_win.iloc[-200000:])[:, 1])
    p_xgb = m_xgb.predict_proba(X_ho_win)[:, 1]
    holdout_preds["p_xgboost_tuned"] = p_xgb
    holdout_metrics["XGBoost_Optuna_Tuned"] = eval_metrics(y_ho, p_xgb, th_xgb)
    log(f"  [XGBoost_Optuna_Tuned] trees={best_n_xgb} | Holdout PR-AUC={holdout_metrics['XGBoost_Optuna_Tuned']['pr_auc']:.4f} | ROC={holdout_metrics['XGBoost_Optuna_Tuned']['roc_auc']:.4f}")
    del m_xgb
    gc.collect()

    # 9. Model 6: CatBoost Optuna Tuned
    log("Training Model 6/7: CatBoost_Optuna_Tuned...")
    best_cb_trial = max(opt_hist["catboost"], key=lambda x: x["value"])["params"]
    cb_params = dict(
        best_cb_trial,
        loss_function="Logloss",
        eval_metric="Logloss",
        task_type="GPU" if torch.cuda.is_available() else "CPU",
        thread_count=-1,
        random_seed=42,
        verbose=False,
    )
    # CatBoost expects string categoricals
    X_cb_tr = X_tr_win.copy()
    X_cb_ho = X_ho_win.copy()
    for c in CAT_COLS:
        X_cb_tr[c] = X_cb_tr[c].astype(str)
        X_cb_ho[c] = X_cb_ho[c].astype(str)

    cb_es = CatBoostClassifier(**dict(cb_params, iterations=1800, early_stopping_rounds=60))
    cb_es.fit(
        Pool(X_cb_tr.loc[m_itr].iloc[-1000000:], y_tr[m_itr][-1000000:], cat_features=CAT_COLS, weight=sw_tr[m_itr][-1000000:]),
        eval_set=Pool(X_cb_tr.loc[m_ies], y_tr[m_ies], cat_features=CAT_COLS),
    )
    best_n_cb = max(300, int((cb_es.get_best_iteration() or 700) * 1.08))
    del cb_es
    gc.collect()

    cb_full = CatBoostClassifier(**dict(cb_params, iterations=best_n_cb))
    cb_full.fit(Pool(X_cb_tr, y_tr, cat_features=CAT_COLS, weight=sw_tr))
    cb_full.save_model(str(MODEL_DIR / "cb_final.cbm"))
    th_cb = best_thresh(y_tr[-200000:], cb_full.predict_proba(Pool(X_cb_tr.iloc[-200000:], cat_features=CAT_COLS))[:, 1])
    p_cb = cb_full.predict_proba(Pool(X_cb_ho, cat_features=CAT_COLS))[:, 1]
    holdout_preds["p_catboost_tuned"] = p_cb
    holdout_metrics["CatBoost_Optuna_Tuned"] = eval_metrics(y_ho, p_cb, th_cb)
    log(f"  [CatBoost_Optuna_Tuned] trees={best_n_cb} | Holdout PR-AUC={holdout_metrics['CatBoost_Optuna_Tuned']['pr_auc']:.4f} | ROC={holdout_metrics['CatBoost_Optuna_Tuned']['roc_auc']:.4f}")
    del cb_full, X_cb_tr, X_cb_ho
    gc.collect()

    # 10. Model 7: PyTorch PeriodicEntityResNet (8 epochs)
    log(f"Training Model 7/7: PyTorch_PeriodicEntityResNet on {DEVICE} (8 epochs)...")
    torch.manual_seed(42)
    np.random.seed(42)
    cat_maps, card_sizes, emb_dims = {}, [], []
    X_cat_tr = np.zeros((len(tr), len(CAT_COLS)), dtype=np.int64)
    X_cat_ho = np.zeros((len(ho), len(CAT_COLS)), dtype=np.int64)
    for j, c in enumerate(CAT_COLS):
        levels = cat_levels[c]
        cmap = {v: i + 1 for i, v in enumerate(levels)}
        cat_maps[c] = cmap
        card_sizes.append(len(levels))
        emb_dims.append(min(24, max(6, int(round(len(levels) ** 0.5)) * 2)))
        X_cat_tr[:, j] = tr[c].astype(str).map(cmap).fillna(0).values.astype(np.int64)
        X_cat_ho[:, j] = ho[c].astype(str).map(cmap).fillna(0).values.astype(np.int64)

    scaler_nn = StandardScaler()
    X_num_tr = np.nan_to_num(tr[NUM_COLS].fillna(pd.Series(num_medians)).values.astype(np.float32), nan=0.0)
    X_num_ho = np.nan_to_num(ho[NUM_COLS].fillna(pd.Series(num_medians)).values.astype(np.float32), nan=0.0)
    X_num_tr = np.clip(scaler_nn.fit_transform(X_num_tr), -6.0, 6.0).astype(np.float32)
    X_num_ho = np.clip(scaler_nn.transform(X_num_ho), -6.0, 6.0).astype(np.float32)

    ds_tr = TensorDataset(
        torch.from_numpy(X_cat_tr),
        torch.from_numpy(X_num_tr),
        torch.from_numpy(y_tr.astype(np.float32)),
        torch.from_numpy(sw_tr.astype(np.float32)),
    )
    dl_tr = DataLoader(ds_tr, batch_size=4096, shuffle=True, drop_last=False)
    model_nn = PeriodicEntityResNet(card_sizes, emb_dims, len(NUM_COLS), hidden=384).to(DEVICE)
    opt_nn = torch.optim.AdamW(model_nn.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 8
    sched_nn = torch.optim.lr_scheduler.OneCycleLR(opt_nn, max_lr=2.5e-3, epochs=epochs, steps_per_epoch=len(dl_tr))
    bce = nn.BCEWithLogitsLoss(reduction="none")

    for ep in range(epochs):
        t_ep = time.time()
        model_nn.train()
        loss_sum, n_b = 0.0, 0
        for bc, bn, by, bsw in dl_tr:
            bc, bn, by, bsw = bc.to(DEVICE), bn.to(DEVICE), by.to(DEVICE), bsw.to(DEVICE)
            opt_nn.zero_grad(set_to_none=True)
            loss = (bce(model_nn(bc, bn), by) * bsw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_nn.parameters(), 2.0)
            opt_nn.step()
            sched_nn.step()
            loss_sum += float(loss.item())
            n_b += 1
        log(f"  ResNet epoch {ep + 1}/{epochs} | loss={loss_sum / max(1, n_b):.4f} ({time.time() - t_ep:.1f}s)")

    model_nn.eval()
    p_nn_list = []
    with torch.no_grad():
        for i in range(0, len(X_num_ho), 8192):
            bc = torch.from_numpy(X_cat_ho[i : i + 8192]).to(DEVICE)
            bn = torch.from_numpy(X_num_ho[i : i + 8192]).to(DEVICE)
            p_nn_list.append(torch.sigmoid(model_nn(bc, bn)).cpu().numpy())
    p_nn = np.concatenate(p_nn_list)

    p_nn_tail = []
    with torch.no_grad():
        for i in range(len(X_num_tr) - 200000, len(X_num_tr), 8192):
            bc = torch.from_numpy(X_cat_tr[i : i + 8192]).to(DEVICE)
            bn = torch.from_numpy(X_num_tr[i : i + 8192]).to(DEVICE)
            p_nn_tail.append(torch.sigmoid(model_nn(bc, bn)).cpu().numpy())
    th_nn = best_thresh(y_tr[-200000:], np.concatenate(p_nn_tail))
    torch.save({"state_dict": model_nn.state_dict(), "card_sizes": card_sizes, "emb_dims": emb_dims, "n_num": len(NUM_COLS)}, MODEL_DIR / "resnet_final.pt")
    holdout_preds["p_pytorch_resnet"] = p_nn
    holdout_metrics["PyTorch_PeriodicEntityResNet"] = eval_metrics(y_ho, p_nn, th_nn)
    log(f"  [PyTorch_PeriodicEntityResNet] Holdout PR-AUC={holdout_metrics['PyTorch_PeriodicEntityResNet']['pr_auc']:.4f} | ROC={holdout_metrics['PyTorch_PeriodicEntityResNet']['roc_auc']:.4f}")
    del model_nn, ds_tr, dl_tr, X_cat_tr, X_cat_ho, X_num_tr, X_num_ho
    gc.collect()

    # 11. Ensembling & Platt Calibration (fitted STRICTLY on Stage 3 CV OOF!)
    log("Fitting Final Ensembles & Platt Calibrator strictly on Stage 3 CV OOF (zero Holdout leakage)...")
    oof_df = pd.read_parquet(DATA_DIR / "oof_all_models.parquet")
    blend_cols = [
        "p_lgbm_default", "p_lgbm_tuned", "p_catboost_tuned",
        "p_xgboost_tuned", "p_pytorch_resnet", "p_tfm3_v3", "p_logreg_selected",
    ]
    Z_oof = np.column_stack([logit(oof_df[c].values) for c in blend_cols])
    y_oof = oof_df["y_true"].values
    Z_ho = np.column_stack([logit(holdout_preds[c]) for c in blend_cols])

    # a) Equal-mean 3 GBDT
    p_gbdt_oof = (oof_df["p_lgbm_default"].values + oof_df["p_catboost_tuned"].values + oof_df["p_xgboost_tuned"].values) / 3.0
    p_gbdt_ho = (holdout_preds["p_lgbm_default"] + holdout_preds["p_catboost_tuned"] + holdout_preds["p_xgboost_tuned"]) / 3.0
    th_gbdt = best_thresh(y_oof, p_gbdt_oof)
    holdout_preds["p_ensemble_gbdt_eq"] = p_gbdt_ho
    holdout_metrics["Ensemble_GBDT_EqualMean"] = eval_metrics(y_ho, p_gbdt_ho, th_gbdt)

    # b) Unconstrained Log-Odds Stacking
    lr_meta = LogisticRegression(C=1.0, max_iter=300)
    lr_meta.fit(Z_oof, y_oof)
    p_lofo_oof = lr_meta.predict_proba(Z_oof)[:, 1]
    p_lofo_ho = lr_meta.predict_proba(Z_ho)[:, 1]
    th_lofo = best_thresh(y_oof, p_lofo_oof)
    holdout_preds["p_ensemble_lofo"] = p_lofo_ho
    holdout_metrics["Ensemble_Diverse_LogOdds_LOFO"] = eval_metrics(y_ho, p_lofo_ho, th_lofo)

    # c) Constrained Non-Negative Blend + Platt Calibration (Winning Model from Stage 3)
    n_m = Z_oof.shape[1]
    def _obj(wb):
        w, b = wb[:n_m], wb[n_m]
        p = np.clip(expit(Z_oof @ w + b), 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_oof, p) - 0.5 * average_precision_score(y_oof, p))

    w0 = np.full(n_m + 1, 1.0 / n_m)
    w0[-1] = 0.0
    opt_res = minimize(
        _obj, w0, method="SLSQP",
        bounds=[(0.0, 1.0)] * n_m + [(-3.0, 3.0)],
        constraints={"type": "eq", "fun": lambda wb: np.sum(wb[:n_m]) - 1.0},
        options={"maxiter": 60, "ftol": 1e-5},
    )
    w_opt, b_opt = opt_res.x[:n_m], float(opt_res.x[n_m])
    p_constr_oof = expit(Z_oof @ w_opt + b_opt)
    p_constr_ho = expit(Z_ho @ w_opt + b_opt)

    platt = LogisticRegression(C=10.0)
    platt.fit(logit(p_constr_oof).reshape(-1, 1), y_oof)
    p_platt_oof = platt.predict_proba(logit(p_constr_oof).reshape(-1, 1))[:, 1]
    p_platt_ho = platt.predict_proba(logit(p_constr_ho).reshape(-1, 1))[:, 1]
    th_platt = best_thresh(y_oof, p_platt_oof)

    holdout_preds["p_ensemble_platt"] = p_platt_ho
    holdout_metrics["Ensemble_LOFO_PlattCalib"] = eval_metrics(y_ho, p_platt_ho, th_platt)

    joblib.dump({
        "blend_cols": blend_cols,
        "w_opt": w_opt,
        "b_opt": b_opt,
        "platt": platt,
        "lr_meta": lr_meta,
        "th_platt": th_platt,
    }, MODEL_DIR / "ensemble_meta.joblib")

    # 12. Save Teammate Handoff Bundle & Metrics JSON
    log("Saving Holdout eval bundle & metrics...")
    bundle_meta = ["FL_DATE", "FL_NUMBER", "CRS_ELAPSED_TIME", "_meta_target", "_meta_arr_delay"]
    bundle_cols = list(dict.fromkeys(bundle_meta + WIN_FEATURES))
    bundle = ho[bundle_cols].copy()
    for k, v in holdout_preds.items():
        bundle[k] = v.astype(np.float32)
    bundle.to_parquet(MODEL_DIR / "holdout_eval_bundle.parquet", index=False)

    with open(MODEL_DIR / "feature_metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "win_features": WIN_FEATURES,
            "cat_cols": CAT_COLS,
            "num_cols": NUM_COLS,
            "cat_levels": cat_levels,
            "num_medians": {k: float(v) for k, v in num_medians.items()},
            "th_platt": float(th_platt),
            "th_xgb": float(th_xgb),
            "tfm3_holdout_source": tfm3_source,
        }, f, indent=2)

    out_summary = {
        "holdout_period": f"{HOLDOUT_START} .. {HOLDOUT_END}",
        "holdout_n_flights": int(len(ho)),
        "holdout_pos_rate": float(y_ho.mean()),
        "train_period": f"{TRAIN_START} .. {TRAIN_END}",
        "train_n_flights": int(len(tr)),
        "tfm3_holdout_source": tfm3_source,
        "ensemble_weights": dict(zip(blend_cols, [float(x) for x in w_opt])),
        "metrics": holdout_metrics,
        "total_runtime_s": float(time.time() - T0),
    }
    with open(ART_DIR / "stage4_holdout_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)

    log("=" * 72)
    log("FINAL HOLDOUT RESULTS (2023-06-15 .. 2023-08-31, 150,369 flights):")
    for m_name, m_val in holdout_metrics.items():
        log(f"  {m_name:30s} | PR-AUC={m_val['pr_auc']:.4f} | ROC={m_val['roc_auc']:.4f} | LogLoss={m_val['logloss']:.4f} | Brier={m_val['brier']:.4f} | F1={m_val['f1']:.4f}")
    log("=" * 72)
    log(f"ALL DONE! Saved models & handoff bundle to {MODEL_DIR} and metrics to {ART_DIR / 'stage4_holdout_metrics.json'}")

if __name__ == "__main__":
    main()
