import os
import gc
import json
import time
import warnings
warnings.filterwarnings("ignore")
from datetime import date, timedelta
import numpy as np
import polars as pl
import pandas as pd
import pywt
from arch import arch_model
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss, brier_score_loss, f1_score
from sklearn.model_selection import KFold
import xgboost as xgb

from statsmodels.tsa.seasonal import MSTL
import torch

for _g in ["tfm3", "df_all", "sched_all", "df_rev", "df_f_v3", "mat_air", "mat_orig", "mat_dest", "air_v3", "orig_v3", "dest_v3", "gt_air", "gt_orig", "gt_dest"]:
    if _g in globals():
        del globals()[_g]
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

os.makedirs("artifacts", exist_ok=True)
os.makedirs("data/cache_folds", exist_ok=True)
T0 = time.time()

FOLDS = [
    ("Fold 1 (Summer 22)", date(2021, 6, 1), date(2022, 5, 31), date(2022, 6, 15), date(2022, 8, 31)),
    ("Fold 2 (Autumn 22)", date(2021, 9, 1), date(2022, 8, 31), date(2022, 9, 15), date(2022, 11, 30)),
    ("Fold 3 (Winter 22-23)", date(2021, 12, 1), date(2022, 11, 30), date(2022, 12, 15), date(2023, 2, 28)),
    ("Fold 4 (Spring 23)", date(2022, 3, 1), date(2023, 2, 28), date(2023, 3, 15), date(2023, 5, 31)),
]

with open("artifacts/exp01_results.json") as f:
    exp01_info = json.load(f)
WIN_TRAIN_MODE = exp01_info["winner_train_mode"]
print(f"Using winning H1 training mode from Exp01: {WIN_TRAIN_MODE}", flush=True)

df_all = pl.read_parquet("data/flights_completed.parquet").filter(pl.col("FL_DATE") <= date(2023, 5, 31))
sched_all = pl.read_parquet("data/raw_schedule_and_disruptions.parquet").filter(pl.col("FL_DATE") <= date(2023, 5, 31))
tfm3_air = pl.read_parquet("artifacts/tfm3_features/tfm3_air_features.parquet")
tfm3_orig = pl.read_parquet("artifacts/tfm3_features/tfm3_orig_features.parquet")
tfm3_dest = pl.read_parquet("artifacts/tfm3_features/tfm3_dest_features.parquet")

pre_counts_orig = df_all.filter(pl.col("FL_DATE") <= date(2021, 5, 31)).group_by("ORIGIN").len().sort("len", descending=True)
TOP24_ORIG = pre_counts_orig.head(24)["ORIGIN"].to_list()
pre_counts_dest = df_all.filter(pl.col("FL_DATE") <= date(2021, 5, 31)).group_by("DEST").len().sort("len", descending=True)
TOP24_DEST = pre_counts_dest.head(24)["DEST"].to_list()

print("Building F0, F1 (Schedule Physics & Congestion), F2 (ts7 Fourier/VonMises/Holidays)...", flush=True)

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

base_d = date(2019, 1, 1)
df_feat = df_all.with_columns([
    (pl.col("CRS_DEP_TIME") // 100).clip(0, 23).cast(pl.Int8).alias("dep_hour"),
    (pl.col("CRS_ARR_TIME") // 100).clip(0, 23).cast(pl.Int8).alias("arr_hour"),
    pl.col("FL_DATE").dt.weekday().cast(pl.Int8).alias("dow"),
    pl.col("FL_DATE").dt.month().cast(pl.Int8).alias("month"),
    pl.col("FL_DATE").dt.ordinal_day().cast(pl.Int16).alias("_doy"),
    (pl.col("FL_DATE") - base_d).dt.total_days().cast(pl.Int32).alias("_day_idx"),
    ((pl.col("CRS_DEP_TIME") // 100) * 60 + (pl.col("CRS_DEP_TIME") % 100)).cast(pl.Int16).alias("dep_min_of_day"),
    ((pl.col("CRS_ARR_TIME") // 100) * 60 + (pl.col("CRS_ARR_TIME") % 100)).cast(pl.Int16).alias("arr_min_of_day"),
    (pl.col("DEST_TZ") - pl.col("ORIGIN_TZ")).cast(pl.Int8).alias("tz_diff"),
    (pl.col("CRS_ARR_TIME") < pl.col("CRS_DEP_TIME")).cast(pl.Int8).alias("is_redeye_sched"),
    (pl.col("FL_NUMBER") >= 3000).cast(pl.Int8).alias("is_regional_flnum"),
    pl.concat_str(["ORIGIN", "DEST"], separator="_").alias("ROUTE"),
    pl.when(pl.col("ORIGIN").is_in(TOP24_ORIG)).then(pl.col("ORIGIN")).otherwise(pl.lit("REST_US")).alias("ORIGIN_GRP"),
    pl.when(pl.col("DEST").is_in(TOP24_DEST)).then(pl.col("DEST")).otherwise(pl.lit("REST_US")).alias("DEST_GRP"),
]).with_columns([
    (pl.col("DISTANCE") / pl.coalesce([pl.col("CRS_ELAPSED_TIME"), pl.col("DISTANCE") / 7.5 + 25.0]).clip(15.0)).cast(pl.Float32).alias("implied_speed"),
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

def add_f2_calendar(df: pl.DataFrame) -> pl.DataFrame:
    exprs = []
    t_h = pl.col("dep_min_of_day").cast(pl.Float64) / 1440.0
    for k in range(1, 4):
        exprs.append((2 * np.pi * k * t_h).sin().cast(pl.Float32).alias(f"f_hour_sin{k}"))
        exprs.append((2 * np.pi * k * t_h).cos().cast(pl.Float32).alias(f"f_hour_cos{k}"))
    t_w = (pl.col("dow").cast(pl.Float64) - 1.0) / 7.0
    for k in range(1, 3):
        exprs.append((2 * np.pi * k * t_w).sin().cast(pl.Float32).alias(f"f_dow_sin{k}"))
        exprs.append((2 * np.pi * k * t_w).cos().cast(pl.Float32).alias(f"f_dow_cos{k}"))
    t_y = pl.col("_day_idx").cast(pl.Float64) / 365.24
    for k in range(1, 5):
        exprs.append((2 * np.pi * k * t_y).sin().cast(pl.Float32).alias(f"f_year_sin{k}"))
        exprs.append((2 * np.pi * k * t_y).cos().cast(pl.Float32).alias(f"f_year_cos{k}"))

    df = df.with_columns(exprs)
    df = df.with_columns([
        (pl.col("f_year_sin1") * pl.col("f_dow_sin1")).cast(pl.Float32).alias("f_year1_x_dow_sin1"),
        (pl.col("f_year_sin1") * pl.col("f_dow_cos1")).cast(pl.Float32).alias("f_year1_x_dow_cos1"),
        (pl.col("f_hour_sin1") * pl.col("f_dow_sin1")).cast(pl.Float32).alias("f_hour1_x_dow_sin1"),
        (pl.col("f_hour_cos1") * pl.col("f_dow_cos1")).cast(pl.Float32).alias("f_hour1_x_dow_cos1"),
        ((3.0 * (2 * np.pi * (t_y - 0.54)).cos()).exp() / np.exp(3.0)).cast(pl.Float32).alias("vonmises_summer_peak"),
        (((1.0 + (2 * np.pi * (t_h - 0.79)).cos()) / 2.0).pow(3.0)).cast(pl.Float32).alias("power_evening_peak"),
    ])

    m = pl.col("FL_DATE").dt.month()
    d = pl.col("FL_DATE").dt.day()
    in_xmas_ny = (((m == 12) & (d >= 20)) | ((m == 1) & (d <= 3))).cast(pl.Int8).alias("in_xmas_ny")
    in_july4 = ((m == 7) & (d >= 1) & (d <= 5)).cast(pl.Int8).alias("in_july4")
    in_thanksgiving = ((m == 11) & (d >= 21) & (d <= 28)).cast(pl.Int8).alias("in_thanksgiving")
    in_mem_labor = (((m == 5) & (d >= 25)) | ((m == 9) & (d <= 7))).cast(pl.Int8).alias("in_memorial_labor")
    is_any_hol = (((m == 12) & (d >= 20)) | ((m == 1) & (d <= 3)) | ((m == 7) & (d >= 1) & (d <= 5)) | ((m == 11) & (d >= 21) & (d <= 28)) | ((m == 5) & (d >= 25)) | ((m == 9) & (d <= 7))).cast(pl.Int8).alias("_naive_single_holiday")
    return df.with_columns([in_xmas_ny, in_july4, in_thanksgiving, in_mem_labor, is_any_hol])

df_feat = add_f2_calendar(df_feat)

print("Building F3 (Causal D-1 Rolling/EWMA/SameDOW) & F4 (FracDiff + Causal Haar Wavelets)...", flush=True)

all_dates_df = pl.DataFrame({"FL_DATE": pl.date_range(date(2019, 1, 1), date(2023, 5, 31), "1d", eager=True)})
df_rev = df_all.with_columns([
    pl.when(pl.col("_meta_crosses_midnight"))
      .then(pl.col("FL_DATE") + pl.duration(days=2))
      .otherwise(pl.col("FL_DATE") + pl.duration(days=1))
      .alias("reveal_date"),
    pl.col("_meta_arr_delay").clip(-35.0, 190.0).alias("_delay_win"),
])

def get_ffd_weights(d=0.40, thres=0.01):
    w, k = [1.0], 1
    while True:
        w_ = -w[-1] / k * (d - k + 1)
        if abs(w_) < thres:
            break
        w.append(w_)
        k += 1
    return np.array(w[::-1], dtype=np.float64)

FFD_W = get_ffd_weights(0.40, 0.01)
print(f"FracDiff FFD(d=0.40, thres=0.01) width = {len(FFD_W)}", flush=True)

def apply_causal_ffd(arr: np.ndarray) -> np.ndarray:
    n = len(arr)
    wlen = len(FFD_W)
    out = np.full(n, np.nan, dtype=np.float32)
    if n < wlen:
        return out
    conv = np.convolve(arr.astype(np.float64), FFD_W[::-1], mode="valid")
    out[wlen - 1 :] = conv.astype(np.float32)
    return out

def apply_causal_haar_wavelets(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal 1-sided Haar detail energies on trailing 16-day window ending at each t (ts9 p.33-34)."""
    n = len(arr)
    e2 = np.full(n, 0.0, dtype=np.float32)
    e4 = np.full(n, 0.0, dtype=np.float32)
    e8 = np.full(n, 0.0, dtype=np.float32)
    ratio = np.full(n, 1.0, dtype=np.float32)
    a = arr.astype(np.float64)
    for t in range(15, n):
        win = a[t - 15 : t + 1]
        coeffs = pywt.wavedec(win, "haar", level=3)
        v2 = float(np.mean(coeffs[3] ** 2))
        v4 = float(np.mean(coeffs[2] ** 2))
        v8 = float(np.mean(coeffs[1] ** 2))
        e2[t] = v2
        e4[t] = v4
        e8[t] = v8
        ratio[t] = (v2 + 1e-6) / (v8 + 1e-6)
    return e2, e4, e8, ratio

def build_entity_ts_features(group_cols: list[str], prefix: str, add_adv: bool = False, prior: float = 0.183, m_smooth: float = 20.0) -> pl.DataFrame:
    daily = (
        df_rev.group_by(group_cols + ["reveal_date"])
        .agg([
            pl.len().cast(pl.Float32).alias("_n"),
            pl.col("_meta_target").sum().cast(pl.Float32).alias("_s"),
            pl.col("_delay_win").sum().cast(pl.Float32).alias("_dsum"),
            pl.col("_delay_win").quantile(0.90).cast(pl.Float32).alias("_dp90"),
        ])
        .rename({"reveal_date": "FL_DATE"})
    )
    ents = df_all.select(group_cols).unique()
    grid = ents.join(all_dates_df, how="cross").join(daily, on=group_cols + ["FL_DATE"], how="left")
    grid = grid.with_columns([
        pl.col("_n").fill_null(0.0),
        pl.col("_s").fill_null(0.0),
        pl.col("_dsum").fill_null(0.0),
        pl.col("_dp90").fill_null(0.0),
    ]).sort(group_cols + ["FL_DATE"])

    if len(group_cols) == 1:
        g = group_cols[0]
        over_cols = [g]
    else:
        over_cols = group_cols

    grid = grid.with_columns([
        ((pl.col("_s") + m_smooth * prior) / (pl.col("_n") + m_smooth)).cast(pl.Float32).alias(f"{prefix}_lag1_dr"),
    ])

    exprs = [
        pl.col(f"{prefix}_lag1_dr").shift(1).over(over_cols).fill_null(prior).alias(f"{prefix}_lag2_dr"),
        pl.col(f"{prefix}_lag1_dr").shift(6).over(over_cols).fill_null(prior).alias(f"{prefix}_lag7_dr"),
        ((pl.col("_s").rolling_sum(3, min_samples=1).over(over_cols) + m_smooth * prior) / (pl.col("_n").rolling_sum(3, min_samples=1).over(over_cols) + m_smooth)).cast(pl.Float32).alias(f"{prefix}_roll3_dr"),
        ((pl.col("_s").rolling_sum(7, min_samples=1).over(over_cols) + m_smooth * prior) / (pl.col("_n").rolling_sum(7, min_samples=1).over(over_cols) + m_smooth)).cast(pl.Float32).alias(f"{prefix}_roll7_dr"),
        ((pl.col("_s").rolling_sum(14, min_samples=1).over(over_cols) + m_smooth * prior) / (pl.col("_n").rolling_sum(14, min_samples=1).over(over_cols) + m_smooth)).cast(pl.Float32).alias(f"{prefix}_roll14_dr"),
        ((pl.col("_s").rolling_sum(30, min_samples=1).over(over_cols) + m_smooth * prior) / (pl.col("_n").rolling_sum(30, min_samples=1).over(over_cols) + m_smooth)).cast(pl.Float32).alias(f"{prefix}_roll30_dr"),
        pl.col(f"{prefix}_lag1_dr").ewm_mean(alpha=0.30, adjust=False).over(over_cols).cast(pl.Float32).alias(f"{prefix}_ewma03_dr"),
        pl.col(f"{prefix}_lag1_dr").rolling_std(7, min_samples=2).over(over_cols).fill_null(0.0).cast(pl.Float32).alias(f"{prefix}_roll7_std_dr"),
        (pl.col(f"{prefix}_lag1_dr").rolling_max(7, min_samples=1).over(over_cols) - pl.col(f"{prefix}_lag1_dr").rolling_min(7, min_samples=1).over(over_cols)).cast(pl.Float32).alias(f"{prefix}_roll7_range_dr"),
        (
            (
                pl.col(f"{prefix}_lag1_dr").shift(6).over(over_cols).fill_null(prior)
                + pl.col(f"{prefix}_lag1_dr").shift(13).over(over_cols).fill_null(prior)
                + pl.col(f"{prefix}_lag1_dr").shift(20).over(over_cols).fill_null(prior)
                + pl.col(f"{prefix}_lag1_dr").shift(27).over(over_cols).fill_null(prior)
            ) / 4.0
        ).cast(pl.Float32).alias(f"{prefix}_same_dow4w_dr"),
        (pl.col("_dsum").rolling_sum(7, min_samples=1).over(over_cols) / (pl.col("_n").rolling_sum(7, min_samples=1).over(over_cols) + 1e-3)).cast(pl.Float32).alias(f"{prefix}_roll7_delay_mean"),
        pl.col("_dp90").rolling_mean(14, min_samples=1).over(over_cols).cast(pl.Float32).alias(f"{prefix}_roll14_delay_p90"),
    ]
    grid = grid.with_columns(exprs).with_columns([
        (pl.col(f"{prefix}_roll7_dr") - pl.col(f"{prefix}_roll30_dr")).cast(pl.Float32).alias(f"{prefix}_mom_7_30"),
    ])

    keep_cols = group_cols + ["FL_DATE"] + [c for c in grid.columns if c.startswith(f"{prefix}_")]

    if add_adv:
        pdf = grid.select(keep_cols).to_pandas()
        gkey = group_cols[0]
        ffd_vals = np.zeros(len(pdf), dtype=np.float32)
        w2_vals = np.zeros(len(pdf), dtype=np.float32)
        w4_vals = np.zeros(len(pdf), dtype=np.float32)
        w8_vals = np.zeros(len(pdf), dtype=np.float32)
        wrat_vals = np.ones(len(pdf), dtype=np.float32)
        for _, grp in pdf.groupby(gkey, sort=False):
            idx = grp.index.values
            arr = grp[f"{prefix}_lag1_dr"].values
            ffd_vals[idx] = np.nan_to_num(apply_causal_ffd(arr), nan=0.0)
            e2, e4, e8, wr = apply_causal_haar_wavelets(arr)
            w2_vals[idx], w4_vals[idx], w8_vals[idx], wrat_vals[idx] = e2, e4, e8, wr
        pdf[f"{prefix}_fracdiff"] = ffd_vals
        pdf[f"{prefix}_haar_e2"] = w2_vals
        pdf[f"{prefix}_haar_e4"] = w4_vals
        pdf[f"{prefix}_haar_e8"] = w8_vals
        pdf[f"{prefix}_haar_fast_slow"] = wrat_vals
        return pl.from_pandas(pdf).with_columns(pl.col("FL_DATE").cast(pl.Date))

    return grid.select(keep_cols)

orig_ts = build_entity_ts_features(["ORIGIN"], "orig", add_adv=True)
dest_ts = build_entity_ts_features(["DEST"], "dest", add_adv=False)
air_ts = build_entity_ts_features(["AIRLINE_CODE"], "air", add_adv=True)

def build_pair_rolling(group_cols: list[str], prefix: str) -> pl.DataFrame:
    daily = (
        df_rev.group_by(group_cols + ["reveal_date"])
        .agg([pl.len().cast(pl.Float32).alias("_n"), pl.col("_meta_target").sum().cast(pl.Float32).alias("_s")])
        .rename({"reveal_date": "FL_DATE"})
        .sort(group_cols + ["FL_DATE"])
    )
    daily = daily.with_columns(pl.col("FL_DATE").cast(pl.Datetime)).sort(group_cols + ["FL_DATE"])
    r7 = daily.rolling(index_column="FL_DATE", period="7d", group_by=group_cols).agg([
        pl.col("_s").sum().alias("_s7"), pl.col("_n").sum().alias("_n7"),
    ])
    r30 = daily.rolling(index_column="FL_DATE", period="30d", group_by=group_cols).agg([
        pl.col("_s").sum().alias("_s30"), pl.col("_n").sum().alias("_n30"),
    ])
    out = r7.join(r30, on=group_cols + ["FL_DATE"], how="left").with_columns([
        pl.col("FL_DATE").cast(pl.Date),
        ((pl.col("_s7") + 15.0 * 0.183) / (pl.col("_n7") + 15.0)).cast(pl.Float32).alias(f"{prefix}_roll7_dr"),
        ((pl.col("_s30") + 15.0 * 0.183) / (pl.col("_n30") + 15.0)).cast(pl.Float32).alias(f"{prefix}_roll30_dr"),
    ]).select(group_cols + ["FL_DATE", f"{prefix}_roll7_dr", f"{prefix}_roll30_dr"])
    return out

route_ts = build_pair_rolling(["ORIGIN", "DEST"], "route")
ao_ts = build_pair_rolling(["AIRLINE_CODE", "ORIGIN"], "ao")

us_rev = (
    df_rev.group_by("reveal_date")
    .agg([pl.len().cast(pl.Float32).alias("_n"), pl.col("_meta_target").sum().cast(pl.Float32).alias("_s")])
    .rename({"reveal_date": "FL_DATE"})
)
sched_rev = (
    sched_all.with_columns((pl.col("FL_DATE") + pl.duration(days=1)).alias("reveal_date"))
    .group_by("reveal_date")
    .agg([pl.col("n_sched_flights").sum().cast(pl.Float32).alias("_ns"), pl.col("_meta_n_cancelled").sum().cast(pl.Float32).alias("_nc")])
    .rename({"reveal_date": "FL_DATE"})
)
us_grid = all_dates_df.join(us_rev, on="FL_DATE", how="left").join(sched_rev, on="FL_DATE", how="left").fill_null(0.0).sort("FL_DATE")
us_grid = us_grid.with_columns([
    (pl.col("_s") / pl.col("_n").clip(1.0)).cast(pl.Float32).alias("us_lag1_dr"),
    (pl.col("_nc") / pl.col("_ns").clip(1.0)).cast(pl.Float32).alias("us_lag1_cancel"),
]).with_columns([
    pl.col("us_lag1_dr").rolling_mean(3, min_samples=1).cast(pl.Float32).alias("us_roll3_dr"),
    pl.col("us_lag1_dr").rolling_mean(7, min_samples=1).cast(pl.Float32).alias("us_roll7_dr"),
    pl.col("us_lag1_cancel").rolling_mean(7, min_samples=1).cast(pl.Float32).alias("us_roll7_cancel"),
])
us_pd = us_grid.to_pandas()
us_pd["us_fracdiff"] = np.nan_to_num(apply_causal_ffd(us_pd["us_lag1_dr"].values), nan=0.0)
ue2, ue4, ue8, uwr = apply_causal_haar_wavelets(us_pd["us_lag1_dr"].values)
us_pd["us_haar_e2"], us_pd["us_haar_e4"], us_pd["us_haar_e8"], us_pd["us_haar_fast_slow"] = ue2, ue4, ue8, uwr
us_ts = pl.from_pandas(us_pd).with_columns(pl.col("FL_DATE").cast(pl.Date)).select([
    "FL_DATE", "us_lag1_dr", "us_roll3_dr", "us_roll7_dr", "us_lag1_cancel", "us_roll7_cancel",
    "us_fracdiff", "us_haar_e2", "us_haar_e4", "us_haar_e8", "us_haar_fast_slow"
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

df_feat = df_feat.sort(["ORIGIN", "DEST", "FL_DATE"])
route_ts = route_ts.sort(["ORIGIN", "DEST", "FL_DATE"])
df_feat = df_feat.join_asof(route_ts, on="FL_DATE", by=["ORIGIN", "DEST"], strategy="backward")

df_feat = df_feat.sort(["AIRLINE_CODE", "ORIGIN", "FL_DATE"])
ao_ts = ao_ts.sort(["AIRLINE_CODE", "ORIGIN", "FL_DATE"])
df_feat = df_feat.join_asof(ao_ts, on="FL_DATE", by=["AIRLINE_CODE", "ORIGIN"], strategy="backward")

df_feat = df_feat.with_columns([
    pl.col("route_roll7_dr").fill_null(0.183),
    pl.col("route_roll30_dr").fill_null(0.183),
    pl.col("ao_roll7_dr").fill_null(0.183),
    pl.col("ao_roll30_dr").fill_null(0.183),
]).sort(["FL_DATE", "CRS_DEP_TIME", "AIRLINE_CODE", "FL_NUMBER"])

print("Computing exact UTC-censored T-2h pre-departure intraday shock features up front...", flush=True)
df_utc = df_all.select([
    "FL_DATE", "ORIGIN", "DEST", "AIRLINE_CODE", "CRS_DEP_TIME", "FL_NUMBER",
    "_meta_sched_dep_utc_min", "_meta_sched_arr_utc_min", "_meta_target"
]).to_pandas()

def compute_t2h_causal_group(df_u: pd.DataFrame, col: str) -> np.ndarray:
    res = np.full(len(df_u), 0.183, dtype=np.float32)
    tau_arr = df_u["_meta_sched_dep_utc_min"].values - 120
    for _, grp in df_u.groupby(col, sort=False):
        idx = grp.index.values
        order = np.argsort(grp["_meta_sched_arr_utc_min"].values)
        s_arr = grp["_meta_sched_arr_utc_min"].values[order]
        y_arr = grp["_meta_target"].values[order]
        pref_y = np.concatenate([[0], np.cumsum(y_arr)])
        taus = tau_arr[idx]
        hi = np.searchsorted(s_arr, taus - 15, side="right")
        lo = np.searchsorted(s_arr, taus - 360, side="left")
        cnt = np.maximum(0, hi - lo)
        sm = pref_y[hi] - pref_y[lo]
        res[idx] = ((sm + 10.0 * 0.183) / (cnt + 10.0)).astype(np.float32)
    return res

df_utc["orig_t2h_dr"] = compute_t2h_causal_group(df_utc, "ORIGIN")
df_utc["dest_t2h_dr"] = compute_t2h_causal_group(df_utc, "DEST")
df_utc["air_t2h_dr"] = compute_t2h_causal_group(df_utc, "AIRLINE_CODE")

t_utc_cut = int(df_utc.loc[pd.to_datetime(df_utc["FL_DATE"]).dt.date == date(2022, 7, 20), "_meta_sched_dep_utc_min"].median())
df_utc_pert = df_utc.copy()
df_utc_pert.loc[df_utc_pert["_meta_sched_arr_utc_min"] > t_utc_cut - 15, "_meta_target"] = 1
orig_t2h_pert = compute_t2h_causal_group(df_utc_pert, "ORIGIN")
mask_pre = df_utc["_meta_sched_dep_utc_min"] - 120 <= t_utc_cut
t2h_diff = float(np.max(np.abs(df_utc.loc[mask_pre, "orig_t2h_dr"].values - orig_t2h_pert[mask_pre])))
print(f"T-2h UTC CENSORED LEAKAGE CHECK: max_abs_diff for tau <= {t_utc_cut} = {t2h_diff:.10f}", flush=True)
assert t2h_diff == 0.0

t2h_lookup = pl.from_pandas(df_utc[["FL_DATE", "CRS_DEP_TIME", "AIRLINE_CODE", "FL_NUMBER", "ORIGIN", "DEST", "orig_t2h_dr", "dest_t2h_dr", "air_t2h_dr"]]).with_columns(pl.col("FL_DATE").cast(pl.Date))
df_feat = df_feat.join(t2h_lookup, on=["FL_DATE", "CRS_DEP_TIME", "AIRLINE_CODE", "FL_NUMBER", "ORIGIN", "DEST"], how="left")
df_feat = df_feat.drop([c for c in ["ORIGIN_STATE", "DEST_STATE", "ORIGIN_GRP", "DEST_GRP", "_meta_dep_delay", "_meta_sched_dep_utc_min", "_meta_sched_arr_utc_min", "_meta_act_arr_utc_min", "_meta_crosses_midnight"] if c in df_feat.columns])
del df_all, sched_all, df_utc, df_utc_pert, t2h_lookup, orig_ts, dest_ts, air_ts, route_ts, ao_ts, orig_can, air_can, orig_cum_hour, orig_hour_sched, dest_hour_sched, orig_day_sched, dest_day_sched, air_day_sched, route_day_sched, df_rev, tfm3_air, tfm3_orig, tfm3_dest
gc.collect()
print(f"Base feature table built: {len(df_feat):,} rows x {len(df_feat.columns)} cols ({time.time()-T0:.1f}s)", flush=True)

def hurst_rs(ts: np.ndarray) -> float:
    ts = ts[~np.isnan(ts)]
    if len(ts) < 40 or np.std(ts) < 1e-8:
        return 0.5
    lags = [8, 16, 32, 64]
    rs_vals, used_lags = [], []
    for L in lags:
        if L * 2 > len(ts):
            continue
        n_blocks = len(ts) // L
        rs_b = []
        for b in range(n_blocks):
            blk = ts[b * L : (b + 1) * L]
            dev = np.cumsum(blk - np.mean(blk))
            r = np.max(dev) - np.min(dev)
            s = np.std(blk)
            if s > 1e-8:
                rs_b.append(r / s)
        if rs_b:
            rs_vals.append(np.log(np.mean(rs_b)))
            used_lags.append(np.log(L))
    if len(used_lags) < 2:
        return 0.5
    slope = np.polyfit(used_lags, rs_vals, 1)[0]
    return float(np.clip(slope, 0.1, 0.99))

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
    """Fit EGARCH(1,1) strictly on train <= tr_e, then causally filter day-by-day volatility sigma_t up to va_e."""
    s_all = us_series_pd.set_index("FL_DATE")["us_lag1_dr"].sort_index()
    s_tr = s_all.loc[s_all.index <= pd.Timestamp(tr_e)]
    mu = float(s_tr.mean())
    r_tr = (s_tr - mu) * 100.0
    try:
        am = arch_model(r_tr, vol="EGARCH", p=1, o=1, q=1, dist="normal", rescale=False)
        res = am.fit(disp="off", show_warning=False)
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

def get_fold_frames(tr_s, tr_e, va_s, va_e):
    if WIN_TRAIN_MODE == "full_2019":
        eff_s = date(2019, 1, 1)
    elif WIN_TRAIN_MODE == "post_covid_expanding":
        eff_s = date(2021, 6, 1)
    else:
        eff_s = tr_s
    tr_pl = df_feat.filter((pl.col("FL_DATE") >= eff_s) & (pl.col("FL_DATE") <= tr_e))
    va_pl = df_feat.filter((pl.col("FL_DATE") >= va_s) & (pl.col("FL_DATE") <= va_e))

    daily_tr = tr_pl.group_by("FL_DATE").agg(pl.col("_meta_target").mean().alias("dr")).sort("FL_DATE").to_pandas()
    daily_tr["FL_DATE"] = pd.to_datetime(daily_tr["FL_DATE"])
    s_tr = daily_tr.set_index("FL_DATE")["dr"].asfreq("D").ffill()
    res_tr = MSTL(s_tr, periods=[7], stl_kwargs={"robust": True}).fit().resid
    med_r = np.median(res_tr)
    mad_r = np.median(np.abs(res_tr - med_r)) * 1.4826 + 1e-9
    ao_dates = set(res_tr[np.abs((res_tr - med_r) / mad_r) > 3.5].index.date)
    ao_list = list(ao_dates)
    tr_pl = tr_pl.with_columns(
        pl.when(pl.col("FL_DATE").is_in(ao_list)).then(pl.lit(0.3, dtype=pl.Float32)).otherwise(pl.lit(1.0, dtype=pl.Float32)).alias("_meta_sw")
    )

    med_route = tr_pl.group_by(["ORIGIN", "DEST"]).agg([
        pl.col("CRS_ELAPSED_TIME").median().alias("rt_med_el"),
        pl.col("CRS_ELAPSED_TIME").quantile(0.20).alias("rt_p20_el"),
    ])
    glob_med_el = float(tr_pl["CRS_ELAPSED_TIME"].median())

    orig_cap = tr_pl.select(["ORIGIN", "FL_DATE", "dep_hour", "orig_sched_hour"]).unique().group_by("ORIGIN").agg(pl.col("orig_sched_hour").mean().alias("orig_hr_base"))
    dest_cap = tr_pl.select(["DEST", "FL_DATE", "arr_hour", "dest_sched_arr_hour"]).unique().group_by("DEST").agg(pl.col("dest_sched_arr_hour").mean().alias("dest_hr_base"))

    def apply_sched_fit(dpl: pl.DataFrame) -> pl.DataFrame:
        return (
            dpl.join(med_route, on=["ORIGIN", "DEST"], how="left")
            .join(orig_cap, on="ORIGIN", how="left")
            .join(dest_cap, on="DEST", how="left")
            .with_columns([
                pl.col("CRS_ELAPSED_TIME").fill_null(pl.col("rt_med_el")).fill_null(glob_med_el),
                pl.col("rt_med_el").fill_null(glob_med_el),
                pl.col("rt_p20_el").fill_null(glob_med_el),
            ])
            .with_columns([
                (pl.col("CRS_ELAPSED_TIME") - pl.col("rt_med_el")).cast(pl.Float32).alias("sched_pad_min"),
                (pl.col("CRS_ELAPSED_TIME") / pl.col("rt_p20_el").clip(15.0)).cast(pl.Float32).alias("sched_pad_ratio"),
                (pl.col("orig_sched_hour") / pl.col("orig_hr_base").fill_null(1.0).clip(0.5)).cast(pl.Float32).alias("orig_hour_load_ratio"),
                (pl.col("dest_sched_arr_hour") / pl.col("dest_hr_base").fill_null(1.0).clip(0.5)).cast(pl.Float32).alias("dest_hour_load_ratio"),
            ])
            .drop(["rt_med_el", "rt_p20_el", "orig_hr_base", "dest_hr_base"])
        )

    tr_pl = apply_sched_fit(tr_pl)
    va_pl = apply_sched_fit(va_pl)

    egarch_df = pl.from_pandas(fit_egarch_and_filter(us_ts.to_pandas(), tr_e, va_e)).with_columns(pl.col("FL_DATE").cast(pl.Date))
    tr_pl = tr_pl.join(egarch_df, on="FL_DATE", how="left")
    va_pl = va_pl.join(egarch_df, on="FL_DATE", how="left")

    orig_daily_tr = tr_pl.group_by(["ORIGIN", "FL_DATE"]).agg(pl.col("_meta_target").mean().alias("dr")).sort(["ORIGIN", "FL_DATE"]).to_pandas()
    pass_orig = []
    for o, g in orig_daily_tr.groupby("ORIGIN"):
        arr = g["dr"].values
        acf1 = float(pd.Series(arr).autocorr(1)) if len(arr) > 10 else 0.0
        if np.isnan(acf1):
            acf1 = 0.0
        pass_orig.append((o, hurst_rs(arr), spec_entropy(arr), acf1))
    pass_orig_pl = pl.DataFrame(pass_orig, schema=["ORIGIN", "orig_hurst", "orig_spec_entropy", "orig_acf1"], orient="row").with_columns([
        pl.col("orig_hurst").cast(pl.Float32), pl.col("orig_spec_entropy").cast(pl.Float32), pl.col("orig_acf1").cast(pl.Float32)
    ])

    air_daily_tr = tr_pl.group_by(["AIRLINE_CODE", "FL_DATE"]).agg(pl.col("_meta_target").mean().alias("dr")).sort(["AIRLINE_CODE", "FL_DATE"]).to_pandas()
    pass_air = [(a, spec_entropy(g["dr"].values)) for a, g in air_daily_tr.groupby("AIRLINE_CODE")]
    pass_air_pl = pl.DataFrame(pass_air, schema=["AIRLINE_CODE", "air_spec_entropy"], orient="row").with_columns(pl.col("air_spec_entropy").cast(pl.Float32))

    tr_pl = tr_pl.join(pass_orig_pl, on="ORIGIN", how="left").join(pass_air_pl, on="AIRLINE_CODE", how="left").with_columns([
        pl.col("orig_hurst").fill_null(0.5), pl.col("orig_spec_entropy").fill_null(0.9), pl.col("orig_acf1").fill_null(0.0), pl.col("air_spec_entropy").fill_null(0.9)
    ])
    va_pl = va_pl.join(pass_orig_pl, on="ORIGIN", how="left").join(pass_air_pl, on="AIRLINE_CODE", how="left").with_columns([
        pl.col("orig_hurst").fill_null(0.5), pl.col("orig_spec_entropy").fill_null(0.9), pl.col("orig_acf1").fill_null(0.0), pl.col("air_spec_entropy").fill_null(0.9)
    ])

    tr = tr_pl.to_pandas()
    va = va_pl.to_pandas()

    te_cols = ["ORIGIN_HOUR", "DEST_HOUR", "AIRLINE_HOUR", "AIRLINE_ORIGIN", "ROUTE", "AIRLINE_FLNUM"]
    prior = float(tr["_meta_target"].mean())
    m_te = 50.0
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_tr = tr["_meta_target"].values
    for col in te_cols:
        oof_te = np.full(len(tr), prior, dtype=np.float32)
        vals = tr[col].values
        for i_in, i_out in kf.split(tr):
            s_in = pd.DataFrame({"k": vals[i_in], "y": y_tr[i_in]}).groupby("k")["y"].agg(["count", "sum"])
            enc = (s_in["sum"] + m_te * prior) / (s_in["count"] + m_te)
            oof_te[i_out] = pd.Series(vals[i_out]).map(enc).fillna(prior).values.astype(np.float32)
        tr[f"te_{col}"] = oof_te
        s_full = pd.DataFrame({"k": vals, "y": y_tr}).groupby("k")["y"].agg(["count", "sum"])
        enc_full = (s_full["sum"] + m_te * prior) / (s_full["count"] + m_te)
        va[f"te_{col}"] = tr_map = va[col].map(enc_full).fillna(prior).values.astype(np.float32)

    aux_base_cols = [
        "dep_hour", "dow", "month", "DISTANCE", "CRS_ELAPSED_TIME", "tz_diff", "sched_pad_min",
        "orig_sched_hour", "dest_sched_arr_hour", "orig_roll7_dr", "dest_roll7_dr", "air_roll7_dr",
        "te_ORIGIN_HOUR", "te_AIRLINE_HOUR", "te_ROUTE",
    ]
    y_delay_tr = np.clip(tr["_meta_arr_delay"].values, -40.0, 180.0).astype(np.float32)
    oof_huber = np.zeros(len(tr), dtype=np.float32)
    oof_q82 = np.zeros(len(tr), dtype=np.float32)
    va_huber = np.zeros(len(va), dtype=np.float32)
    va_q82 = np.zeros(len(va), dtype=np.float32)
    X_aux_tr = tr[aux_base_cols].astype(np.float32).values
    X_aux_va = va[aux_base_cols].astype(np.float32).values
    for i_in, i_out in kf.split(tr):
        mh = xgb.XGBRegressor(objective="reg:pseudohubererror", huber_slope=15.0, n_estimators=220, learning_rate=0.06, max_depth=6, tree_method="hist", device="cuda", random_state=42)
        mh.fit(X_aux_tr[i_in], y_delay_tr[i_in], verbose=False)
        oof_huber[i_out] = mh.predict(X_aux_tr[i_out])
        va_huber += mh.predict(X_aux_va) / 5.0

        mq = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.82, n_estimators=220, learning_rate=0.06, max_depth=6, tree_method="hist", device="cuda", random_state=42)
        mq.fit(X_aux_tr[i_in], y_delay_tr[i_in], verbose=False)
        oof_q82[i_out] = mq.predict(X_aux_tr[i_out])
        va_q82 += mq.predict(X_aux_va) / 5.0

    tr["aux_delay_huber"] = oof_huber
    va["aux_delay_huber"] = va_huber
    tr["aux_delay_q82"] = oof_q82
    va["aux_delay_q82"] = va_q82

    drop_trans = [c for c in ["ORIGIN_STATE", "DEST_STATE", "ORIGIN_GRP", "DEST_GRP", "DEST_HOUR", "AIRLINE_HOUR", "AIRLINE_FLNUM", "_meta_dep_delay", "_meta_sched_dep_utc_min", "_meta_sched_arr_utc_min", "_meta_act_arr_utc_min", "_meta_crosses_midnight"] if c in tr.columns]
    tr.drop(columns=drop_trans, inplace=True)
    va.drop(columns=drop_trans, inplace=True)
    cat_keep = ["AIRLINE_CODE", "ORIGIN", "DEST", "ROUTE", "ORIGIN_HOUR", "AIRLINE_ORIGIN"]
    for c in cat_keep:
        if c in tr.columns:
            tr[c] = tr[c].astype("category")
            va[c] = va[c].astype("category")
    for c in tr.select_dtypes(include=["float64"]).columns:
        tr[c] = tr[c].astype(np.float32)
        va[c] = va[c].astype(np.float32)

    return tr, va

print("\nMaterializing 4 Fold Feature DataFrames to data/cache_folds/...", flush=True)
for idx, (fname, tr_s, tr_e, va_s, va_e) in enumerate(FOLDS):
    t_f = time.time()
    tr, va = get_fold_frames(tr_s, tr_e, va_s, va_e)
    tr.to_parquet(f"data/cache_folds/fold_{idx}_tr.parquet", index=False)
    va.to_parquet(f"data/cache_folds/fold_{idx}_va.parquet", index=False)
    print(f"  Cached {fname}: train={len(tr):,}, val={len(va):,}, cols={tr.shape[1]} in {time.time()-t_f:.1f}s", flush=True)
    del tr, va
    gc.collect()

del df_feat, us_ts
gc.collect()

f0_cols_sample = pd.read_parquet("data/cache_folds/fold_0_va.parquet", columns=None).columns.tolist()
print(f"Cached fold parquets ready (sample cols={len(f0_cols_sample)}). Loading per-fold on demand!", flush=True)

F0_CATS = ["AIRLINE_CODE", "ORIGIN", "DEST"]
F0_NUMS = ["dep_hour", "dow", "month", "DISTANCE", "CRS_ELAPSED_TIME"]
F0 = F0_CATS + F0_NUMS

F1 = [
    "ORIGIN_TZ", "DEST_TZ", "tz_diff", "dep_min_of_day", "arr_min_of_day", "is_redeye_sched",
    "is_regional_flnum", "implied_speed", "sched_pad_min", "sched_pad_ratio",
    "orig_sched_hour", "dest_sched_arr_hour", "orig_sched_day", "dest_sched_day",
    "air_sched_day", "route_sched_day", "orig_cum_day_flights", "orig_cum_day_frac",
    "orig_hour_load_ratio", "dest_hour_load_ratio",
]

F2_FOURIER = [c for c in f0_cols_sample if c.startswith("f_")] + ["vonmises_summer_peak", "power_evening_peak"]
F2_HOL_SPLIT = ["in_xmas_ny", "in_july4", "in_thanksgiving", "in_memorial_labor"]
F2_HOL_NAIVE = ["_naive_single_holiday"]
F2 = F2_FOURIER + F2_HOL_SPLIT

F3 = []
for pref in ["orig", "dest", "air"]:
    F3 += [f"{pref}_lag1_dr", f"{pref}_lag2_dr", f"{pref}_lag7_dr", f"{pref}_roll3_dr", f"{pref}_roll7_dr", f"{pref}_roll14_dr", f"{pref}_roll30_dr", f"{pref}_ewma03_dr", f"{pref}_roll7_std_dr", f"{pref}_roll7_range_dr", f"{pref}_same_dow4w_dr", f"{pref}_roll7_delay_mean", f"{pref}_roll14_delay_p90", f"{pref}_mom_7_30"]
F3 += ["orig_lag1_cancel", "orig_roll7_cancel", "air_lag1_cancel", "air_roll7_cancel", "route_roll7_dr", "route_roll30_dr", "ao_roll7_dr", "ao_roll30_dr", "us_lag1_dr", "us_roll3_dr", "us_roll7_dr", "us_lag1_cancel", "us_roll7_cancel"]

F4_FRACDIFF = ["orig_fracdiff", "air_fracdiff", "us_fracdiff"]
F4_EGARCH = ["us_egarch_vol"]
F4_WAVELETS = ["orig_haar_e2", "orig_haar_e4", "orig_haar_e8", "orig_haar_fast_slow", "air_haar_e2", "air_haar_e4", "air_haar_e8", "air_haar_fast_slow", "us_haar_e2", "us_haar_e4", "us_haar_e8", "us_haar_fast_slow"]
F4_PASSPORTS = ["orig_hurst", "orig_spec_entropy", "orig_acf1", "air_spec_entropy"]
F4 = F4_FRACDIFF + F4_EGARCH + F4_WAVELETS + F4_PASSPORTS

F5 = ["te_ORIGIN_HOUR", "te_DEST_HOUR", "te_AIRLINE_HOUR", "te_AIRLINE_ORIGIN", "te_ROUTE", "te_AIRLINE_FLNUM"]
F6_TFM3 = ["tfm3_air_q50", "tfm3_air_q20", "tfm3_air_q80", "tfm3_air_q90", "tfm3_air_iqr", "tfm3_orig_q50", "tfm3_orig_q80", "tfm3_orig_q90", "tfm3_orig_iqr", "tfm3_dest_q50", "tfm3_dest_q80", "tfm3_dest_iqr", "tfm3_air_vs_roll7", "tfm3_orig_vs_roll7", "tfm3_dest_vs_roll7"]
F6_AUX = ["aux_delay_huber", "aux_delay_q82"]
F6 = F6_TFM3 + F6_AUX

ALL_FEATURES = F0 + F1 + F2 + F3 + F4 + F5 + F6
print(f"Feature counts: F0={len(F0)}, F1={len(F1)}, F2={len(F2)}, F3={len(F3)}, F4={len(F4)}, F5={len(F5)}, F6={len(F6)} | TOTAL={len(ALL_FEATURES)}", flush=True)

def eval_lgbm_cv(name, feat_cols, collect_importance=False, add_shadows=False):
    """Fast GPU XGBoost evaluator loading one fold at a time for F0->F6 ablation, selection & horizon tests."""
    fm = []
    real_cols = [c for c in feat_cols if not c.startswith("shadow_")]
    gains = np.zeros(len(feat_cols), dtype=np.float64)
    perm_imps = np.zeros(len(feat_cols), dtype=np.float64)
    cat_cols = [c for c in feat_cols if c in F0_CATS or c == "shadow_cat"]

    for idx, (fname, tr_s, tr_e, va_s, va_e) in enumerate(FOLDS):
        tr = pd.read_parquet(f"data/cache_folds/fold_{idx}_tr.parquet", columns=real_cols + ["_meta_target", "_meta_sw", "FL_DATE"])
        va = pd.read_parquet(f"data/cache_folds/fold_{idx}_va.parquet", columns=real_cols + ["_meta_target", "FL_DATE"])
        if add_shadows:
            rng_sh = np.random.default_rng(123 + idx)
            for df_p in (tr, va):
                df_p["shadow_norm"] = rng_sh.normal(0.0, 1.0, len(df_p)).astype(np.float32)
                df_p["shadow_unif"] = rng_sh.uniform(0.0, 1.0, len(df_p)).astype(np.float32)
                df_p["shadow_cat"] = pd.Series(rng_sh.integers(0, 20, len(df_p))).astype(str)

        X_tr = tr[feat_cols].copy()
        X_va = va[feat_cols].copy()
        for c in cat_cols:
            cats = sorted(tr[c].astype(str).unique())
            cat_type = pd.CategoricalDtype(categories=cats)
            X_tr[c] = X_tr[c].astype(str).astype(cat_type)
            X_va[c] = X_va[c].astype(str).astype(cat_type)
        y_tr = tr["_meta_target"].values
        sw_tr = tr["_meta_sw"].values
        y_va = va["_meta_target"].values

        es_cut = pd.Timestamp(tr_e - timedelta(days=21))
        gap_cut = pd.Timestamp(tr_e - timedelta(days=28))
        fl_tr = pd.to_datetime(tr["FL_DATE"])
        m_itr = fl_tr <= gap_cut
        m_ies = fl_tr >= es_cut

        m_es = xgb.XGBClassifier(
            n_estimators=1400, early_stopping_rounds=50, learning_rate=0.045, max_depth=7,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda",
            enable_categorical=True, eval_metric="aucpr", random_state=42,
        )
        m_es.fit(X_tr.loc[m_itr], y_tr[m_itr], sample_weight=sw_tr[m_itr], eval_set=[(X_tr.loc[m_ies], y_tr[m_ies])], verbose=False)
        best_n = max(150, int((m_es.best_iteration or 350) * 1.08))

        m_full = xgb.XGBClassifier(
            n_estimators=best_n, learning_rate=0.045, max_depth=7,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda",
            enable_categorical=True, eval_metric="aucpr", random_state=42,
        )
        m_full.fit(X_tr, y_tr, sample_weight=sw_tr, verbose=False)

        p_tr = m_full.predict_proba(X_tr)[:, 1]
        p_va = m_full.predict_proba(X_va)[:, 1]
        bf, bt = -1.0, 0.35
        for t in np.linspace(0.18, 0.52, 35):
            f1 = f1_score(y_tr, (p_tr >= t).astype(int), zero_division=0)
            if f1 > bf:
                bf, bt = f1, float(t)
        fm.append({
            "pr_auc": float(average_precision_score(y_va, p_va)),
            "roc_auc": float(roc_auc_score(y_va, p_va)),
            "logloss": float(log_loss(y_va, p_va)),
            "brier": float(brier_score_loss(y_va, p_va)),
            "f1": float(f1_score(y_va, (p_va >= bt).astype(int), zero_division=0)),
        })

        if collect_importance:
            score_dict = m_full.get_booster().get_score(importance_type="total_gain")
            for j, col_name in enumerate(feat_cols):
                gains[j] += float(score_dict.get(col_name, 0.0)) / len(FOLDS)
            rng = np.random.default_rng(42 + idx)
            sub_idx = rng.choice(len(X_va), size=min(20000, len(X_va)), replace=False)
            X_sub = X_va.iloc[sub_idx].copy()
            y_sub = y_va[sub_idx]
            base_ap = float(average_precision_score(y_sub, m_full.predict_proba(X_sub)[:, 1]))
            for j, col_name in enumerate(feat_cols):
                orig_col = X_sub[col_name].copy()
                diffs = []
                for rep in range(2):
                    perm_vals = orig_col.values.copy()
                    rng.shuffle(perm_vals)
                    X_sub[col_name] = pd.Series(perm_vals, index=X_sub.index, dtype=orig_col.dtype)
                    ap_p = float(average_precision_score(y_sub, m_full.predict_proba(X_sub)[:, 1]))
                    diffs.append(base_ap - ap_p)
                X_sub[col_name] = orig_col
                perm_imps[j] += float(np.mean(diffs)) / len(FOLDS)

        del tr, va, X_tr, X_va, m_es, m_full
        gc.collect()

    dfm = pd.DataFrame(fm)
    res = {
        "experiment": name,
        "n_features": len(feat_cols),
        "pr_auc_mean": float(dfm["pr_auc"].mean()), "pr_auc_std": float(dfm["pr_auc"].std()),
        "roc_auc_mean": float(dfm["roc_auc"].mean()), "roc_auc_std": float(dfm["roc_auc"].std()),
        "logloss_mean": float(dfm["logloss"].mean()), "brier_mean": float(dfm["brier"].mean()),
        "f1_mean": float(dfm["f1"].mean()), "per_fold": fm,
    }
    print(f"[{name:36s} | p={len(feat_cols):3d}] PR-AUC={res['pr_auc_mean']:.4f} | ROC-AUC={res['roc_auc_mean']:.4f} | LogLoss={res['logloss_mean']:.4f} | Brier={res['brier_mean']:.4f}", flush=True)
    if collect_importance:
        return res, gains, perm_imps
    return res

print("\n=== PROGRESSIVE FEATURE ABLATION (F0 -> F6) ===", flush=True)
ablation_results = []
ablation_results.append(eval_lgbm_cv("F0_Raw", F0))
ablation_results.append(eval_lgbm_cv("F0+F1_SchedPhysics_Congestion", F0 + F1))
ablation_results.append(eval_lgbm_cv("F0+F1+F2_SingleHoliday_Check", F0 + F1 + F2_FOURIER + F2_HOL_NAIVE))
ablation_results.append(eval_lgbm_cv("F0+F1+F2_Fourier_SplitHolidays", F0 + F1 + F2))
ablation_results.append(eval_lgbm_cv("F0..F3_Causal_D1_Rolling_EWMA", F0 + F1 + F2 + F3))

ablation_results.append(eval_lgbm_cv("F0..F3+F4a_FracDiff_Only", F0 + F1 + F2 + F3 + F4_FRACDIFF))
ablation_results.append(eval_lgbm_cv("F0..F3+F4b_EGARCH_Only", F0 + F1 + F2 + F3 + F4_EGARCH))
ablation_results.append(eval_lgbm_cv("F0..F3+F4c_HaarWavelets_Only", F0 + F1 + F2 + F3 + F4_WAVELETS))
ablation_results.append(eval_lgbm_cv("F0..F3+F4d_TSPassports_Only", F0 + F1 + F2 + F3 + F4_PASSPORTS))
ablation_results.append(eval_lgbm_cv("F0..F4_All_TS_Advanced", F0 + F1 + F2 + F3 + F4))

ablation_results.append(eval_lgbm_cv("F0..F5_OOF_TargetEncodings", F0 + F1 + F2 + F3 + F4 + F5))
ablation_results.append(eval_lgbm_cv("F0..F5+F6_TimesFM3_Only", F0 + F1 + F2 + F3 + F4 + F5 + F6_TFM3))
ablation_results.append(eval_lgbm_cv("F0..F6_Full_With_TFM3_And_Aux", ALL_FEATURES))

print("\n=== FEATURE SELECTION: SHADOW NOISE + PERMUTATION + COLLINEARITY ===", flush=True)
all_plus_shadow = ALL_FEATURES + ["shadow_norm", "shadow_unif", "shadow_cat"]
res_sh, gains, perms = eval_lgbm_cv("Full_Plus_3_Shadows", all_plus_shadow, collect_importance=True, add_shadows=True)

imp_df = pd.DataFrame({"feature": all_plus_shadow, "gain": gains, "perm_ap": perms}).sort_values("perm_ap", ascending=False)
imp_df.to_csv("artifacts/feature_importances.csv", index=False)

sh_max_gain = float(imp_df[imp_df["feature"].str.startswith("shadow_")]["gain"].max())
sh_max_perm = float(imp_df[imp_df["feature"].str.startswith("shadow_")]["perm_ap"].max())
print(f"Shadow thresholds: max_gain={sh_max_gain:.2f} | max_perm_ap={sh_max_perm:.6f}", flush=True)

real_imp = imp_df[~imp_df["feature"].str.startswith("shadow_")].copy()
keep_above_shadow = real_imp[(real_imp["perm_ap"] > max(0.0, sh_max_perm)) | (real_imp["gain"] > sh_max_gain * 1.5)]["feature"].tolist()
num_cands = [c for c in keep_above_shadow if c not in F0_CATS]
df_corr_samp = pd.read_parquet("data/cache_folds/fold_0_tr.parquet", columns=num_cands).sample(n=100000, random_state=42)
corr_mat = df_corr_samp.corr().abs()
del df_corr_samp
gc.collect()
to_drop_corr = set()
ordered_nums = [c for c in real_imp["feature"].tolist() if c in num_cands]
for i, c1 in enumerate(ordered_nums):
    if c1 in to_drop_corr:
        continue
    for c2 in ordered_nums[i + 1 :]:
        if c2 in to_drop_corr:
            continue
        if corr_mat.loc[c1, c2] > 0.97:
            to_drop_corr.add(c2)

keep_decorr = [c for c in keep_above_shadow if c not in to_drop_corr]
print(f"Collinear drops (|r|>0.97): {sorted(list(to_drop_corr))}", flush=True)

sel_results = []
sel_results.append(eval_lgbm_cv("Sel_All_Features", ALL_FEATURES))
sel_results.append(eval_lgbm_cv("Sel_Drop_Below_Shadow", keep_above_shadow))
sel_results.append(eval_lgbm_cv("Sel_Drop_Shadow_And_Collinear", keep_decorr))
for k in [75, 50, 30]:
    if len(real_imp) >= k:
        sel_results.append(eval_lgbm_cv(f"Sel_Top_{k}_ByPerm", real_imp["feature"].head(k).tolist()))

best_sel = max(sel_results, key=lambda x: x["pr_auc_mean"])
sel_map = {
    "Sel_All_Features": ALL_FEATURES,
    "Sel_Drop_Below_Shadow": keep_above_shadow,
    "Sel_Drop_Shadow_And_Collinear": keep_decorr,
    "Sel_Top_75_ByPerm": real_imp["feature"].head(75).tolist(),
    "Sel_Top_50_ByPerm": real_imp["feature"].head(50).tolist(),
    "Sel_Top_30_ByPerm": real_imp["feature"].head(30).tolist(),
}
WIN_FEATURES = sel_map[best_sel["experiment"]]
print(f"\nWINNING FEATURE SET: {best_sel['experiment']} ({len(WIN_FEATURES)} features, PR-AUC={best_sel['pr_auc_mean']:.4f})", flush=True)

with open("artifacts/selected_features.json", "w") as f:
    json.dump({"winner_name": best_sel["experiment"], "features": WIN_FEATURES, "dropped_collinear": sorted(list(to_drop_corr)), "shadow_max_gain": sh_max_gain, "shadow_max_perm": sh_max_perm}, f, indent=2)

print("\n=== OPERATIONAL HORIZON SENSITIVITY (Booking vs D-1 vs T-2h UTC) ===", flush=True)
H_book_feats = [c for c in (F0 + F1 + F2 + F5) if c in ALL_FEATURES]
res_h_book = eval_lgbm_cv("Horizon_Booking_NoTargetReveal", H_book_feats)

res_h_t2h = eval_lgbm_cv("Horizon_T2h_UTC_PreDeparture", WIN_FEATURES + ["orig_t2h_dr", "dest_t2h_dr", "air_t2h_dr"])

with open("artifacts/exp03_features_results.json", "w") as f:
    json.dump({
        "ablation_results": ablation_results,
        "selection_results": sel_results,
        "horizon_results": [res_h_book, best_sel, res_h_t2h],
        "t2h_leakage_diff": t2h_diff,
    }, f, indent=2)

print("\nSaved artifacts/exp03_features_results.json successfully!", flush=True)
