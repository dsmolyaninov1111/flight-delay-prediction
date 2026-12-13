import os
import json
import time
from datetime import date, timedelta
import numpy as np
import polars as pl
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss, brier_score_loss, f1_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import LogisticRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from timesfm3 import TimesFM3Evaluator, ModelConfig

os.makedirs("artifacts", exist_ok=True)
T0 = time.time()

FOLDS = [
    ("Fold 1 (Summer 22)", date(2021, 6, 1), date(2022, 5, 31), date(2022, 6, 15), date(2022, 8, 31)),
    ("Fold 2 (Autumn 22)", date(2021, 9, 1), date(2022, 8, 31), date(2022, 9, 15), date(2022, 11, 30)),
    ("Fold 3 (Winter 22-23)", date(2021, 12, 1), date(2022, 11, 30), date(2022, 12, 15), date(2023, 2, 28)),
    ("Fold 4 (Spring 23)", date(2022, 3, 1), date(2023, 2, 28), date(2023, 3, 15), date(2023, 5, 31)),
]

print("Loading Parquets for TimesFM 3.0 & Classical TS experiments...", flush=True)
df_all = pl.read_parquet("data/flights_completed.parquet").filter(pl.col("FL_DATE") <= date(2023, 5, 31))
sched_all = pl.read_parquet("data/raw_schedule_and_disruptions.parquet").filter(pl.col("FL_DATE") <= date(2023, 5, 31))

dates_list = pl.date_range(date(2019, 1, 1), date(2023, 5, 31), "1d", eager=True).to_list()
date_to_idx = {d: i for i, d in enumerate(dates_list)}
T_total = len(dates_list)
print(f"Daily timeline: {dates_list[0]} .. {dates_list[-1]} ({T_total} days)", flush=True)

df_rev = df_all.with_columns([
    pl.when(pl.col("_meta_crosses_midnight"))
      .then(pl.col("FL_DATE") + pl.duration(days=2))
      .otherwise(pl.col("FL_DATE") + pl.duration(days=1))
      .alias("reveal_date"),
    pl.col("_meta_arr_delay").clip(-35.0, 190.0).alias("_delay_win"),
]).with_columns([
    (pl.col("reveal_date") - pl.duration(days=1)).alias("obs_day")
]).filter(pl.col("obs_day") <= date(2023, 5, 31))

gt_us = (
    df_all.group_by("FL_DATE")
    .agg(pl.col("_meta_target").mean().alias("gt_dr"))
    .sort("FL_DATE")
)
gt_us_map = dict(zip(gt_us["FL_DATE"].to_list(), gt_us["gt_dr"].to_list()))

pre_counts_orig = df_all.filter(pl.col("FL_DATE") <= date(2021, 5, 31)).group_by("ORIGIN").len().sort("len", descending=True)
TOP24_ORIG = pre_counts_orig.head(24)["ORIGIN"].to_list()
pre_counts_dest = df_all.filter(pl.col("FL_DATE") <= date(2021, 5, 31)).group_by("DEST").len().sort("len", descending=True)
TOP24_DEST = pre_counts_dest.head(24)["DEST"].to_list()
AIRLINES = sorted(df_all["AIRLINE_CODE"].unique().to_list())
print(f"Airlines: {len(AIRLINES)} | Top24 Orig sample: {TOP24_ORIG[:6]} | Top24 Dest sample: {TOP24_DEST[:6]}", flush=True)

def build_panel_matrix(entity_col: str, entities: list[str], rest_label: str | None = None) -> tuple[list[str], np.ndarray]:
    if rest_label is not None:
        mapped = df_rev.with_columns(
            pl.when(pl.col(entity_col).is_in(entities)).then(pl.col(entity_col)).otherwise(pl.lit(rest_label)).alias("_ent")
        )
        ent_names = entities + [rest_label]
    else:
        mapped = df_rev.rename({entity_col: "_ent"})
        ent_names = entities

    agg = (
        mapped.group_by(["_ent", "obs_day"])
        .agg([
            pl.len().alias("_n"),
            pl.col("_meta_target").mean().alias("_dr"),
        ])
        .to_pandas()
    )
    agg["obs_day"] = pd.to_datetime(agg["obs_day"]).dt.date
    mat = np.full((len(ent_names), T_total), np.nan, dtype=np.float32)
    ent_to_row = {e: i for i, e in enumerate(ent_names)}
    hits = 0
    for ent_v, day_v, n_v, dr_v in zip(agg["_ent"], agg["obs_day"], agg["_n"], agg["_dr"]):
        i = ent_to_row.get(ent_v)
        j = date_to_idx.get(day_v)
        if i is not None and j is not None and n_v >= 1:
            mat[i, j] = float(dr_v)
            hits += 1
    assert hits > 5000, f"Too few panel hits: {hits}"

    for i in range(mat.shape[0]):
        s = pd.Series(mat[i]).ffill().bfill().fillna(0.183)
        mat[i] = s.values.astype(np.float32)
    assert np.std(mat) > 0.01, f"Degenerate panel std={np.std(mat)}"
    return ent_names, mat

air_names, mat_air = build_panel_matrix("AIRLINE_CODE", AIRLINES, rest_label=None)
orig_names, mat_orig = build_panel_matrix("ORIGIN", TOP24_ORIG, rest_label="REST_US")
dest_names, mat_dest = build_panel_matrix("DEST", TOP24_DEST, rest_label="REST_US")

def build_gt_panel(entity_col: str, entities: list[str], rest_label: str | None = None) -> np.ndarray:
    if rest_label is not None:
        mapped = df_all.with_columns(
            pl.when(pl.col(entity_col).is_in(entities)).then(pl.col(entity_col)).otherwise(pl.lit(rest_label)).alias("_ent")
        )
        ent_names = entities + [rest_label]
    else:
        mapped = df_all.rename({entity_col: "_ent"})
        ent_names = entities
    agg = mapped.group_by(["_ent", "FL_DATE"]).agg(pl.col("_meta_target").mean().alias("_dr")).to_pandas()
    agg["FL_DATE"] = pd.to_datetime(agg["FL_DATE"]).dt.date
    mat = np.full((len(ent_names), T_total), np.nan, dtype=np.float32)
    ent_to_row = {e: i for i, e in enumerate(ent_names)}
    hits = 0
    for ent_v, day_v, dr_v in zip(agg["_ent"], agg["FL_DATE"], agg["_dr"]):
        i = ent_to_row.get(ent_v)
        j = date_to_idx.get(day_v)
        if i is not None and j is not None:
            mat[i, j] = float(dr_v)
            hits += 1
    assert hits > 5000, f"Too few gt hits: {hits}"
    return mat

gt_air = build_gt_panel("AIRLINE_CODE", AIRLINES, None)
gt_orig = build_gt_panel("ORIGIN", TOP24_ORIG, "REST_US")
gt_dest = build_gt_panel("DEST", TOP24_DEST, "REST_US")

us_po = (
    df_rev.group_by("obs_day")
    .agg([
        pl.col("_delay_win").mean().alias("us_delay_mean"),
        pl.col("_delay_win").quantile(0.90).alias("us_delay_p90"),
    ])
    .to_pandas()
)
sched_po = (
    sched_all.group_by("FL_DATE")
    .agg([
        pl.col("n_sched_flights").sum().alias("n_sched"),
        pl.col("_meta_n_cancelled").sum().alias("n_can"),
    ])
    .to_pandas()
)
sched_po["can_rate"] = sched_po["n_can"] / sched_po["n_sched"].clip(1)
us_po["obs_day"] = pd.to_datetime(us_po["obs_day"]).dt.date
sched_po["FL_DATE"] = pd.to_datetime(sched_po["FL_DATE"]).dt.date

po_cov = np.zeros((3, T_total), dtype=np.float32)
for d_v, cr_v in zip(sched_po["FL_DATE"], sched_po["can_rate"]):
    j = date_to_idx.get(d_v)
    if j is not None:
        po_cov[0, j] = float(cr_v)
for d_v, dm_v, dp_v in zip(us_po["obs_day"], us_po["us_delay_mean"], us_po["us_delay_p90"]):
    j = date_to_idx.get(d_v)
    if j is not None:
        po_cov[1, j] = float(dm_v) / 30.0
        po_cov[2, j] = float(dp_v) / 100.0
assert np.std(po_cov) > 0.01, "Degenerate po_cov!"

ext_dates = pl.date_range(date(2019, 1, 1), date(2023, 9, 15), "1d", eager=True).to_list()
sched_by_day = dict(zip(sched_po["FL_DATE"].tolist(), np.log1p(sched_po["n_sched"].values)))
mean_log_sched = float(np.mean(list(sched_by_day.values())))

pf_cov = np.zeros((7, len(ext_dates)), dtype=np.float32)
for idx_d, d in enumerate(ext_dates):
    dow = d.weekday()
    doy = d.timetuple().tm_yday
    pf_cov[0, idx_d] = float(sched_by_day.get(d, mean_log_sched)) - mean_log_sched
    pf_cov[1, idx_d] = np.sin(2 * np.pi * dow / 7.0)
    pf_cov[2, idx_d] = np.cos(2 * np.pi * dow / 7.0)
    pf_cov[3, idx_d] = np.sin(2 * np.pi * doy / 365.24)
    pf_cov[4, idx_d] = np.cos(2 * np.pi * doy / 365.24)
    m, day = d.month, d.day
    pf_cov[5, idx_d] = 1.0 if ((m == 12 and day >= 20) or (m == 1 and day <= 3) or (m == 7 and 1 <= day <= 5)) else 0.0
    pf_cov[6, idx_d] = 1.0 if (m == 11 and 21 <= day <= 28) else 0.0

if "tfm3" not in globals() or tfm3 is None:
    print("\nLoading Google TimesFM 3.0 (google/timesfm-3.0-pytorch) on CUDA...", flush=True)
    t_load = time.time()
    cfg = ModelConfig(
        checkpoint_path="google/timesfm-3.0-pytorch",
        per_core_batch_size=32,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    tfm3 = TimesFM3Evaluator(cfg)
    print(f"TimesFM 3.0 loaded in {time.time() - t_load:.1f}s on {tfm3.device}!", flush=True)
else:
    print("\nReusing already-loaded TimesFM 3.0 on CUDA!", flush=True)

val_dates_set = set()
for _, _, _, va_s, va_e in FOLDS:
    d = va_s
    while d <= va_e:
        val_dates_set.add(d)
        d += timedelta(days=1)
val_indices = sorted(date_to_idx[d] for d in val_dates_set)
all_post_indices = list(range(32, T_total))
CTX_LEN = 512

def run_tfm3_rolling(mat_target, indices, mode="v3_cov"):
    """
    mode:
      v1_uni: univariate=True, no covariates
      v2_multi: univariate=False, no covariates
      v3_cov: univariate=False + po_cov + pf_cov
    Returns dict[idx] -> (forecast (N,), quantiles (N, 9))
    """
    contexts, po_list, pf_list = [], [], []
    is_orig_or_dest = mat_target.shape[0] == 25
    po_slice_channels = 2 if is_orig_or_dest else 3
    pf_slice_channels = 5 if is_orig_or_dest else 7

    for idx_t in indices:
        s = max(0, idx_t - CTX_LEN)
        contexts.append(mat_target[:, s:idx_t])
        if mode == "v3_cov":
            po_list.append(po_cov[:po_slice_channels, s:idx_t])
            pf_list.append(pf_cov[:pf_slice_channels, s : idx_t + 1])

    t0 = time.time()
    if mode == "v1_uni":
        outs = list(tfm3.predict_batch(contexts, horizon=1, univariate=True, return_quantiles=True, use_symmetric_averaging=False, make_positive=True))
    elif mode == "v2_multi":
        outs = list(tfm3.predict_batch(contexts, horizon=1, univariate=False, return_quantiles=True, use_symmetric_averaging=False, make_positive=True))
    else:
        outs = list(tfm3.predict_batch(
            contexts, horizon=1,
            past_only_covariates=po_list,
            past_future_covariates=pf_list,
            univariate=False, return_quantiles=True, use_symmetric_averaging=False, make_positive=True,
        ))
    print(f"  TimesFM3 [{mode}] on {len(indices)} days x {mat_target.shape[0]} variates done in {time.time()-t0:.1f}s", flush=True)
    res = {}
    n_v = mat_target.shape[0]
    for idx_t, out in zip(indices, outs):
        f_arr = np.asarray(out.forecast).reshape(n_v, -1)[:, 0]
        q_arr = np.asarray(out.quantiles).reshape(n_v, -1, 9)[:, 0, :]
        res[idx_t] = (np.clip(f_arr, 0.005, 0.995), np.clip(q_arr, 0.005, 0.995))
    return res

print("\nRunning TimesFM 3.0 Variants (V1 Univariate, V2 Multivariate, V3 Multivariate+Covariates)...", flush=True)
air_v1 = run_tfm3_rolling(mat_air, val_indices, "v1_uni")
air_v2 = run_tfm3_rolling(mat_air, val_indices, "v2_multi")
air_v3 = run_tfm3_rolling(mat_air, all_post_indices, "v3_cov")

orig_v1 = run_tfm3_rolling(mat_orig, val_indices, "v1_uni")
orig_v2 = run_tfm3_rolling(mat_orig, val_indices, "v2_multi")
orig_v3 = run_tfm3_rolling(mat_orig, all_post_indices, "v3_cov")

dest_v3 = run_tfm3_rolling(mat_dest, all_post_indices, "v3_cov")

def series_metrics(pred_dict, gt_mat, indices):
    yt, yp, q10, q90 = [], [], [], []
    for idx_t in indices:
        f, q = pred_dict[idx_t]
        g = gt_mat[:, idx_t]
        m = ~np.isnan(g)
        yt.append(g[m])
        yp.append(f[m])
        q10.append(q[m, 0])
        q90.append(q[m, 8])
    yt = np.concatenate(yt)
    yp = np.concatenate(yp)
    q10 = np.concatenate(q10)
    q90 = np.concatenate(q90)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    wape = float(np.sum(np.abs(yt - yp)) / np.sum(np.abs(yt)))
    cov80 = float(np.mean((yt >= q10) & (yt <= q90)))
    return {"mae": mae, "rmse": rmse, "wape": wape, "cov_10_90": cov80}

air_s7, air_l1 = {}, {}
orig_s7, orig_l1 = {}, {}
for idx_t in val_indices:
    air_s7[idx_t] = (mat_air[:, idx_t - 7], np.repeat(mat_air[:, idx_t - 7 : idx_t - 6], 9, axis=1))
    air_l1[idx_t] = (mat_air[:, idx_t - 1], np.repeat(mat_air[:, idx_t - 1 : idx_t], 9, axis=1))
    orig_s7[idx_t] = (mat_orig[:, idx_t - 7], np.repeat(mat_orig[:, idx_t - 7 : idx_t - 6], 9, axis=1))
    orig_l1[idx_t] = (mat_orig[:, idx_t - 1], np.repeat(mat_orig[:, idx_t - 1 : idx_t], 9, axis=1))

series_summary = {
    "airlines_lag1": series_metrics(air_l1, gt_air, val_indices),
    "airlines_snaive7": series_metrics(air_s7, gt_air, val_indices),
    "airlines_tfm3_v1_uni": series_metrics(air_v1, gt_air, val_indices),
    "airlines_tfm3_v2_multi": series_metrics(air_v2, gt_air, val_indices),
    "airlines_tfm3_v3_cov": series_metrics(air_v3, gt_air, val_indices),
    "top24orig_lag1": series_metrics(orig_l1, gt_orig, val_indices),
    "top24orig_snaive7": series_metrics(orig_s7, gt_orig, val_indices),
    "top24orig_tfm3_v1_uni": series_metrics(orig_v1, gt_orig, val_indices),
    "top24orig_tfm3_v2_multi": series_metrics(orig_v2, gt_orig, val_indices),
    "top24orig_tfm3_v3_cov": series_metrics(orig_v3, gt_orig, val_indices),
}
print("\n=== SERIES-LEVEL 1-DAY-AHEAD ACCURACY (Val Days across 4 Folds) ===")
for k, v in series_summary.items():
    print(f"  {k:26s}: MAE={v['mae']:.4f} | RMSE={v['rmse']:.4f} | WAPE={v['wape']:.4f} | Cov10-90={v['cov_10_90']:.3f}", flush=True)

air_rows = []
for idx_t in all_post_indices:
    d = dates_list[idx_t]
    f, q = air_v3[idx_t]
    for i, name in enumerate(air_names):
        air_rows.append((d, name, float(f[i]), float(q[i, 1]), float(q[i, 7]), float(q[i, 8]), float(q[i, 7] - q[i, 1])))

df_tfm3_air = pl.DataFrame(air_rows, schema=["FL_DATE", "AIRLINE_CODE", "tfm3_air_q50", "tfm3_air_q20", "tfm3_air_q80", "tfm3_air_q90", "tfm3_air_iqr"], orient="row")

orig_rows = []
for idx_t in all_post_indices:
    d = dates_list[idx_t]
    f, q = orig_v3[idx_t]
    for i, name in enumerate(orig_names):
        orig_rows.append((d, name, float(f[i]), float(q[i, 7]), float(q[i, 8]), float(q[i, 7] - q[i, 1])))
df_tfm3_orig = pl.DataFrame(orig_rows, schema=["FL_DATE", "ORIGIN_GRP", "tfm3_orig_q50", "tfm3_orig_q80", "tfm3_orig_q90", "tfm3_orig_iqr"], orient="row")

dest_rows = []
for idx_t in all_post_indices:
    d = dates_list[idx_t]
    f, q = dest_v3[idx_t]
    for i, name in enumerate(dest_names):
        dest_rows.append((d, name, float(f[i]), float(q[i, 7]), float(q[i, 7] - q[i, 1])))
df_tfm3_dest = pl.DataFrame(dest_rows, schema=["FL_DATE", "DEST_GRP", "tfm3_dest_q50", "tfm3_dest_q80", "tfm3_dest_iqr"], orient="row")

df_tfm3_air.write_parquet("artifacts/tfm3_features/tfm3_air_features.parquet")
df_tfm3_orig.write_parquet("artifacts/tfm3_features/tfm3_orig_features.parquet")
df_tfm3_dest.write_parquet("artifacts/tfm3_features/tfm3_dest_features.parquet")

trace_rows = []
for idx_t in val_indices:
    d = dates_list[idx_t]
    f_a, q_a = air_v3[idx_t]
    f_o, q_o = orig_v3[idx_t]
    for ent, i in [("WN", air_names.index("WN")), ("DL", air_names.index("DL")), ("B6", air_names.index("B6"))]:
        trace_rows.append({"FL_DATE": str(d), "type": "AIRLINE", "entity": ent, "actual": float(gt_air[i, idx_t]) if not np.isnan(gt_air[i, idx_t]) else None, "q50": float(f_a[i]), "q10": float(q_a[i, 0]), "q90": float(q_a[i, 8])})
    for ent in ["DEN", "ORD", "ATL"]:
        i = orig_names.index(ent)
        trace_rows.append({"FL_DATE": str(d), "type": "ORIGIN", "entity": ent, "actual": float(gt_orig[i, idx_t]) if not np.isnan(gt_orig[i, idx_t]) else None, "q50": float(f_o[i]), "q10": float(q_o[i, 0]), "q90": float(q_o[i, 8])})
pd.DataFrame(trace_rows).to_csv("artifacts/timesfm3_sample_traces.csv", index=False)

def logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))

def eval_fold_metrics(y_true, y_prob, thresh):
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "pr_auc": float(average_precision_score(y_true, p)),
        "roc_auc": float(roc_auc_score(y_true, p)),
        "logloss": float(log_loss(y_true, p)),
        "brier": float(brier_score_loss(y_true, p)),
        "f1": float(f1_score(y_true, (p >= thresh).astype(int), zero_division=0)),
    }

def best_th(y_true, y_prob):
    bf, bt = -1.0, 0.5
    for t in np.linspace(0.15, 0.55, 41):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > bf:
            bf, bt = f1, float(t)
    return bt

df_flights = df_all.filter(pl.col("FL_DATE") >= date(2021, 6, 1)).with_columns([
    (pl.col("CRS_DEP_TIME") // 100).clip(0, 23).cast(pl.Int8).alias("dep_hour"),
    pl.col("FL_DATE").dt.weekday().cast(pl.Int8).alias("dow"),
    pl.when(pl.col("ORIGIN").is_in(TOP24_ORIG)).then(pl.col("ORIGIN")).otherwise(pl.lit("REST_US")).alias("ORIGIN_GRP"),
    pl.when(pl.col("DEST").is_in(TOP24_DEST)).then(pl.col("DEST")).otherwise(pl.lit("REST_US")).alias("DEST_GRP"),
])

df_f_v3 = (
    df_flights
    .join(df_tfm3_air, on=["FL_DATE", "AIRLINE_CODE"], how="left")
    .join(df_tfm3_orig, on=["FL_DATE", "ORIGIN_GRP"], how="left")
    .join(df_tfm3_dest, on=["FL_DATE", "DEST_GRP"], how="left")
)

def dict_to_df(pred_dict, names, key_col, pref):
    rows = []
    for idx_t, (f, _) in pred_dict.items():
        d = dates_list[idx_t]
        for i, n in enumerate(names):
            rows.append((d, n, float(f[i])))
    return pl.DataFrame(rows, schema=["FL_DATE", key_col, pref], orient="row")

df_v1_air = dict_to_df(air_v1, air_names, "AIRLINE_CODE", "v1_air")
df_v1_orig = dict_to_df(orig_v1, orig_names, "ORIGIN_GRP", "v1_orig")
df_v2_air = dict_to_df(air_v2, air_names, "AIRLINE_CODE", "v2_air")
df_v2_orig = dict_to_df(orig_v2, orig_names, "ORIGIN_GRP", "v2_orig")

df_f_v3 = (
    df_f_v3
    .join(df_v1_air, on=["FL_DATE", "AIRLINE_CODE"], how="left")
    .join(df_v1_orig, on=["FL_DATE", "ORIGIN_GRP"], how="left")
    .join(df_v2_air, on=["FL_DATE", "AIRLINE_CODE"], how="left")
    .join(df_v2_orig, on=["FL_DATE", "ORIGIN_GRP"], how="left")
)

print("\nRunning Booking-Horizon Multi-Step Forecasts (horizon=92d from train_end): TimesFM 3.0 vs ETS vs SARIMAX...", flush=True)
booking_series_res = {"tfm3_booking": [], "ets_booking": [], "sarimax_booking": []}
booking_flight_map_tfm3, booking_flight_map_ets, booking_flight_map_sarimax = [], [], []

for fname, tr_s, tr_e, va_s, va_e in FOLDS:
    idx_end = date_to_idx[tr_e] + 1
    h_days = (va_e - tr_e).days
    ctx_s = max(0, idx_end - 512)
    out_air = list(tfm3.predict_batch(
        [mat_air[:, ctx_s:idx_end]], horizon=h_days,
        past_only_covariates=[po_cov[:, ctx_s:idx_end]],
        past_future_covariates=[pf_cov[:, ctx_s:idx_end + h_days]],
        univariate=False, return_quantiles=True, use_symmetric_averaging=False, make_positive=True
    ))[0]
    out_orig = list(tfm3.predict_batch(
        [mat_orig[:, ctx_s:idx_end]], horizon=h_days,
        past_only_covariates=[po_cov[:2, ctx_s:idx_end]],
        past_future_covariates=[pf_cov[:5, ctx_s:idx_end + h_days]],
        univariate=False, return_quantiles=True, use_symmetric_averaging=False, make_positive=True
    ))[0]
    ets_air_fc = np.zeros((len(air_names), h_days), dtype=np.float32)
    sar_air_fc = np.zeros((len(air_names), h_days), dtype=np.float32)
    for i in range(len(air_names)):
        s_tr = mat_air[i, max(0, idx_end - 365):idx_end]
        try:
            ets_fit = ExponentialSmoothing(s_tr, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7).fit(optimized=True)
            ets_air_fc[i] = np.clip(ets_fit.forecast(h_days), 0.01, 0.95)
        except Exception:
            ets_air_fc[i] = np.mean(s_tr[-14:])
        try:
            sar_fit = SARIMAX(s_tr, order=(1, 0, 1), seasonal_order=(1, 0, 1, 7), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=25)
            sar_air_fc[i] = np.clip(sar_fit.forecast(h_days), 0.01, 0.95)
        except Exception:
            sar_air_fc[i] = np.mean(s_tr[-14:])

    va_start_offset = (va_s - tr_e).days - 1
    for step in range(va_start_offset, h_days):
        d = tr_e + timedelta(days=step + 1)
        idx_d = date_to_idx[d]
        g = gt_air[:, idx_d]
        m = ~np.isnan(g)
        booking_series_res["tfm3_booking"].append(float(np.mean(np.abs(g[m] - out_air.forecast[m, step]))))
        booking_series_res["ets_booking"].append(float(np.mean(np.abs(g[m] - ets_air_fc[m, step]))))
        booking_series_res["sarimax_booking"].append(float(np.mean(np.abs(g[m] - sar_air_fc[m, step]))))
        for i, n in enumerate(air_names):
            booking_flight_map_tfm3.append((d, n, float(np.clip(out_air.forecast[i, step], 0.01, 0.95))))
            booking_flight_map_ets.append((d, n, float(ets_air_fc[i, step])))
            booking_flight_map_sarimax.append((d, n, float(sar_air_fc[i, step])))

print("Booking-Horizon Airline Daily MAE (mean across val days): "
      f"TimesFM3={np.mean(booking_series_res['tfm3_booking']):.4f} | "
      f"ETS={np.mean(booking_series_res['ets_booking']):.4f} | "
      f"SARIMAX={np.mean(booking_series_res['sarimax_booking']):.4f}", flush=True)

df_bk_tfm3 = pl.DataFrame(booking_flight_map_tfm3, schema=["FL_DATE", "AIRLINE_CODE", "bk_tfm3"], orient="row")
df_bk_ets = pl.DataFrame(booking_flight_map_ets, schema=["FL_DATE", "AIRLINE_CODE", "bk_ets"], orient="row")
df_bk_sar = pl.DataFrame(booking_flight_map_sarimax, schema=["FL_DATE", "AIRLINE_CODE", "bk_sar"], orient="row")
df_f_v3 = (
    df_f_v3
    .join(df_bk_tfm3, on=["FL_DATE", "AIRLINE_CODE"], how="left")
    .join(df_bk_ets, on=["FL_DATE", "AIRLINE_CODE"], how="left")
    .join(df_bk_sar, on=["FL_DATE", "AIRLINE_CODE"], how="left")
)

fm_v1, fm_v2, fm_v3, fm_ets, fm_sar, fm_bk_tfm3 = [], [], [], [], [], []
oof_tfm3_v3 = []

for fname, tr_s, tr_e, va_s, va_e in FOLDS:
    tr_pl = df_f_v3.filter((pl.col("FL_DATE") >= date(2021, 6, 1)) & (pl.col("FL_DATE") <= tr_e))
    va_pl = df_f_v3.filter((pl.col("FL_DATE") >= va_s) & (pl.col("FL_DATE") <= va_e))
    prior = float(tr_pl["_meta_target"].mean())

    hd_grp = tr_pl.group_by(["dep_hour", "dow"]).agg([pl.len().alias("_n"), pl.col("_meta_target").sum().alias("_s")]).with_columns(((pl.col("_s") + 20 * prior) / (pl.col("_n") + 20)).alias("hd_prior"))
    tr_pl = tr_pl.join(hd_grp.select(["dep_hour", "dow", "hd_prior"]), on=["dep_hour", "dow"], how="left").with_columns(pl.col("hd_prior").fill_null(prior))
    va_pl = va_pl.join(hd_grp.select(["dep_hour", "dow", "hd_prior"]), on=["dep_hour", "dow"], how="left").with_columns(pl.col("hd_prior").fill_null(prior))

    tr_pd = tr_pl.to_pandas()
    va_pd = va_pl.to_pandas()
    y_tr, y_va = tr_pd["_meta_target"].values, va_pd["_meta_target"].values

    X_tr_v3 = np.column_stack([
        logit(tr_pd["tfm3_air_q50"].values),
        logit(tr_pd["tfm3_orig_q50"].values),
        logit(tr_pd["tfm3_dest_q50"].values),
        tr_pd["tfm3_orig_iqr"].values,
        logit(tr_pd["hd_prior"].values),
    ])
    X_va_v3 = np.column_stack([
        logit(va_pd["tfm3_air_q50"].values),
        logit(va_pd["tfm3_orig_q50"].values),
        logit(va_pd["tfm3_dest_q50"].values),
        va_pd["tfm3_orig_iqr"].values,
        logit(va_pd["hd_prior"].values),
    ])
    lr_v3 = LogisticRegression(C=1.0, max_iter=200)
    lr_v3.fit(X_tr_v3, y_tr)
    p_tr_v3 = lr_v3.predict_proba(X_tr_v3)[:, 1]
    p_va_v3 = lr_v3.predict_proba(X_va_v3)[:, 1]
    th_v3 = best_th(y_tr, p_tr_v3)
    fm_v3.append(eval_fold_metrics(y_va, p_va_v3, th_v3))
    oof_tfm3_v3.append(pd.DataFrame({"FL_DATE": va_pd["FL_DATE"], "y_true": y_va, "p_tfm3_v3": p_va_v3}))

    p_v1 = 1.0 / (1.0 + np.exp(-(logit(va_pd["v1_air"].values) + logit(va_pd["v1_orig"].values) + logit(va_pd["hd_prior"].values) - 2.0 * logit(prior))))
    p_v2 = 1.0 / (1.0 + np.exp(-(logit(va_pd["v2_air"].values) + logit(va_pd["v2_orig"].values) + logit(va_pd["hd_prior"].values) - 2.0 * logit(prior))))
    fm_v1.append(eval_fold_metrics(y_va, p_v1, 0.30))
    fm_v2.append(eval_fold_metrics(y_va, p_v2, 0.30))

    p_bk_tfm3 = 1.0 / (1.0 + np.exp(-(logit(va_pd["bk_tfm3"].values) + logit(va_pd["hd_prior"].values) - logit(prior))))
    p_bk_ets = 1.0 / (1.0 + np.exp(-(logit(va_pd["bk_ets"].values) + logit(va_pd["hd_prior"].values) - logit(prior))))
    p_bk_sar = 1.0 / (1.0 + np.exp(-(logit(va_pd["bk_sar"].values) + logit(va_pd["hd_prior"].values) - logit(prior))))
    fm_bk_tfm3.append(eval_fold_metrics(y_va, p_bk_tfm3, 0.30))
    fm_ets.append(eval_fold_metrics(y_va, p_bk_ets, 0.30))
    fm_sar.append(eval_fold_metrics(y_va, p_bk_sar, 0.30))

def agg_m(name, fm):
    dfm = pd.DataFrame(fm)
    res = {
        "experiment": name,
        "pr_auc_mean": float(dfm["pr_auc"].mean()), "pr_auc_std": float(dfm["pr_auc"].std()),
        "roc_auc_mean": float(dfm["roc_auc"].mean()), "roc_auc_std": float(dfm["roc_auc"].std()),
        "logloss_mean": float(dfm["logloss"].mean()), "brier_mean": float(dfm["brier"].mean()),
        "f1_mean": float(dfm["f1"].mean()), "per_fold": fm,
    }
    print(f"[{name:30s}] PR-AUC={res['pr_auc_mean']:.4f} | ROC-AUC={res['roc_auc_mean']:.4f} | LogLoss={res['logloss_mean']:.4f} | Brier={res['brier_mean']:.4f}", flush=True)
    return res

flight_results = [
    agg_m("TFM3_V1_Univariate_D1", fm_v1),
    agg_m("TFM3_V2_Multivariate_D1", fm_v2),
    agg_m("TFM3_V3_MultiCov_D1_Standalone", fm_v3),
    agg_m("TFM3_V4_Booking_92d", fm_bk_tfm3),
    agg_m("Classical_ETS_Booking_92d", fm_ets),
    agg_m("Classical_SARIMAX_Booking_92d", fm_sar),
]

pd.concat(oof_tfm3_v3, ignore_index=True).to_parquet("data/oof_tfm3_v3.parquet", index=False)
with open("artifacts/exp02_timesfm3_results.json", "w") as f:
    json.dump({
        "series_summary": series_summary,
        "booking_airline_mae": {k: float(np.mean(v)) for k, v in booking_series_res.items()},
        "flight_results": flight_results,
    }, f, indent=2)

print("\nSaved artifacts/exp02_timesfm3_results.json successfully!", flush=True)
