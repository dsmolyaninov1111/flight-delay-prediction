import os
import gc
import json
import time
from datetime import date, timedelta
import numpy as np
import polars as pl
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss, brier_score_loss, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from statsmodels.tsa.seasonal import MSTL
import lightgbm as lgb

os.makedirs("artifacts", exist_ok=True)
T0 = time.time()

FOLDS = [
    ("Fold 1 (Summer 22)", date(2021, 6, 1), date(2022, 5, 31), date(2022, 6, 15), date(2022, 8, 31)),
    ("Fold 2 (Autumn 22)", date(2021, 9, 1), date(2022, 8, 31), date(2022, 9, 15), date(2022, 11, 30)),
    ("Fold 3 (Winter 22-23)", date(2021, 12, 1), date(2022, 11, 30), date(2022, 12, 15), date(2023, 2, 28)),
    ("Fold 4 (Spring 23)", date(2022, 3, 1), date(2023, 2, 28), date(2023, 3, 15), date(2023, 5, 31)),
]

print("Loading Parquets (strictly <= 2023-05-31, Holdout Test untouched)...", flush=True)
df_all = pl.read_parquet("data/flights_completed.parquet").filter(pl.col("FL_DATE") <= date(2023, 5, 31))
sched_all = pl.read_parquet("data/raw_schedule_and_disruptions.parquet").filter(pl.col("FL_DATE") <= date(2023, 5, 31))
print(f"Loaded completed<=2023-05-31: {len(df_all):,} rows in {time.time()-T0:.1f}s", flush=True)

def add_basic_predeparture_cols(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([
        (pl.col("CRS_DEP_TIME") // 100).clip(0, 23).cast(pl.Int8).alias("dep_hour"),
        pl.col("FL_DATE").dt.weekday().cast(pl.Int8).alias("dow"),
        pl.col("FL_DATE").dt.month().cast(pl.Int8).alias("month"),
    ])

def compute_d1_basic_rolling(df: pl.DataFrame, sched: pl.DataFrame, delay_clip_bounds=None) -> pl.DataFrame:
    """Compute strictly midnight-safe D-1 rolling features (reveal_date = FL_DATE + 1d or +2d for redeyes)."""
    work = df
    if delay_clip_bounds is not None:
        lo, hi = delay_clip_bounds
        work = work.with_columns(pl.col("_meta_arr_delay").clip(lo, hi).alias("_delay_val"))
    else:
        work = work.with_columns(pl.col("_meta_arr_delay").alias("_delay_val"))

    work = work.with_columns([
        pl.when(pl.col("_meta_crosses_midnight"))
          .then(pl.col("FL_DATE") + pl.duration(days=2))
          .otherwise(pl.col("FL_DATE") + pl.duration(days=1))
          .alias("reveal_date")
    ])

    all_dates = pl.DataFrame({"FL_DATE": pl.date_range(date(2019, 1, 1), date(2023, 5, 31), "1d", eager=True)})

    def entity_rolling(group_col: str, prefix: str) -> pl.DataFrame:
        daily_ent = (
            work.group_by([group_col, "reveal_date"])
            .agg([
                pl.len().alias("_n"),
                pl.col("_meta_target").sum().alias("_s"),
                pl.col("_delay_val").mean().alias("_dm"),
            ])
            .rename({"reveal_date": "FL_DATE"})
        )
        ents = df.select(group_col).unique()
        grid = ents.join(all_dates, how="cross").join(daily_ent, on=[group_col, "FL_DATE"], how="left")
        grid = grid.with_columns([
            pl.col("_n").fill_null(0).cast(pl.Float32),
            pl.col("_s").fill_null(0.0).cast(pl.Float32),
            pl.col("_dm").fill_null(0.0).cast(pl.Float32),
        ]).sort([group_col, "FL_DATE"])

        prior = 0.183
        m_smooth = 20.0
        grid = grid.with_columns([
            ((pl.col("_s") + m_smooth * prior) / (pl.col("_n") + m_smooth)).cast(pl.Float32).alias(f"{prefix}_lag1_dr"),
            (
                (pl.col("_s").rolling_sum(7, min_samples=1).over(group_col) + m_smooth * prior)
                / (pl.col("_n").rolling_sum(7, min_samples=1).over(group_col) + m_smooth)
            ).cast(pl.Float32).alias(f"{prefix}_roll7_dr"),
            (
                (pl.col("_s").rolling_sum(30, min_samples=1).over(group_col) + m_smooth * prior)
                / (pl.col("_n").rolling_sum(30, min_samples=1).over(group_col) + m_smooth)
            ).cast(pl.Float32).alias(f"{prefix}_roll30_dr"),
            (
                (pl.col("_dm") * pl.col("_n")).rolling_sum(7, min_samples=1).over(group_col)
                / (pl.col("_n").rolling_sum(7, min_samples=1).over(group_col) + 1e-3)
            ).cast(pl.Float32).alias(f"{prefix}_roll7_delay_mean"),
        ]).select([group_col, "FL_DATE", f"{prefix}_lag1_dr", f"{prefix}_roll7_dr", f"{prefix}_roll30_dr", f"{prefix}_roll7_delay_mean"])
        return grid

    orig_r = entity_rolling("ORIGIN", "orig")
    dest_r = entity_rolling("DEST", "dest")
    air_r = entity_rolling("AIRLINE_CODE", "air")

    us_daily = (
        sched.with_columns((pl.col("FL_DATE") + pl.duration(days=1)).alias("reveal_date"))
        .group_by("reveal_date")
        .agg([
            pl.col("n_sched_flights").sum().alias("_tot"),
            pl.col("_meta_n_cancelled").sum().alias("_can"),
        ])
        .rename({"reveal_date": "FL_DATE"})
        .sort("FL_DATE")
        .with_columns([
            (pl.col("_can") / pl.col("_tot").clip(1)).cast(pl.Float32).alias("us_lag1_cancel_rate"),
        ])
        .select(["FL_DATE", "us_lag1_cancel_rate"])
    )

    out = (
        add_basic_predeparture_cols(df)
        .join(orig_r, on=["ORIGIN", "FL_DATE"], how="left")
        .join(dest_r, on=["DEST", "FL_DATE"], how="left")
        .join(air_r, on=["AIRLINE_CODE", "FL_DATE"], how="left")
        .join(us_daily, on="FL_DATE", how="left")
    )
    return out

print("\nRunning Automated Zero-Leakage Future-Perturbation Test...", flush=True)
t_cut = date(2022, 7, 20)
df_sub = df_all.filter((pl.col("FL_DATE") >= date(2022, 5, 1)) & (pl.col("FL_DATE") <= date(2022, 8, 5)))
sched_sub = sched_all.filter((pl.col("FL_DATE") >= date(2022, 5, 1)) & (pl.col("FL_DATE") <= date(2022, 8, 5)))

feat_clean = compute_d1_basic_rolling(df_sub, sched_sub)
df_pert = df_sub.with_columns([
    pl.when(pl.col("FL_DATE") >= t_cut).then(1 - pl.col("_meta_target")).otherwise(pl.col("_meta_target")).alias("_meta_target"),
    pl.when(pl.col("FL_DATE") >= t_cut).then(pl.lit(999.0, dtype=pl.Float32)).otherwise(pl.col("_meta_arr_delay")).alias("_meta_arr_delay"),
])
sched_pert = sched_sub.with_columns([
    pl.when(pl.col("FL_DATE") >= t_cut).then(pl.lit(999, dtype=pl.Int32)).otherwise(pl.col("_meta_n_cancelled")).alias("_meta_n_cancelled"),
])
feat_pert = compute_d1_basic_rolling(df_pert, sched_pert)

feature_cols_check = [c for c in feat_clean.columns if not c.startswith("_meta_") and c not in ["FL_DATE", "AIRLINE_CODE", "ORIGIN", "DEST", "ORIGIN_STATE", "DEST_STATE"]]
assert not any(c.startswith("_meta_") or c in ["ARR_DELAY", "DEP_DELAY", "CANCELLED"] for c in feature_cols_check)

pre_clean = feat_clean.filter(pl.col("FL_DATE") <= t_cut).select(feature_cols_check).to_numpy()
pre_pert = feat_pert.filter(pl.col("FL_DATE") <= t_cut).select(feature_cols_check).to_numpy()
max_diff = float(np.nanmax(np.abs(np.nan_to_num(pre_clean, nan=0.0) - np.nan_to_num(pre_pert, nan=0.0))))
print(f"LEAKAGE GATE PASSED: max_abs_diff for FL_DATE <= {t_cut} after mutating >= {t_cut} = {max_diff:.10f}", flush=True)
assert max_diff == 0.0, f"Leakage detected! max_diff={max_diff}"

with open("artifacts/leakage_audit.json", "w") as f:
    json.dump({"cutoff_date": str(t_cut), "max_abs_diff_pre_cutoff": max_diff, "n_checked_cols": len(feature_cols_check), "status": "PASS"}, f, indent=2)

def find_best_f1_thresh(y_true, y_prob):
    best_f1, best_t = -1.0, 0.5
    for t in np.linspace(0.15, 0.55, 41):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t

def eval_fold(y_true, y_prob, thresh):
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "pr_auc": float(average_precision_score(y_true, p)),
        "roc_auc": float(roc_auc_score(y_true, p)),
        "logloss": float(log_loss(y_true, p)),
        "brier": float(brier_score_loss(y_true, p)),
        "f1": float(f1_score(y_true, (p >= thresh).astype(int), zero_division=0)),
    }

def summarize_results(name, fold_metrics, extra=None):
    dfm = pd.DataFrame(fold_metrics)
    res = {
        "experiment": name,
        "pr_auc_mean": float(dfm["pr_auc"].mean()),
        "pr_auc_std": float(dfm["pr_auc"].std()),
        "roc_auc_mean": float(dfm["roc_auc"].mean()),
        "roc_auc_std": float(dfm["roc_auc"].std()),
        "logloss_mean": float(dfm["logloss"].mean()),
        "brier_mean": float(dfm["brier"].mean()),
        "f1_mean": float(dfm["f1"].mean()),
        "per_fold": fold_metrics,
    }
    if extra:
        res.update(extra)
    print(f"[{name}] PR-AUC={res['pr_auc_mean']:.4f}±{res['pr_auc_std']:.4f} | ROC-AUC={res['roc_auc_mean']:.4f}±{res['roc_auc_std']:.4f} | LogLoss={res['logloss_mean']:.4f} | Brier={res['brier_mean']:.4f} | F1={res['f1_mean']:.4f}", flush=True)
    return res

print("\n=== RUNNING BASELINES ===", flush=True)
df_base = add_basic_predeparture_cols(df_all)
all_results = []

for b_name in ["B_const", "B_snaive_hdm", "B_entity_naive"]:
    fm = []
    for fname, tr_s, tr_e, va_s, va_e in FOLDS:
        tr = df_base.filter((pl.col("FL_DATE") >= tr_s) & (pl.col("FL_DATE") <= tr_e))
        va = df_base.filter((pl.col("FL_DATE") >= va_s) & (pl.col("FL_DATE") <= va_e))
        prior = float(tr["_meta_target"].mean())
        if b_name == "B_const":
            tr_p = np.full(len(tr), prior)
            va_p = np.full(len(va), prior)
        elif b_name == "B_snaive_hdm":
            grp = tr.group_by(["dep_hour", "dow", "month"]).agg([pl.len().alias("_n"), pl.col("_meta_target").sum().alias("_s")]).with_columns(((pl.col("_s") + 20 * prior) / (pl.col("_n") + 20)).alias("p"))
            tr_p = tr.join(grp, on=["dep_hour", "dow", "month"], how="left")["p"].fill_null(prior).to_numpy()
            va_p = va.join(grp, on=["dep_hour", "dow", "month"], how="left")["p"].fill_null(prior).to_numpy()
        else:
            grp = tr.group_by(["AIRLINE_CODE", "ORIGIN", "dep_hour"]).agg([pl.len().alias("_n"), pl.col("_meta_target").sum().alias("_s")]).with_columns(((pl.col("_s") + 20 * prior) / (pl.col("_n") + 20)).alias("p"))
            tr_p = tr.join(grp, on=["AIRLINE_CODE", "ORIGIN", "dep_hour"], how="left")["p"].fill_null(prior).to_numpy()
            va_p = va.join(grp, on=["AIRLINE_CODE", "ORIGIN", "dep_hour"], how="left")["p"].fill_null(prior).to_numpy()
        th = find_best_f1_thresh(tr["_meta_target"].to_numpy(), tr_p)
        fm.append(eval_fold(va["_meta_target"].to_numpy(), va_p, th))
    all_results.append(summarize_results(b_name, fm))

del df_base
gc.collect()

df_base = add_basic_predeparture_cols(df_all)
raw_cats = ["AIRLINE_CODE", "ORIGIN", "DEST"]
raw_nums = ["dep_hour", "dow", "month", "DISTANCE", "CRS_ELAPSED_TIME"]

fm_lr, fm_lgb_raw = [], []
for fname, tr_s, tr_e, va_s, va_e in FOLDS:
    tr = df_base.filter((pl.col("FL_DATE") >= tr_s) & (pl.col("FL_DATE") <= tr_e)).to_pandas()
    va = df_base.filter((pl.col("FL_DATE") >= va_s) & (pl.col("FL_DATE") <= va_e)).to_pandas()
    med_el = tr["CRS_ELAPSED_TIME"].median()
    tr["CRS_ELAPSED_TIME"] = tr["CRS_ELAPSED_TIME"].fillna(med_el)
    va["CRS_ELAPSED_TIME"] = va["CRS_ELAPSED_TIME"].fillna(med_el)

    y_tr, y_va = tr["_meta_target"].values, va["_meta_target"].values

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), raw_cats),
        ("num", StandardScaler(), raw_nums),
    ])
    lr = Pipeline([("pre", pre), ("clf", LogisticRegression(C=1.0, max_iter=300, solver="lbfgs"))])
    lr.fit(tr[raw_cats + raw_nums], y_tr)
    th_lr = find_best_f1_thresh(y_tr, lr.predict_proba(tr[raw_cats + raw_nums])[:, 1])
    fm_lr.append(eval_fold(y_va, lr.predict_proba(va[raw_cats + raw_nums])[:, 1], th_lr))

    for c in raw_cats:
        tr[c] = tr[c].astype("category")
        va[c] = va[c].astype("category")
    es_cut = pd.Timestamp(tr_e - timedelta(days=21))
    gap_cut = pd.Timestamp(tr_e - timedelta(days=28))
    fl_tr = pd.to_datetime(tr["FL_DATE"])
    m_itr = fl_tr <= gap_cut
    m_ies = fl_tr >= es_cut
    model = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1)
    model.fit(
        tr.loc[m_itr, raw_cats + raw_nums], y_tr[m_itr],
        eval_set=[(tr.loc[m_ies, raw_cats + raw_nums], y_tr[m_ies])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best_n = max(100, int((model.best_iteration_ or 300) * 1.08))
    model_full = lgb.LGBMClassifier(n_estimators=best_n, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1)
    model_full.fit(tr[raw_cats + raw_nums], y_tr)
    th_lgb = find_best_f1_thresh(y_tr, model_full.predict_proba(tr[raw_cats + raw_nums])[:, 1])
    fm_lgb_raw.append(eval_fold(y_va, model_full.predict_proba(va[raw_cats + raw_nums])[:, 1], th_lgb))

all_results.append(summarize_results("B0_LogReg_Raw", fm_lr))
all_results.append(summarize_results("B1_LGBM_Raw", fm_lgb_raw))
del df_base
gc.collect()

print("\n=== RUNNING BLOCK A: DATA REGIME, ANOMALY & IMBALANCE HYPOTHESES ===", flush=True)
df_roll_raw = compute_d1_basic_rolling(df_all, sched_all, delay_clip_bounds=None)
df_roll_win = compute_d1_basic_rolling(df_all, sched_all, delay_clip_bounds=(-35.0, 190.0))

roll_feats = raw_cats + raw_nums + [
    "orig_lag1_dr", "orig_roll7_dr", "orig_roll30_dr", "orig_roll7_delay_mean",
    "dest_lag1_dr", "dest_roll7_dr", "dest_roll30_dr", "dest_roll7_delay_mean",
    "air_lag1_dr", "air_roll7_dr", "air_roll30_dr", "air_roll7_delay_mean",
    "us_lag1_cancel_rate",
]

def detect_ao_storm_dates_train(df_tr_pl: pl.DataFrame) -> set:
    daily = (
        df_tr_pl.group_by("FL_DATE")
        .agg(pl.col("_meta_target").mean().alias("dr"))
        .sort("FL_DATE")
        .to_pandas()
    )
    daily["FL_DATE"] = pd.to_datetime(daily["FL_DATE"])
    s = daily.set_index("FL_DATE")["dr"].asfreq("D").ffill()
    res = MSTL(s, periods=[7], stl_kwargs={"robust": True}).fit().resid
    med = np.median(res)
    mad = np.median(np.abs(res - med)) * 1.4826 + 1e-9
    z = np.abs((res - med) / mad)
    return set(z[z > 3.5].index.date)

def run_block_a_exp(name, df_src, train_mode="post_covid_12m", ao_mode="keep", scale_pos=False):
    fm = []
    ao_counts = []
    for fname, tr_s, tr_e, va_s, va_e in FOLDS:
        if train_mode == "full_2019":
            eff_tr_s = date(2019, 1, 1)
        elif train_mode == "full_2019_weighted":
            eff_tr_s = date(2019, 1, 1)
        elif train_mode == "post_covid_expanding":
            eff_tr_s = date(2021, 6, 1)
        else:
            eff_tr_s = tr_s

        tr_pl = df_src.filter((pl.col("FL_DATE") >= eff_tr_s) & (pl.col("FL_DATE") <= tr_e))
        va_pl = df_src.filter((pl.col("FL_DATE") >= va_s) & (pl.col("FL_DATE") <= va_e))

        tr = tr_pl.to_pandas()
        va = va_pl.to_pandas()
        med_el = tr["CRS_ELAPSED_TIME"].median()
        tr["CRS_ELAPSED_TIME"] = tr["CRS_ELAPSED_TIME"].fillna(med_el)
        va["CRS_ELAPSED_TIME"] = va["CRS_ELAPSED_TIME"].fillna(med_el)

        extra_cols = []
        if train_mode == "full_2019_weighted":
            fl_d = pd.to_datetime(tr["FL_DATE"])
            tr["is_covid_regime"] = ((fl_d >= "2020-03-15") & (fl_d <= "2021-05-31")).astype(np.int8)
            va["is_covid_regime"] = 0
            extra_cols = ["is_covid_regime"]

        cols = roll_feats + extra_cols
        for c in raw_cats:
            tr[c] = tr[c].astype("category")
            va[c] = va[c].astype("category")

        sw = np.ones(len(tr), dtype=np.float32)
        if train_mode == "full_2019_weighted":
            age_days = (pd.Timestamp(tr_e) - pd.to_datetime(tr["FL_DATE"])).dt.days.values
            sw *= np.exp(-np.log(2.0) * age_days / 180.0).astype(np.float32)

        if ao_mode in ("drop", "downweight"):
            ao_dates = detect_ao_storm_dates_train(tr_pl)
            ao_counts.append(len(ao_dates))
            is_ao = np.isin(pd.to_datetime(tr["FL_DATE"]).dt.date.values, list(ao_dates))
            if ao_mode == "drop":
                keep = ~is_ao
                tr = tr.loc[keep].reset_index(drop=True)
                sw = sw[keep]
            else:
                sw[is_ao] *= 0.3

        y_tr = tr["_meta_target"].values
        y_va = va["_meta_target"].values
        spw = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum())) if scale_pos else 1.0

        es_cut = pd.Timestamp(tr_e - timedelta(days=21))
        gap_cut = pd.Timestamp(tr_e - timedelta(days=28))
        fl_tr = pd.to_datetime(tr["FL_DATE"])
        m_itr = fl_tr <= gap_cut
        m_ies = fl_tr >= es_cut

        m_es = lgb.LGBMClassifier(n_estimators=1200, learning_rate=0.05, num_leaves=48, scale_pos_weight=spw, random_state=42, n_jobs=-1, verbose=-1)
        m_es.fit(
            tr.loc[m_itr, cols], y_tr[m_itr], sample_weight=sw[m_itr],
            eval_set=[(tr.loc[m_ies, cols], y_tr[m_ies])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        best_n = max(120, int((m_es.best_iteration_ or 350) * 1.08))
        m_full = lgb.LGBMClassifier(n_estimators=best_n, learning_rate=0.05, num_leaves=48, scale_pos_weight=spw, random_state=42, n_jobs=-1, verbose=-1)
        m_full.fit(tr[cols], y_tr, sample_weight=sw)
        th = find_best_f1_thresh(y_tr, m_full.predict_proba(tr[cols])[:, 1])
        fm.append(eval_fold(y_va, m_full.predict_proba(va[cols])[:, 1], th))
        del tr, va, m_es, m_full
        gc.collect()

    extra = {"ao_days_per_fold": ao_counts} if ao_counts else None
    all_results.append(summarize_results(name, fm, extra))

run_block_a_exp("H1a_Full2019_Naive", df_roll_raw, train_mode="full_2019", ao_mode="keep")
run_block_a_exp("H1b_Full2019_CovidFlag_RecencyW", df_roll_raw, train_mode="full_2019_weighted", ao_mode="keep")
run_block_a_exp("H1c_PostCOVID_12m_Rolling", df_roll_raw, train_mode="post_covid_12m", ao_mode="keep")
run_block_a_exp("H1d_PostCOVID_Expanding", df_roll_raw, train_mode="post_covid_expanding", ao_mode="keep")

h1_cands = [r for r in all_results if r["experiment"].startswith("H1")]
best_h1 = max(h1_cands, key=lambda x: x["pr_auc_mean"])
h1_mode_map = {
    "H1a_Full2019_Naive": "full_2019",
    "H1b_Full2019_CovidFlag_RecencyW": "full_2019_weighted",
    "H1c_PostCOVID_12m_Rolling": "post_covid_12m",
    "H1d_PostCOVID_Expanding": "post_covid_expanding",
}
win_train_mode = h1_mode_map[best_h1["experiment"]]
print(f"\nWinner of H1: {best_h1['experiment']} (PR-AUC={best_h1['pr_auc_mean']:.4f}) -> using {win_train_mode} for H2 & H3!", flush=True)

run_block_a_exp("H2b_Drop_AO_Storms", df_roll_raw, train_mode=win_train_mode, ao_mode="drop")
run_block_a_exp("H2c_Downweight_AO_0.3", df_roll_raw, train_mode=win_train_mode, ao_mode="downweight")
run_block_a_exp("H2d_Winsorize_History_p1_p99", df_roll_win, train_mode=win_train_mode, ao_mode="keep")

run_block_a_exp("H3b_ScalePosWeight_Unbalanced", df_roll_win, train_mode=win_train_mode, ao_mode="keep", scale_pos=True)

with open("artifacts/exp01_results.json", "w") as f:
    json.dump({"winner_h1": best_h1["experiment"], "winner_train_mode": win_train_mode, "results": all_results}, f, indent=2)

print("\nSaved artifacts/exp01_results.json successfully!", flush=True)
