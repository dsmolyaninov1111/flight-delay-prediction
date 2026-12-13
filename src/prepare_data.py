import os
from pathlib import Path
import polars as pl
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATA_PATH = DATA_DIR / "flights_sample_3m.csv"
OUT_DIR = DATA_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

STATE_STD_TZ = {
    "ME": -5, "NH": -5, "VT": -5, "MA": -5, "RI": -5, "CT": -5, "NY": -5, "NJ": -5,
    "PA": -5, "DE": -5, "MD": -5, "DC": -5, "VA": -5, "WV": -5, "NC": -5, "SC": -5,
    "GA": -5, "FL": -5, "OH": -5, "MI": -5, "IN": -5, "KY": -5,
    "TN": -6, "AL": -6, "MS": -6, "IL": -6, "WI": -6, "MN": -6, "IA": -6, "MO": -6,
    "AR": -6, "LA": -6, "ND": -6, "SD": -6, "NE": -6, "KS": -6, "OK": -6, "TX": -6,
    "MT": -7, "WY": -7, "CO": -7, "NM": -7, "AZ": -7, "UT": -7, "ID": -7,
    "WA": -8, "OR": -8, "CA": -8, "NV": -8,
    "AK": -9, "HI": -10, "PR": -4, "VI": -4, "TT": 10, "GU": 10, "AS": -11,
}

print("Reading raw CSV with Polars...", flush=True)
df = pl.read_csv(DATA_PATH, try_parse_dates=True)
print(f"Loaded {len(df):,} rows x {len(df.columns)} cols", flush=True)

df = df.with_columns([
    pl.when(pl.col("CRS_DEP_TIME") == 2400).then(0).otherwise(pl.col("CRS_DEP_TIME")).cast(pl.Int16).alias("CRS_DEP_TIME"),
    pl.when(pl.col("CRS_ARR_TIME") == 2400).then(0).otherwise(pl.col("CRS_ARR_TIME")).cast(pl.Int16).alias("CRS_ARR_TIME"),
    pl.col("ORIGIN_CITY").str.split(", ").list.last().alias("ORIGIN_STATE"),
    pl.col("DEST_CITY").str.split(", ").list.last().alias("DEST_STATE"),
])

df = df.with_columns([
    ((pl.col("CRS_DEP_TIME") // 100) * 60 + (pl.col("CRS_DEP_TIME") % 100)).cast(pl.Int32).alias("_dep_min"),
    ((pl.col("CRS_ARR_TIME") // 100) * 60 + (pl.col("CRS_ARR_TIME") % 100)).cast(pl.Int32).alias("_arr_min"),
    pl.col("ORIGIN_STATE").replace_strict(STATE_STD_TZ, default=-6).cast(pl.Int8).alias("_orig_tz_init"),
    pl.col("DEST_STATE").replace_strict(STATE_STD_TZ, default=-6).cast(pl.Int8).alias("_dest_tz_init"),
])

pre_cv = df.filter(
    (pl.col("FL_DATE") <= pl.date(2021, 5, 31)) & pl.col("CRS_ELAPSED_TIME").is_not_null()
).with_columns([
    (pl.col("_arr_min") - pl.col("_dep_min") - pl.col("CRS_ELAPSED_TIME")).alias("_raw_diff"),
])
pre_cv = pre_cv.with_columns([
    pl.when(pl.col("_raw_diff") < -720).then(pl.col("_raw_diff") + 1440)
      .when(pl.col("_raw_diff") > 720).then(pl.col("_raw_diff") - 1440)
      .otherwise(pl.col("_raw_diff"))
      .alias("_wrapped_diff")
])
pre_cv = pre_cv.with_columns([
    ((pl.col("_wrapped_diff") / 60.0).round(0).cast(pl.Int8)).alias("_obs_tz_diff"),
    (pl.col("_dest_tz_init") - (pl.col("_wrapped_diff") / 60.0).round(0).cast(pl.Int8)).alias("_est_orig_tz"),
])

airport_tz = (
    pre_cv.group_by(["ORIGIN", "ORIGIN_STATE"])
    .agg([
        pl.col("_est_orig_tz").median().round(0).cast(pl.Int8).alias("tz_est"),
        pl.col("_orig_tz_init").first().alias("tz_state"),
        pl.len().alias("n"),
    ])
)
all_airports = (
    df.select([pl.col("ORIGIN").alias("AIRPORT"), pl.col("ORIGIN_STATE").alias("STATE")]).unique()
    .join(airport_tz.select([pl.col("ORIGIN").alias("AIRPORT"), "tz_est"]), on="AIRPORT", how="left")
    .with_columns(
        pl.coalesce([
            pl.col("tz_est"),
            pl.col("STATE").replace_strict(STATE_STD_TZ, default=-6).cast(pl.Int8),
        ]).clip(-11, 12).cast(pl.Int8).alias("TZ")
    )
)
tz_map = dict(zip(all_airports["AIRPORT"].to_list(), all_airports["TZ"].to_list()))
print(f"Mapped timezones for {len(tz_map)} airports. Sample: ATL={tz_map.get('ATL')}, ORD={tz_map.get('ORD')}, DEN={tz_map.get('DEN')}, LAX={tz_map.get('LAX')}, HNL={tz_map.get('HNL')}, SJU={tz_map.get('SJU')}", flush=True)

df = df.with_columns([
    pl.col("ORIGIN").replace_strict(tz_map, default=-6).cast(pl.Int8).alias("ORIGIN_TZ"),
    pl.col("DEST").replace_strict(tz_map, default=-6).cast(pl.Int8).alias("DEST_TZ"),
])

sched_panel = (
    df.with_columns([
        (pl.col("CRS_DEP_TIME") // 100).clip(0, 23).cast(pl.Int8).alias("dep_hour"),
        (pl.col("CRS_ARR_TIME") // 100).clip(0, 23).cast(pl.Int8).alias("arr_hour"),
        pl.col("CANCELLED").fill_null(0).cast(pl.Int32).alias("_c"),
        pl.col("DIVERTED").fill_null(0).cast(pl.Int32).alias("_d"),
    ])
    .group_by(["FL_DATE", "dep_hour", "arr_hour", "ORIGIN", "DEST", "AIRLINE_CODE"])
    .agg([
        pl.len().cast(pl.Int32).alias("n_sched_flights"),
        pl.col("_c").sum().cast(pl.Int32).alias("_meta_n_cancelled"),
        pl.col("_d").sum().cast(pl.Int32).alias("_meta_n_diverted"),
    ])
    .sort(["FL_DATE", "dep_hour", "ORIGIN", "DEST", "AIRLINE_CODE"])
)
sched_out = os.path.join(OUT_DIR, "raw_schedule_and_disruptions.parquet")
sched_panel.write_parquet(sched_out, compression="zstd")
print(f"Saved {sched_out}: {len(sched_panel):,} rows, {os.path.getsize(sched_out)/1e6:.2f} MB", flush=True)

base_date = pl.date(2019, 1, 1)
completed = (
    df.filter(pl.col("ARR_DELAY").is_not_null())
    .with_columns([
        (pl.col("FL_DATE") - base_date).dt.total_days().cast(pl.Int32).alias("_day_idx"),
        (pl.col("ARR_DELAY") >= 15).cast(pl.Int8).alias("_meta_target"),
        pl.col("ARR_DELAY").cast(pl.Float32).alias("_meta_arr_delay"),
        pl.col("DEP_DELAY").cast(pl.Float32).alias("_meta_dep_delay"),
    ])
    .with_columns([
        (pl.col("_day_idx").cast(pl.Int64) * 1440 + pl.col("_dep_min").cast(pl.Int64) - pl.col("ORIGIN_TZ").cast(pl.Int64) * 60).alias("_meta_sched_dep_utc_min"),
    ])
    .with_columns([
        (
            pl.col("_meta_sched_dep_utc_min")
            + pl.coalesce([pl.col("CRS_ELAPSED_TIME"), pl.col("DISTANCE") / 7.5 + 25.0]).round(0).cast(pl.Int64)
        ).alias("_meta_sched_arr_utc_min"),
    ])
    .with_columns([
        (pl.col("_meta_sched_arr_utc_min") + pl.col("_meta_arr_delay").round(0).cast(pl.Int64)).alias("_meta_act_arr_utc_min"),
        (
            (pl.col("_arr_min") < pl.col("_dep_min"))
            | ((pl.col("_dep_min").cast(pl.Float32) + pl.coalesce([pl.col("CRS_ELAPSED_TIME"), pl.col("DISTANCE") / 7.5 + 25.0]) + pl.col("_meta_arr_delay")) >= 1440.0)
        ).alias("_meta_crosses_midnight"),
    ])
    .select([
        "FL_DATE",
        "AIRLINE_CODE",
        pl.col("FL_NUMBER").cast(pl.Int32),
        "ORIGIN",
        "ORIGIN_STATE",
        "DEST",
        "DEST_STATE",
        "ORIGIN_TZ",
        "DEST_TZ",
        "CRS_DEP_TIME",
        "CRS_ARR_TIME",
        pl.col("CRS_ELAPSED_TIME").cast(pl.Float32),
        pl.col("DISTANCE").cast(pl.Float32),
        "_meta_target",
        "_meta_arr_delay",
        "_meta_dep_delay",
        "_meta_sched_dep_utc_min",
        "_meta_sched_arr_utc_min",
        "_meta_act_arr_utc_min",
        "_meta_crosses_midnight",
    ])
    .sort(["FL_DATE", "CRS_DEP_TIME", "AIRLINE_CODE", "FL_NUMBER"])
)

comp_out = os.path.join(OUT_DIR, "flights_completed.parquet")
completed.write_parquet(comp_out, compression="zstd")
print(f"Saved {comp_out}: {len(completed):,} rows, {os.path.getsize(comp_out)/1e6:.2f} MB", flush=True)
print("Target positive rate:", completed["_meta_target"].mean(), "| crosses_midnight rate:", completed["_meta_crosses_midnight"].mean())
