
import argparse
import json
import os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
from sklearn.base import clone
import joblib

try:
    import lightgbm as lgb
except ImportError as e:
    print("LightGBM is required. Install with: pip install lightgbm")
    raise e
from lightgbm import early_stopping, log_evaluation

#python train_occupancy.py --config occupancy_config.json  

def year_week(dt):
    iso = dt.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"

def build_weekly(df, date_col, ward_col, occupancy_col, beds_col):
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([ward_col, date_col])
    weekly = (
        df.set_index(date_col)
          .groupby(ward_col)
          .resample("W-MON", label="left", closed="left")
          .agg({
              occupancy_col: "mean",
              beds_col: "first"
          })
          .rename(columns={occupancy_col: "occ_week", beds_col: "beds_total"})
          .reset_index()
    )
    weekly = weekly.rename(columns={date_col: "week_start"})
    weekly["year"] = weekly["week_start"].dt.isocalendar().year.astype(int)
    weekly["weekofyear"] = weekly["week_start"].dt.isocalendar().week.astype(int)
    weekly["years_since_start"] = (weekly["week_start"] - weekly["week_start"].min()).dt.days / 365.25
    return weekly

def add_lags_rolls(weekly, ward_col, lags, roll_windows):
    df = weekly.copy()
    df = df.sort_values([ward_col, "week_start"])
    for k in lags:
        df[f"occ_lag{k}"] = df.groupby(ward_col)["occ_week"].shift(k)
    for w in roll_windows:
        df[f"occ_roll{w}"] = df.groupby(ward_col)["occ_week"].shift(1).rolling(w, min_periods=max(2, w//2)).mean()
    return df

def make_targets(df, ward_col):
    df = df.sort_values([ward_col, "week_start"]).copy()
    df["y_next"] = df.groupby(ward_col)["occ_week"].shift(-1)
    return df

def temporal_split(df, valid_start, test_start):
    train = df[df["week_start"] < pd.to_datetime(valid_start)]
    valid = df[(df["week_start"] >= pd.to_datetime(valid_start)) & (df["week_start"] < pd.to_datetime(test_start))]
    test  = df[df["week_start"] >= pd.to_datetime(test_start)]
    return train, valid, test

def make_lgb_quantile(alpha):
    return lgb.LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        learning_rate=0.05,
        n_estimators=1500,
        num_leaves=63,
        min_data_in_leaf=80,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        random_state=42
    )

def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-6, None)))) * 100.0
    return mae, mape

def main(cfg_path):
    with open(cfg_path, "r") as f:
        cfg = json.load(f)
    os.makedirs(cfg["out_dir"], exist_ok=True)

    # Load and weekly aggregate
    df = pd.read_csv(cfg["input_csv"])
    weekly = build_weekly(df, cfg["date_col"], cfg["ward_col"], cfg["occupancy_col"], cfg["beds_col"])

    # Features
    weekly = add_lags_rolls(weekly, cfg["ward_col"], cfg["lags"], cfg["roll_windows"])
    weekly = make_targets(weekly, cfg["ward_col"])

    # Drop rows without sufficient history or target
    need_cols = [f"occ_lag{k}" for k in cfg["lags"]] + [f"occ_roll{w}" for w in cfg["roll_windows"]]
    weekly = weekly.dropna(subset=need_cols + ["y_next"])

    # Build feature list
    cat_cols = [cfg["ward_col"], "weekofyear"]
    num_cols = ["beds_total", "occ_week", "years_since_start"] + need_cols + [f"occ_roll{w}" for w in cfg["roll_windows"]]

    X = weekly[cat_cols + num_cols].copy()
    y = weekly["y_next"].astype(float)

    # Temporal split
    train, valid, test = temporal_split(weekly, cfg["valid_start"], cfg["test_start"])
    X_train = train[cat_cols + num_cols]; y_train = train["y_next"].astype(float)
    X_valid = valid[cat_cols + num_cols]; y_valid = valid["y_next"].astype(float)
    X_test  = test[cat_cols + num_cols];  y_test  = test["y_next"].astype(float)

    # Preprocess: One-Hot encode ward
    pre = ColumnTransformer([
        ("ohe", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ], remainder="passthrough")

    # Models for P50 and P90
    model_p50 = Pipeline([("pre", pre), ("lgb", make_lgb_quantile(0.5))])
    model_p90 = Pipeline([("pre", pre), ("lgb", make_lgb_quantile(0.9))])

    pre_es = clone(pre).fit(X_train)

    X_tr_es = pre_es.transform(X_train)
    X_val_es = pre_es.transform(X_valid)

    lgb50_es = make_lgb_quantile(0.5)
    lgb90_es = make_lgb_quantile(0.9)

    lgb50_es.fit(
        X_tr_es, y_train,
        eval_set=[(X_val_es, y_valid)],
        callbacks=[early_stopping(200), log_evaluation(-1)]
    )
    best_it_50 = int(getattr(lgb50_es, "best_iteration_", lgb50_es.n_estimators))

    lgb90_es.fit(
        X_tr_es, y_train,
        eval_set=[(X_val_es, y_valid)],
        callbacks=[early_stopping(200), log_evaluation(-1)]
    )
    best_it_90 = int(getattr(lgb90_es, "best_iteration_", lgb90_es.n_estimators))

    X_trv = pd.concat([X_train, X_valid], axis=0)
    y_trv = pd.concat([y_train, y_valid], axis=0)

    model_p50.set_params(lgb__n_estimators=best_it_50)
    model_p50.fit(X_trv, y_trv)   

    model_p90.set_params(lgb__n_estimators=best_it_90)
    model_p90.fit(X_trv, y_trv)

    y50 = np.clip(model_p50.predict(X_test), 0.0, 1.0)
    y90 = np.clip(model_p90.predict(X_test), 0.0, 1.0)
    mae50, mape50 = evaluate(y_test, y50)
    mae90, mape90 = evaluate(y_test, y90)
    print("Test P50  →  MAE: %.4f   MAPE: %.2f%%" % (mae50, mape50))
    print("Test P90  →  MAE: %.4f   MAPE: %.2f%%" % (mae90, mape90))

    # Save artifacts
    weekly.to_csv(os.path.join(cfg["out_dir"], "weekly_occupancy.csv"), index=False)
    joblib.dump(model_p50, os.path.join(cfg["out_dir"], "occupancy_p50.pkl"))
    joblib.dump(model_p90, os.path.join(cfg["out_dir"], "occupancy_p90.pkl"))

    manifest = {
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "lags": cfg["lags"],
        "roll_windows": cfg["roll_windows"],
        "date_key": "week_start",
        "ward_key": cfg["ward_col"],
        "target": "y_next",
        "weekly_csv": "weekly_occupancy.csv",
        "models": {"p50": "occupancy_p50.pkl", "p90": "occupancy_p90.pkl"}
    }
    with open(os.path.join(cfg["out_dir"], "feature_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)
