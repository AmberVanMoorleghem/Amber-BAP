
import argparse, json, os, numpy as np, pandas as pd
from datetime import datetime
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error
import joblib

try:
    import lightgbm as lgb
except ImportError as e:
    print("LightGBM is required. Install with: pip install lightgbm")
    raise e

#python train_meals.py --config meals_config.json

def simulate_meals(weekly,generator_daily_csv=None):
    if generator_daily_csv is None:
        raise ValueError("generator_daily_csv pad ontbreekt in de config")

    import pandas as pd
    import numpy as np

    daily = pd.read_csv(generator_daily_csv, parse_dates=["date"])
    daily["ward"] = daily["ward"].astype(str)
    weekly_meals = (
        daily.set_index("date")
             .groupby("ward")
             .resample("W-MON", label="left", closed="left")
             .agg({
                 "meals_needed": "sum",
                 "meals_served": "sum",
                 "beds_total": "first",         
             })
             .reset_index()
             .rename(columns={"date": "week_start"})
    )
    out = weekly.merge(
        weekly_meals[["ward", "week_start", "meals_needed", "meals_served"]],
        on=["ward", "week_start"],
        how="left"
    )
    out["meals_needed"] = np.round(out["meals_needed"]).astype(int)
    return out

def add_features(df, lags, roll_windows):
    df = df.sort_values(['ward','week_start']).copy()
    # observed mpp (consumptie per patiënt per dag)
    denom = np.maximum(df['beds_total'] * df['occ_week'] * 7.0, 1e-6)
    df['mpp_obs'] = df['meals_served'] / denom
    # lags
    for k in lags:
        df[f'meals_lag{k}'] = df.groupby('ward')['meals_served'].shift(k)
        df[f'mpp_lag{k}']   = df.groupby('ward')['mpp_obs'].shift(k)
    # rolls (ensure unique windows)
    for w in sorted(set(roll_windows)):
        df[f'mpp_roll{w}'] = df.groupby('ward')['mpp_obs'].shift(1).rolling(w, min_periods=max(2,w//2)).mean()
        df[f'occ_roll{w}'] = df.groupby('ward')['occ_week' ].shift(1).rolling(w, min_periods=max(2,w//2)).mean()
    # calendar
    df['weekofyear'] = df['week_start'].dt.isocalendar().week.astype(int)
    df['years_since_start'] = (df['week_start'] - df['week_start'].min()).dt.days / 365.25
    return df

def make_targets_and_baseline(df):
    df = df.sort_values(['ward','week_start']).copy()
    df['meals_next'] = df.groupby('ward')['meals_served'].shift(-1)
    # Baseline uses mpp_roll8 specifically
    if 'mpp_roll8' not in df.columns:
        raise ValueError('mpp_roll8 is missing; ensure roll_windows includes 8.')
    df['Baseline'] = df['beds_total'] * df['y_next'] * df['mpp_roll8'] * 7.0
    df['r'] = np.log(np.clip(df['meals_next'], 1, None)) - np.log(np.clip(df['Baseline'], 1, None))
    return df

def temporal_split(df, valid_start, test_start):
    train = df[df['week_start'] < pd.to_datetime(valid_start)]
    valid = df[(df['week_start'] >= pd.to_datetime(valid_start)) & (df['week_start'] < pd.to_datetime(test_start))]
    test  = df[df['week_start'] >= pd.to_datetime(test_start)]
    return train, valid, test

def evaluate_central(y_true, y_pred):
    mae = float(np.mean(np.abs(y_true - y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-6, None)))) * 100.0
    return mae, mape

def main(cfg_path):
    with open(cfg_path, 'r') as f:
        cfg = json.load(f)
    os.makedirs(cfg['out_dir'], exist_ok=True)

    weekly = pd.read_csv(cfg['weekly_input'], parse_dates=['week_start']).sort_values(['ward','week_start'])

    # Simulate meals history for PoC
    df = simulate_meals(weekly, cfg['generator_daily_csv'])

    # Add features (now includes mpp_roll12 if present in roll_windows)
    df = add_features(df, cfg['lags'], cfg['roll_windows'])

    # Targets + Baseline (Baseline uses mpp_roll8; we keep mpp_roll12 as extra feature only)
    df = make_targets_and_baseline(df)

    # Drop rows missing history/target/baseline
    need_cols = [f'mpp_roll{w}' for w in cfg['roll_windows']] + ['y_next','Baseline','meals_next']
    df = df.dropna(subset=need_cols)

    # Feature set
    cat_cols = ['ward', 'weekofyear']  # weekofyear now categorical via OHE
    num_cols = ['beds_total','occ_week','years_since_start'] \
             + [f'mpp_roll{w}' for w in cfg['roll_windows']] \
             + [f'mpp_lag{k}' for k in cfg['lags']] \
             + [f'occ_roll{w}' for w in cfg['roll_windows']] \
             + [f'meals_lag{k}' for k in cfg['lags']]

    # Temporal split
    train, valid, test = temporal_split(df, cfg['splits']['valid_start'], cfg['splits']['test_start'])

    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer

    pre = ColumnTransformer([
        ('ohe', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ], remainder='passthrough')

    Xtr = pre.fit_transform(train[cat_cols + num_cols]); ytr = train['r'].astype(float).values
    Xva = pre.transform(valid[cat_cols + num_cols]);      yva = valid['r'].astype(float).values
    Xte = pre.transform(test[cat_cols + num_cols]);       yte = test['r'].astype(float).values

    def make_lgb_quantile(alpha):
        return lgb.LGBMRegressor(
            objective='quantile',
            alpha=alpha,
            learning_rate=0.05,
            n_estimators=5000,
            num_leaves=63,
            min_data_in_leaf=80,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=1,
            random_state=42
        )

    model_p50 = make_lgb_quantile(0.5)
    model_p90 = make_lgb_quantile(0.9)
    callbacks = [lgb.early_stopping(stopping_rounds=200), lgb.log_evaluation(period=0)]

    model_p50.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=callbacks)
    model_p90.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=callbacks)

    # Map back to meals on test
    B_test = test['Baseline'].values
    r50 = model_p50.predict(Xte, num_iteration=model_p50.best_iteration_)
    r90 = model_p90.predict(Xte, num_iteration=model_p90.best_iteration_)
    y50 = B_test * np.exp(r50)
    y90 = B_test * np.exp(r90)
    y_true = test['meals_next'].values.astype(float)

    # Guardrail
    y50 = np.maximum(y50, B_test)
    y90 = np.maximum(y90, B_test)

    mae50, mape50 = evaluate_central(y_true, y50)
    mae90, mape90 = evaluate_central(y_true, y90)
    coverage_p90 = float(np.mean(y_true <= y90) * 100.0)

    print("Meals Test P50  →  MAE: %.2f   MAPE: %.2f%%" % (mae50, mape50))
    print("Meals Test P90  →  MAE: %.2f   MAPE: %.2f%%   Coverage: %.1f%%" % (mae90, mape90, coverage_p90))

    # Save artifacts
    df.to_csv(os.path.join(cfg['out_dir'], 'weekly_meals.csv'), index=False)
    joblib.dump(pre, os.path.join(cfg['out_dir'], 'preprocessor.pkl'))
    joblib.dump(model_p50, os.path.join(cfg['out_dir'], 'meals_p50.pkl'))
    joblib.dump(model_p90, os.path.join(cfg['out_dir'], 'meals_p90.pkl'))

    manifest = {
        'cat_cols': cat_cols,
        'num_cols': num_cols,
        'date_key': 'week_start',
        'ward_key': 'ward',
        'baseline_formula': 'beds_total * y_next * mpp_roll8 * 7',
        'models': {'p50': 'meals_p50.pkl', 'p90': 'meals_p90.pkl'},
        'preprocessor': 'preprocessor.pkl',
        'weekly_file': 'weekly_meals.csv'
    }
    with open(os.path.join(cfg['out_dir'], 'feature_manifest_meals.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()
    main(args.config)
