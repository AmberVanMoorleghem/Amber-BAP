import os, json, joblib, numpy as np, pandas as pd

A_DIR = "../stage_A/occ_models"
B_DIR = "../stage_B/meals_models"

# Load artifacts
occ_weekly = pd.read_csv(os.path.join(A_DIR, "weekly_occupancy.csv"), parse_dates=["week_start"])
with open(os.path.join(A_DIR, "feature_manifest.json")) as f: manA = json.load(f)
occ_p50 = joblib.load(os.path.join(A_DIR, "occupancy_p50.pkl"))
occ_p90 = joblib.load(os.path.join(A_DIR, "occupancy_p90.pkl"))
preA = occ_p50.named_steps["pre"]  

weeklyB = pd.read_csv(os.path.join(B_DIR, "weekly_meals.csv"), parse_dates=["week_start"])
with open(os.path.join(B_DIR, "feature_manifest_meals.json")) as f: manB = json.load(f)
preB = joblib.load(os.path.join(B_DIR, "preprocessor.pkl"))
m50 = joblib.load(os.path.join(B_DIR, "meals_p50.pkl"))
m90 = joblib.load(os.path.join(B_DIR, "meals_p90.pkl"))

# Kies testwindow (zelfde als in train_meals.py)
test = weeklyB[weeklyB["split"] == "test"].copy() if "split" in weeklyB.columns else weeklyB.groupby("ward").tail(20).copy()

for df in (occ_weekly, test):
    if "weekofyear" not in df: df["weekofyear"] = df["week_start"].dt.isocalendar().week.astype(int)
    if "years_since_start" not in df:
        df["years_since_start"] = (df["week_start"] - df["week_start"].min()).dt.days / 365.25

# Stage A features
if hasattr(preA, "feature_names_in_"):
    colsA = list(preA.feature_names_in_)
else:
    colsA = [manA.get("ward_key","ward"), "beds_total", "occ_week", "weekofyear", "years_since_start"] \
            + [f"occ_lag{k}" for k in manA.get("lags",[])] + [f"occ_roll{w}" for w in manA.get("roll_windows",[])]

XA = test[colsA]
yA50 = np.clip(occ_p50.predict(XA), 0.0, 1.0)
yA90 = np.clip(occ_p90.predict(XA), 0.0, 1.0)

def eval_with(yA, model):
    tmp = test.copy()
    tmp["y_next"] = yA
    if "mpp_roll8" not in tmp: raise RuntimeError("mpp_roll8 ontbreekt; train Stage B met roll_windows incl. 8.")
    tmp["Baseline"] = tmp["beds_total"] * tmp["y_next"] * tmp["mpp_roll8"] * 7.0
    # Stage B features
    if hasattr(preB, "feature_names_in_"):
        colsB = list(preB.feature_names_in_)
    else:
        colsB = manB["cat_cols"] + manB["num_cols"]
    XB = preB.transform(tmp[colsB])
    rhat = model.predict(XB)
    pred = np.maximum(tmp["Baseline"].values * np.exp(rhat), tmp["Baseline"].values)
    true = tmp["meals_next"].values.astype(float)  # Optie B: dit is nu 'served next week'
    mae = float(np.mean(np.abs(true - pred)))
    mape = float(np.mean(np.abs((true - pred) / np.clip(np.abs(true), 1e-6, None)))) * 100.0
    return mae, mape, pred, true

mae50, mape50, p50, y = eval_with(yA50, m50)
mae90, mape90, p90, _ = eval_with(yA90, m90)
coverage90 = float(np.mean(y <= p90) * 100.0)

print(f"E2E P50 → MAE {mae50:.2f} | MAPE {mape50:.2f}%")
print(f"E2E P90 → MAE {mae90:.2f} | MAPE {mape90:.2f}% | Coverage {coverage90:.1f}%")
