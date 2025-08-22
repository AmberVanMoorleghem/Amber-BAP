import os
import json
import argparse
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd


def load_stage_a(occ_dir):
    weekly_path = os.path.join(occ_dir, "weekly_occupancy.csv")
    man_path = os.path.join(occ_dir, "feature_manifest.json")
    p50_path = os.path.join(occ_dir, "occupancy_p50.pkl")
    p90_path = os.path.join(occ_dir, "occupancy_p90.pkl")
    weekly = pd.read_csv(weekly_path, parse_dates=["week_start"]).sort_values(["ward", "week_start"])
    with open(man_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    p50 = joblib.load(p50_path)
    p90 = joblib.load(p90_path)
    return weekly, manifest, p50, p90


def load_stage_b(meals_dir):
    weekly_path = os.path.join(meals_dir, "weekly_meals.csv")
    man_path = os.path.join(meals_dir, "feature_manifest_meals.json")
    pre_path = os.path.join(meals_dir, "preprocessor.pkl")
    p50_path = os.path.join(meals_dir, "meals_p50.pkl")
    p90_path = os.path.join(meals_dir, "meals_p90.pkl")
    weekly_meals = pd.read_csv(weekly_path, parse_dates=["week_start"]).sort_values(["ward", "week_start"])
    with open(man_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    pre = joblib.load(pre_path)
    p50 = joblib.load(p50_path)
    p90 = joblib.load(p90_path)
    return weekly_meals, manifest, pre, p50, p90


def load_recipes(recipes_path):
    with open(recipes_path, "r", encoding="utf-8") as f:
        return json.load(f)


def explode_ingredients(recipe_key, recipes_data):
    ing_map = recipes_data[recipe_key]["ingredients"]
    rows = []
    for k, qty_per_portion in ing_map.items():
        if "_" in k:
            *name_parts, unit = k.split("_")
            name = "_".join(name_parts)
        else:
            name, unit = k, "st"
        rows.append((name, unit, qty_per_portion))
    return rows


def ensure_calendar_cols(df):
    if "weekofyear" not in df.columns and "week_start" in df.columns:
        df["weekofyear"] = df["week_start"].dt.isocalendar().week.astype(int)
    if "years_since_start" not in df.columns and "week_start" in df.columns:
        df["years_since_start"] = (df["week_start"] - df["week_start"].min()).dt.days / 365.25
    return df


def select_columns_like_fit(preprocessor, df, fallback_cols):
    if hasattr(preprocessor, "feature_names_in_"):
        cols = list(preprocessor.feature_names_in_)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise RuntimeError(f"Input DataFrame mist kolommen die tijdens fit aanwezig waren: {missing}")
        return df[cols].copy()
    else:
        # Fallback: use provided list
        missing = [c for c in fallback_cols if c not in df.columns]
        if missing:
            raise RuntimeError(f"Input DataFrame mist fallback-kolommen: {missing}")
        return df[fallback_cols].copy()


def main(args):
    # Load artifacts 
    occ_weekly, occ_manifest, occ_p50, occ_p90 = load_stage_a(args.occ_dir)
    meals_weekly, meals_manifest, pre_meals, meals_p50, meals_p90 = load_stage_b(args.meals_dir)
    recipes_data = load_recipes(args.recipes)

    # Last available week per ward
    ward_key = occ_manifest.get("ward_key", "ward")
    last_occ = occ_weekly.groupby(ward_key).tail(1).copy()
    last_meals = meals_weekly.groupby("ward").tail(1).copy()

    # Ensure calendar helper cols exist
    last_occ = ensure_calendar_cols(last_occ)
    last_meals = ensure_calendar_cols(last_meals)

    # Stage A: predict next-week occupancy (P50/P90)
    pre_a = occ_p50.named_steps.get("pre")
    if pre_a is None:
        raise RuntimeError("Kon de preprocessor 'pre' niet vinden in Stage A pipeline. Pas de key aan indien nodig.")

    # Fallback columns if feature_names_in_ is unavailable (rare)
    lags = occ_manifest.get("lags", [])
    rolls = occ_manifest.get("roll_windows", [])
    fallback_cols_a = [ward_key, "beds_total", "occ_week", "weekofyear", "years_since_start"] \
                      + [f"occ_lag{k}" for k in lags] + [f"occ_roll{w}" for w in rolls]

    X_last_a = select_columns_like_fit(pre_a, last_occ, fallback_cols_a)
    occ_pred_p50 = np.clip(occ_p50.predict(X_last_a), 0.0, 1.0)
    occ_pred_p90 = np.clip(occ_p90.predict(X_last_a), 0.0, 1.0)
    occ_next = occ_pred_p90 if args.quantile.upper() == "P90" else occ_pred_p50

    # Stage B: predict next-week meals (consumption) per ward
    meals_rows = []
    for i, r in last_meals.iterrows():
        rr = r.copy()
        rr["y_next"] = float(occ_next[last_meals.index.get_loc(i)])
        if "mpp_roll8" not in rr:
            raise RuntimeError("mpp_roll8 ontbreekt in weekly_meals.csv. Train Stage B opnieuw met roll_windows inclusief 8.")

        rr["Baseline"] = rr["beds_total"] * rr["y_next"] * rr["mpp_roll8"] * 7.0
        meals_rows.append(rr)

    pred_input_df = pd.DataFrame(meals_rows).reset_index(drop=True)
    pred_input_df = ensure_calendar_cols(pred_input_df)

    fallback_cols_b = meals_manifest.get("cat_cols", []) + meals_manifest.get("num_cols", [])
    X_b = select_columns_like_fit(pre_meals, pred_input_df, fallback_cols_b)
    X_b_tr = pre_meals.transform(X_b)

    # Choose quantile model
    if args.quantile.upper() == "P90":
        rhat = meals_p90.predict(X_b_tr)
    else:
        rhat = meals_p50.predict(X_b_tr)

    B = pred_input_df["Baseline"].values.astype(float)
    meals_pred = np.maximum(B * np.exp(rhat), B)

    meals_next_df = pd.DataFrame({
        "ward": pred_input_df["ward"].values,
        "meals_week_total": meals_pred
    })

    # Stage C: build 7-day menu & explode ingredients 
    meals_total = meals_next_df["meals_week_total"].sum()
    dinner_portions_week = max(0.0, float(meals_total) * float(args.dinner_share))
    portions_per_day = dinner_portions_week / 7.0

    weekstart = (last_occ["week_start"].max() + pd.Timedelta(days=7)).date()
    weekdagen = ["Maandag", "Dinsdag", "Woensdag", "Donderdag", "Vrijdag", "Zaterdag", "Zondag"]
    recipe_names = list(recipes_data.keys())
    if not recipe_names:
        raise RuntimeError("recipes.json bevat geen recepten.")

    menu_rows = []
    for i in range(7):
        recipe = recipe_names[i % len(recipe_names)]
        datum = weekstart + pd.Timedelta(days=i)
        menu_rows.append({
            "date": pd.to_datetime(datum),
            "weekday": weekdagen[i],
            "recipe": recipe,
            "dinner_servings": portions_per_day
        })
    menu_df = pd.DataFrame(menu_rows)

    recs = []
    for _, row in menu_df.iterrows():
        ings = explode_ingredients(row["recipe"], recipes_data)
        servings = row["dinner_servings"]
        for name, unit, qpp in ings:
            qty_raw = servings * qpp 
            qty = int(np.ceil(qty_raw))
            recs.append({
                "date": row["date"],
                "weekday": row["weekday"],
                "recipe": row["recipe"],
                "ingredient": name,
                "unit": unit,
                "quantity": qty
            })

    daily_df = (pd.DataFrame(recs)
                .sort_values(["date", "recipe", "ingredient"])
                .reset_index(drop=True))

    weekly_df = (daily_df.groupby(["ingredient", "unit"])["quantity"].sum()
                 .reset_index()
                 .rename(columns={"quantity": "qty_week"})
                 .sort_values("qty_week", ascending=False))

    os.makedirs(args.out, exist_ok=True)
    daily_path = os.path.join(args.out, "ingredients_next_week_daily.csv")
    weekly_path = os.path.join(args.out, "ingredients_next_week_weekly.csv")
    menu_path = os.path.join(args.out, "menu_next_week.csv")
    link_path = os.path.join(args.out, "stageC_link_A_B_per_ward.csv")

    daily_df.to_csv(daily_path, index=False)
    weekly_df.to_csv(weekly_path, index=False)
    menu_df.to_csv(menu_path, index=False)
    meals_next_df.to_csv(link_path, index=False)

    print(f"Saved: {daily_path}, {weekly_path}, {menu_path}, {link_path}")
    print(f"Dinner portions (week): {int(np.ceil(dinner_portions_week))}, per day: {int(np.ceil(portions_per_day))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Infer next-week ingredients from Stage A/B artifacts and recipes.")
    ap.add_argument("--occ_dir", type=str, default="../stage_A/occ_models", help="Path to Stage A artifacts dir")
    ap.add_argument("--meals_dir", type=str, default="../stage_B/meals_models", help="Path to Stage B artifacts dir")
    ap.add_argument("--recipes", type=str, default="../../data/recipes/recipes.json", help="Path to recipes.json")
    ap.add_argument("--quantile", type=str, choices=["P50", "P90"], default="P50", help="Which meals quantile to use")
    ap.add_argument("--dinner_share", type=float, default=0.33, help="Share of total meals that are dinner")
    ap.add_argument("--out", type=str, default="../../data/results", help="Output dir for CSVs")
    args = ap.parse_args()
    main(args)
