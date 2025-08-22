
import os
import json
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# command to run: python -m streamlit run app_streamlit.py

st.set_page_config(page_title="Ziekenhuis Maaltijd- en Inkoopplanning", page_icon="🍽️", layout="centered")

# ========================
# Header
# ========================
st.title("🍽️ Ziekenhuis Maaltijd- en Inkoopplanning (Volgende Week)")
st.caption("Stage A (bezetting) ➜ Stage B (maaltijden) ➜ Stage C (ingrediënten). Alle data wordt automatisch geladen uit je artifact-mappen.")

# ========================
# Sidebar (paden naar artifacts)
# ========================
st.sidebar.header("Instellingen")
occ_dir = st.sidebar.text_input("Stage A map (artifacts)", value="../models/stage_A/occ_models")
meals_dir = st.sidebar.text_input("Stage B map (artifacts)", value="../models/stage_B/meals_models")
recipes_path = st.sidebar.text_input("Pad naar recipes.json", value="../data/recipes/recipes.json")

# ========================
# Helpers: laden van artifacts
# ========================
@st.cache_resource(show_spinner=False)
def load_stage_a(occ_dir):
    weekly_path = os.path.join(occ_dir, "weekly_occupancy.csv")
    man_path = os.path.join(occ_dir, "feature_manifest.json")
    p50_path = os.path.join(occ_dir, "occupancy_p50.pkl")
    p90_path = os.path.join(occ_dir, "occupancy_p90.pkl")
    if not all(os.path.exists(p) for p in [weekly_path, man_path, p50_path, p90_path]):
        return None
    weekly = pd.read_csv(weekly_path, parse_dates=["week_start"]).sort_values(["ward","week_start"])
    with open(man_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    p50 = joblib.load(p50_path)
    p90 = joblib.load(p90_path)
    return weekly, manifest, p50, p90

@st.cache_resource(show_spinner=False)
def load_stage_b(meals_dir):
    weekly_path = os.path.join(meals_dir, "weekly_meals.csv")
    man_path = os.path.join(meals_dir, "feature_manifest_meals.json")
    pre_path = os.path.join(meals_dir, "preprocessor.pkl")
    p50_path = os.path.join(meals_dir, "meals_p50.pkl")
    p90_path = os.path.join(meals_dir, "meals_p90.pkl")
    if not all(os.path.exists(p) for p in [weekly_path, man_path, pre_path, p50_path, p90_path]):
        return None
    weekly_meals = pd.read_csv(weekly_path, parse_dates=["week_start"]).sort_values(["ward","week_start"])
    with open(man_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    pre = joblib.load(pre_path)
    m50 = joblib.load(p50_path)
    m90 = joblib.load(p90_path)
    return weekly_meals, manifest, pre, m50, m90

def load_recipes(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

a = load_stage_a(occ_dir)
b = load_stage_b(meals_dir)

if not a or not b:
    st.warning("⚠️ Vereiste artifacts niet gevonden. Train Stage A en Stage B of controleer de paden."
               "Verwacht:"
               f"- {occ_dir}/weekly_occupancy.csv, feature_manifest.json, occupancy_p50.pkl, occupancy_p90.pkl"
               f"- {meals_dir}/weekly_meals.csv, feature_manifest_meals.json, preprocessor.pkl, meals_p50.pkl, meals_p90.pkl")
    st.stop()

weekly_occ, occ_manifest, occ_p50, occ_p90 = a
weekly_meals, meals_manifest, pre_meals, meals_p50, meals_p90 = b

# ========================
# Keuze afdeling + historie
# ========================
wards = sorted(weekly_occ["ward"].unique().tolist())
ward = st.selectbox("Afdeling", wards, index=0)

toon_historiek = st.checkbox("Toon historiek (laatste 12 weken)", value=True)

hist_occ = weekly_occ[weekly_occ["ward"]==ward].sort_values("week_start")
hist_meals = weekly_meals[weekly_meals["ward"]==ward].sort_values("week_start")
last_occ = hist_occ.iloc[-1]
last_meals_row = hist_meals.iloc[-1].copy()

# ========================
# Stage A voorspelling: bezetting volgende week
# ========================
X_occ_cols = occ_manifest["cat_cols"] + occ_manifest["num_cols"]
X_occ = pd.DataFrame([last_occ[X_occ_cols].values], columns=X_occ_cols)
occ_model_p50 = float(occ_p50.predict(X_occ)[0])
occ_model_p90 = float(occ_p90.predict(X_occ)[0])

handmatig = st.checkbox("Handmatige bezetting invullen (override)", value=False)
if handmatig:
    manual_occ = st.slider("Handmatige bezetting volgende week (%)", min_value=50, max_value=100, value=int(round(occ_model_p50*100)), step=1)
    occ_next_p50 = manual_occ / 100.0
    occ_next_p90 = manual_occ / 100.0
else:
    occ_next_p50 = occ_model_p50
    occ_next_p90 = occ_model_p90

next_week_start = (last_occ["week_start"] + timedelta(days=7)).date()

# ========================
# Stage B voorspelling: maaltijden volgende week
# ========================
feature_cols = meals_manifest["cat_cols"] + meals_manifest["num_cols"]

row_p50 = last_meals_row.copy()
row_p50["y_next"] = occ_next_p50
if "mpp_roll8" not in row_p50:
    st.error("mpp_roll8 ontbreekt in weekly_meals.csv. Train Stage B opnieuw.")
    st.stop()
row_p50["Baseline"] = row_p50["beds_total"] * row_p50["y_next"] * row_p50["mpp_roll8"] * 7.0
X_meals_p50 = pd.DataFrame([row_p50[feature_cols].values], columns=feature_cols)
X_meals_p50_tr = pre_meals.transform(X_meals_p50)
r50 = float(meals_p50.predict(X_meals_p50_tr)[0])
meals_pred_p50 = max(row_p50["Baseline"] * np.exp(r50), row_p50["Baseline"])

row_p90 = last_meals_row.copy()
row_p90["y_next"] = occ_next_p90
row_p90["Baseline"] = row_p90["beds_total"] * row_p90["y_next"] * row_p90["mpp_roll8"] * 7.0
X_meals_p90 = pd.DataFrame([row_p90[feature_cols].values], columns=feature_cols)
X_meals_p90_tr = pre_meals.transform(X_meals_p90)
r90 = float(meals_p90.predict(X_meals_p90_tr)[0])
meals_pred_p90 = max(row_p90["Baseline"] * np.exp(r90), row_p90["Baseline"])

# ========================
# UI output: cijfers
# ========================
st.subheader(f"Volgende week vanaf: {next_week_start}")
c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Bezetting P50", f"{occ_next_p50:.1%}")
with c2:
    st.metric("Maaltijden P50", f"{int(round(meals_pred_p50))}")
with c3:
    st.metric("Maaltijden P90 (veilig)", f"{int(round(meals_pred_p90))}")

st.caption(f"Baselines: P50={int(round(row_p50['Baseline']))}, P90={int(round(row_p90['Baseline']))}")

if toon_historiek:
    tail_occ = hist_occ.tail(12)
    tail_meals = hist_meals.tail(12)
    st.write("Bezetting (laatste 12 weken)")
    st.line_chart(tail_occ.set_index("week_start")["occ_week"])
    st.write("Maaltijden (laatste 12 weken)")
    _meals_hist = tail_meals.set_index("week_start")[["meals_needed","meals_served"]]
    st.line_chart(_meals_hist)
    st.caption("Historiek toont zowel *meals_needed* (gevraagd) als *meals_served* (geconsumeerd).")

st.markdown("---")

# =========================
# Stage C — Inkoopplanning
# =========================
st.markdown("## 🛒 Stage C — Inkoopplanning (ingrediënten)")
tab = st.tabs(["Inkoopplanning"])[0]

with tab:
    st.caption("Gebaseerd op de **Stage A/B** voorspellingen hierboven. Kies scenario en parameters; ingrediënten en menu worden automatisch berekend.")

    colA, colB, colC = st.columns(3)
    with colA:
        quantile = st.selectbox("Scenario", options=["P50","P90"], index=1)
    with colB:
        dinner_share = st.number_input("Diner-aandeel van alle maaltijden", min_value=0.05, max_value=1.0, value=0.3333, step=0.05, format="%.4f")
   
    try:
        recipes_data = load_recipes(recipes_path)
        recipe_names = list(recipes_data.keys())
    except Exception as e:
        st.error(f"Kon recipes.json niet laden: {e}")
        recipe_names = []

    if len(recipe_names) < 1:
        st.stop()

    meals_total = meals_pred_p90 if quantile == "P90" else meals_pred_p50
    diner_porties_week = max(0.0, float(meals_total) * float(dinner_share))
    porties_per_dag = diner_porties_week / 7.0

    weekdagen = ["Maandag","Dinsdag","Woensdag","Donderdag","Vrijdag","Zaterdag","Zondag"]
    weekstart = (last_occ["week_start"] + timedelta(days=7)).date()

    plan_rows = []
    for i in range(7):
        recipe = recipe_names[i % len(recipe_names)]
        datum = weekstart + timedelta(days=i)
        plan_rows.append({
            "date": pd.to_datetime(datum),
            "weekday": weekdagen[i],
            "recipe": recipe,
            "dinner_servings": porties_per_dag
        })
    menu_df = pd.DataFrame(plan_rows)

    def explode_ingredients(recipe_key):
        ing_map = recipes_data[recipe_key]["ingredients"]
        rows = []
        for k, qty_per_portion in ing_map.items():
            if "_" in k:
                name, unit = k.rsplit("_", 1)
            else:
                name, unit = k, "st" 
            rows.append((name, unit, qty_per_portion))
        return rows

    records = []
    for _, r in menu_df.iterrows():
        ings = explode_ingredients(r["recipe"])
        servings = r["dinner_servings"]
        for name, unit, qpp in ings:
            qty_raw = servings * qpp
            qty = int(np.ceil(qty_raw)) 
            records.append({
                "date": r["date"],
                "weekday": r["weekday"],
                "recipe": r["recipe"],
                "ingredient": name,
                "unit": unit,
                "quantity": qty
            })
    daily_df = pd.DataFrame(records).sort_values(["date","recipe","ingredient"])

    weekly_df = (daily_df.groupby(["ingredient","unit"], as_index=False)["quantity"]
                        .sum()
                        .rename(columns={"quantity":"totaal_week"}))
    weekly_df["totaal_week"] = weekly_df["totaal_week"].astype(int)

    # =========================
    # Dag + recept
    # =========================
    st.subheader("📅 Overzicht per dag en gerecht")
    for datum, df_dag in daily_df.groupby("date"):
        dagnaam = df_dag["weekday"].iloc[0]
        with st.expander(f"{dagnaam} — {pd.to_datetime(datum).date()}"):
            for recipe_name, df_rec in df_dag.groupby("recipe"):
                with st.expander(f"🍽️ {recipe_name}"):
                    st.dataframe(df_rec[["ingredient","unit","quantity"]].reset_index(drop=True),
                                 use_container_width=True, hide_index=True)

    st.subheader("📦 Weektotalen per ingrediënt")
    st.dataframe(weekly_df.sort_values("totaal_week", ascending=False), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Totale diner-porties (week)", f"{int(np.ceil(diner_porties_week))}")
    with c2:
        st.metric("Porties per dag (gemiddeld)", f"{int(np.ceil(porties_per_dag))}")

    st.subheader("🏷️ Top bulk (op hoeveelheid)")
    top_df = weekly_df.sort_values("totaal_week", ascending=False).head(10)
    if not top_df.empty:
        st.bar_chart(top_df.set_index("ingredient")["totaal_week"])

    st.download_button("⬇️ Download per dag (CSV)", data=daily_df.to_csv(index=False).encode("utf-8"),
                       file_name="ingredients_per_dag.csv", mime="text/csv")
    st.download_button("⬇️ Download weektotalen (CSV)", data=weekly_df.to_csv(index=False).encode("utf-8"),
                       file_name="ingredients_weektotalen.csv", mime="text/csv")
