import pandas as pd, numpy as np, json
from datetime import datetime, timedelta

def generate_synthetic_dataset(cfg):
    start = datetime.strptime(cfg["time_horizon"]["start_date"], "%Y-%m-%d")
    end = datetime.strptime(cfg["time_horizon"]["end_date"], "%Y-%m-%d")
    dates = pd.date_range(start, end, freq='D')

    rng = np.random.default_rng(42)
    outbreaks = {}
    for ward in cfg["wards"]:
        outbreaks[ward] = set()
        current = start
        while current <= end:
            if rng.random() < cfg["noise"]["outbreak_probability"]:
                duration = int(rng.integers(cfg["noise"]["outbreak_duration_days"][0],
                                            cfg["noise"]["outbreak_duration_days"][1] + 1))
                for offset in range(duration):
                    day = current + timedelta(days=int(offset))
                    if day <= end:
                        outbreaks[ward].add(day.date())
                current += timedelta(days=int(duration + 14))
            else:
                current += timedelta(days=7)

    rows = []
    total_years = (end.year - start.year) + (end.timetuple().tm_yday - start.timetuple().tm_yday) / 365.25

    for date in dates:
        month = date.month
        dow = date.weekday()
        # compute elapsed years as a float since start for trend
        years_since_start = (date - start).days / 365.25

        # season & weekend multipliers
        season_mult = 1.0
        for key, scfg in cfg["seasonality"].items():
            if month in scfg["months"]:
                season_mult *= scfg["value"]

        weekend_mult = 1.0
        wcfg = cfg["day_of_week_effects"]["weekend_multiplier"]
        if dow in wcfg["days"]:
            weekend_mult *= wcfg["value"]

        # holiday meals multiplier (affects meals, not occupancy)
        meals_day_mult = cfg["holidays"]["special_days"].get(str(date.date()), {}).get("meals_multiplier", 1.0)

        for ward, wc in cfg["wards"].items():
            beds = wc["beds_total"]
            occ_base = wc["occupancy_baseline"]
            waste_base = wc["waste_baseline"]
            meals_per_patient = wc["meals_per_patient"]

            # occupancy with noise + secular trend
            occ_noise = float(rng.normal(0.0, cfg["noise"]["occupancy_sd"]))
            occ_trended = occ_base + years_since_start * cfg["trend"]["occupancy_trend_per_year"]
            occ = (occ_trended + occ_noise) * season_mult * weekend_mult

            # outbreak
            if date.date() in outbreaks[ward]:
                occ *= cfg["noise"]["outbreak_occupancy_boost"]

            # clip to realistic bounds
            occ = max(cfg["bounds"]["min_occupancy"], min(cfg["bounds"]["max_occupancy"], occ))

            waste = float(rng.normal(waste_base, cfg["noise"]["waste_sd"]))
            waste = max(cfg["bounds"]["min_waste"], min(cfg["bounds"]["max_waste"], waste))

            beds_filled = int(round(beds * occ))
            meals_needed = beds_filled * meals_per_patient
            meals_served = int(round(meals_needed * (1 - waste) * meals_day_mult))

            rows.append({
                "date": date.date().isoformat(),
                "ward": ward,
                "beds_total": beds,
                "occupancy_rate": round(float(occ), 4),
                "beds_filled": beds_filled,
                "meals_per_patient": meals_per_patient,
                "waste_rate": round(float(waste), 4),
                "meals_needed": int(round(meals_needed)),
                "meals_served": meals_served
            })

    return pd.DataFrame(rows)

if __name__ == "__main__":
    with open("../config/hospital_meals_config_with_occu.json","r") as f:
        cfg = json.load(f)
    df = generate_synthetic_dataset(cfg)
    df.to_csv("../results/hospital_meals_config_with_occu.csv", index=False)
    print("Wrote hospital_meals_config_with_occu.csv with", len(df), "rows")
