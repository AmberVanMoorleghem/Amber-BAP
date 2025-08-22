# Requirements
De nodige libraries staan in de requirements.txt file

# Project runnen
Gebruik de volgende commandos om het project zelf volledig te runnen.
De resultaten staan in data/results, in models/stage_A/occ_models en models/stage_B/meals_models. Als een volledige run van start tot einde nodig is, moeten deze folders leeg zijn.

# 0) Data generator
python data/generators/generator_with_occu.py

# 1) Train Stage A (bezetting)
python models/stage_A/train_occupancy.py --config models/stage_A/occupancy_config.json

# 2) Train Stage B (maaltijden)
python models/stage_B/train_meals.py --config models/stage_B/meals_config.json

# (Optioneel) End-to-end evaluatie (A→B)
python models/stage_B/e2e_eval.py

# 3) Stage C: ingrediënten voor volgende week
python models/stage_C/infer_ingredients_next_week.py --occ_dir models/stage_A/occ_models --meals_dir models/stage_B/meals_models --recipes data/recipes/recipes.json --quantile P50 --dinner_share 0.33 --out data/results

# 4) UI
streamlit run ui/app_streamlit.py
