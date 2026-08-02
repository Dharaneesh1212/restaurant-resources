# Covers / Staff / Ingredients Predictor - All ML-based

## Pipeline
Three Linear Regression models, chained together (all trained, none hand-coded):

1. **covers_model**      : [day_of_week, hour, weather, holiday, promo] -> covers
2. **staff_model**        : [predicted covers] -> [cook, server, cashier]           (multi-output regression)
3. **ingredients_model**  : [predicted covers] -> [rice_kg, chicken_kg, vegetables_kg, oil_l]  (multi-output regression)

At prediction time: covers_model runs first, then its output is fed as the
input feature to staff_model and ingredients_model. This matches "based on
req 1 result, predict staff and ingredients."

## Files
- dataset.csv  : training data - includes covers AND the staff/ingredient
                  values used to train models 2 and 3
- model.py     : reads data (pandas), preprocesses (numpy), trains all 3
                  Linear Regression models, prints R^2/MAE for each,
                  saves all 3 into one model.pkl
- model.pkl    : dict with covers_model, staff_model, ingredients_model,
                  and their output label names
- api.py       : FastAPI backend, loads model.pkl, runs the 3-step chain,
                  exposes POST /predict
- index.html   : single-page React (CDN, no build step) frontend

## Scores (from model.py, 20% held-out test split)
| Model | R^2 | MAE |
|---|---|---|
| covers | 0.65 | 6.69 covers |
| staff (avg across cook/server/cashier) | 0.77 | 0.48 |
| ingredients (avg across all 4) | 0.92 | 0.26 |

## Run

1. Train all 3 models (already done, model.pkl included):
   python model.py

2. Start the API:
   pip install -r requirements.txt
   uvicorn api:app --reload --port 8000

3. Open index.html in your browser.
   Fill the form and click "Predict Covers" - it calls http://127.0.0.1:8000/predict
   and shows covers, staff needed, and ingredients needed - all model-predicted.
