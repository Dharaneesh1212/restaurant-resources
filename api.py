"""
api.py
FastAPI backend. Loads model.pkl (3 trained Linear Regression models) and
chains them:

  1. covers_model predicts covers from [day_of_week, hour, weather, holiday, promo]
  2. staff_model predicts [cook, server, cashier] FROM the predicted covers
  3. ingredients_model predicts [rice_kg, chicken_kg, vegetables_kg, oil_l] FROM the predicted covers

All three outputs come from trained models - no hand-written formulas.

Run: uvicorn api:app --reload --port 8000
"""
import pickle
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Covers / Staff / Ingredients Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

with open("model.pkl", "rb") as f:
    bundle = pickle.load(f)

covers_model = bundle["covers_model"]
staff_model = bundle["staff_model"]
ingredients_model = bundle["ingredients_model"]
staff_labels = bundle["staff_labels"]
ingredient_labels = bundle["ingredient_labels"]


class InputData(BaseModel):
    day_of_week: int   # 0=Mon ... 6=Sun
    hour: int           # 11-21
    weather: int         # 0=clear,1=rain,2=storm,3=extreme_heat
    holiday: int         # 0 or 1
    promo: int           # 0 or 1


@app.get("/")
def root():
    return {"message": "Covers / Staff / Ingredients Prediction API is running"}


@app.post("/predict")
def predict(data: InputData):
    # Step 1: predict covers
    covers_features = np.array([[data.day_of_week, data.hour, data.weather,
                                  data.holiday, data.promo]])
    predicted_covers = max(0.0, float(covers_model.predict(covers_features)[0]))

    # Step 2: predict staff FROM predicted covers
    covers_input = np.array([[predicted_covers]])
    staff_pred = staff_model.predict(covers_input)[0]
    staff = {label: max(1, round(float(val))) for label, val in zip(staff_labels, staff_pred)}

    # Step 3: predict ingredients FROM predicted covers
    ingredients_pred = ingredients_model.predict(covers_input)[0]
    ingredients = {label: round(max(0.0, float(val)), 2)
                   for label, val in zip(ingredient_labels, ingredients_pred)}

    return {
        "predicted_covers": round(predicted_covers, 2),
        "staff": staff,
        "ingredients": ingredients,
    }
