
import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Read data with pandas
df = pd.read_csv("dataset.csv")
print("Data loaded:", df.shape)
print(df.head())

# 2. Preprocess with numpy
data = df.to_numpy()

X_covers = data[:, 0:5]                 # day_of_week, hour, weather, holiday, promo
y_covers = data[:, 5]                   # covers

covers_col = data[:, 5:6]               # covers, as a single-column feature for models 2 & 3
y_staff = data[:, 6:9]                  # cook, server, cashier
y_ingredients = data[:, 9:13]           # rice_kg, chicken_kg, vegetables_kg, oil_l

results = {}

# ---------------------------------------------------------------------------
# Model 1: covers
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X_covers, y_covers, test_size=0.2, random_state=42)
covers_model = LinearRegression()
covers_model.fit(X_train, y_train)
pred = covers_model.predict(X_test)
results["covers"] = {"r2": r2_score(y_test, pred), "mae": mean_absolute_error(y_test, pred)}

# ---------------------------------------------------------------------------
# Model 2: staff (multi-output regression, input = covers)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(covers_col, y_staff, test_size=0.2, random_state=42)
staff_model = LinearRegression()
staff_model.fit(X_train, y_train)
pred = staff_model.predict(X_test)
results["staff"] = {"r2": r2_score(y_test, pred), "mae": mean_absolute_error(y_test, pred)}

# ---------------------------------------------------------------------------
# Model 3: ingredients (multi-output regression, input = covers)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(covers_col, y_ingredients, test_size=0.2, random_state=42)
ingredients_model = LinearRegression()
ingredients_model.fit(X_train, y_train)
pred = ingredients_model.predict(X_test)
results["ingredients"] = {"r2": r2_score(y_test, pred), "mae": mean_absolute_error(y_test, pred)}

# 3. Check scores
print("\n--- Scores ---")
for name, m in results.items():
    print(f"{name:12s} R^2: {m['r2']:.4f}   MAE: {m['mae']:.2f}")

# 4. Save all three models + label names into one pickle file
bundle = {
    "covers_model": covers_model,
    "staff_model": staff_model,
    "ingredients_model": ingredients_model,
    "staff_labels": ["cook", "server", "cashier"],
    "ingredient_labels": ["rice_kg", "chicken_kg", "vegetables_kg", "oil_l"],
}

with open("model.pkl", "wb") as f:
    pickle.dump(bundle, f)

print("\nSaved all 3 trained models to model.pkl")
