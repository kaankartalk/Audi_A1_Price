#!/usr/bin/env python3
"""Train the Linear Regression model on the full dataset and save it
to disk (model.pkl) so an Azure Function can load and serve it.
"""

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("Audi_A1_listings.csv")
df = df.drop(columns=[
    "index", "href", "PriceRank", "MileageRank", "Score", "PPYRank",
    "PPY", "Type"
])
df["Engine"] = df["Engine"].str.replace("L", "").astype(float)
df = pd.get_dummies(
    df, columns=["Transmission", "Fuel"], drop_first=True, dtype=int
)
df = df.rename(columns={"Price(£)": "Price"})

y = df["Price"]
X = df.drop(columns=["Price"])
print("Feature order:", X.columns.tolist())

model = LinearRegression()
model.fit(X, y)
print("R2 on full data:", model.score(X, y))

joblib.dump(model, "model.pkl")
print("Saved model.pkl")