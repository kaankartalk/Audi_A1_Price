#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audi A1 Price Prediction — Linear Models

Predicts the resale price of a used Audi A1 from listing attributes
(year, mileage, engine size, horsepower, transmission, fuel type,
number of owners), using and comparing Linear, Ridge, and Lasso
regression, with SHAP explainability to see what actually drives price.
"""
# %% [markdown]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
import shap
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

RANDOM_STATE = 42

# %% [markdown]
"""
## 1. Load the data

Each row is one used Audi A1 listing scraped from AutoTrader. We only
need the columns that describe the car itself and its price — the
`href` link and the pre-computed rank columns (`PPY`, `MileageRank`,
`PriceRank`, `PPYRank`, `Score`) are scraping artifacts, not features a
model should learn from, so they're dropped immediately.
"""

df = pd.read_csv("Audi_A1_listings.csv")

df = df.drop(columns=[
    "index", "href", "PriceRank", "MileageRank", "Score", "PPYRank", "PPY"
])

# %% [markdown]
"""
## 2. Clean the columns

`Engine` is stored as text like `"1.6L"` — the "L" has to go before it
can be used as a number. `Type` turns out to be `"Hatchback"` for every
single row in this dataset (it's always an Audi A1, after all), so it
carries zero information and is dropped rather than one-hot encoded.
"""

df["Engine"] = df["Engine"].str.replace("L", "").astype(float)
df = df.drop(columns=["Type"])

# %% [markdown]
"""
## 3. Encode the categorical features

`Transmission` (Manual/Automatic) and `Fuel` (Petrol/Diesel) are text
categories, and models only understand numbers. `pd.get_dummies` turns
each into a single 0/1 column: `Transmission_Manual` is 1 for a manual
car and 0 for automatic; `Fuel_Petrol` is 1 for petrol and 0 for
diesel. `drop_first=True` keeps only one column per category instead of
one per option, since knowing "not manual" already means "automatic."
"""

df = pd.get_dummies(
    df, columns=["Transmission", "Fuel"], drop_first=True, dtype=int
)

df = df.rename(columns={"Price(£)": "Price"})

# %% [markdown]
"""
## 4. Split into train and test sets

The original version trained on 100% of the data and then scored on
that same 100% — that only measures how well the model memorized
listings it already saw, not how well it predicts a car it's never
seen. Holding out 30% of the data as a test set is what lets us
measure real, honest performance.
"""

y = df["Price"]
X = df.drop(columns=["Price"])
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=RANDOM_STATE
)

# %% [markdown]
"""
## 5. Fit and compare three linear models

- **Linear Regression**: plain ordinary least squares, no constraints.
- **Ridge**: adds an L2 penalty that shrinks large coefficients — useful
  since `Year`, `Mileage`, and `Engine` are correlated with each other
  (older cars tend to have higher mileage and smaller engines here),
  which can make plain linear regression's coefficients unstable.
- **Lasso**: adds an L1 penalty that can shrink coefficients all the
  way to zero, effectively doing automatic feature selection.

All three are trained the same way, on the same training data, so the
comparison is fair.
"""

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(random_state=RANDOM_STATE),
    "Lasso Regression": Lasso(random_state=RANDOM_STATE),
}

for model in models.values():
    model.fit(X_train, y_train)

# %% [markdown]
"""
## 6. Evaluate on the held-out test set

Four numbers per model: MSE and RMSE measure error size in £ (RMSE is
easier to read since it's back in the original units), MAE gives a more
outlier-robust error size, and R² says what share of the price
variation the model actually explains (1.0 = perfect, 0.0 = no better
than always guessing the average price).
"""


def evaluate(y_true, y_pred):
    """Compute MSE, RMSE, MAE, and R² for a set of predictions."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mse, rmse, mae, r2


print(f"{'Model':<20}{'MSE':>12}{'RMSE':>12}{'MAE':>12}{'R2':>10}")
results = {}
for name, model in models.items():
    y_pred = model.predict(X_test)
    mse, rmse, mae, r2 = evaluate(y_test, y_pred)
    results[name] = (mse, rmse, mae, r2)
    print(f"{name:<20}{mse:>12.1f}{rmse:>12.1f}{mae:>12.1f}{r2:>10.4f}")

best_name = max(results, key=lambda n: results[n][3])
best_model = models[best_name]
print(f"\nBest model on the test set: {best_name} "
      f"(R²={results[best_name][3]:.4f})")

# %% [markdown]
"""
## 7. SHAP: what actually drives the price?

Coefficients alone are hard to compare across features with different
scales (a £-per-mile coefficient and a £-per-horsepower coefficient
aren't directly comparable). SHAP values put every feature's impact on
the same footing: for each listing, how many pounds did each feature
push the predicted price up or down, relative to the average
prediction. The bar plot below ranks features by their average
absolute impact across all test listings.
"""

explainer_lr = shap.Explainer(models["Linear Regression"], X_train)
shap_values_lr = explainer_lr(X_test)
shap_values_lr.feature_names = feature_names

explainer_ridge = shap.Explainer(models["Ridge Regression"], X_train)
shap_values_ridge = explainer_ridge(X_test)
shap_values_ridge.feature_names = feature_names

plt.figure(figsize=(15, 12))

plt.subplot(2, 2, 1)
shap.plots.bar(shap_values_lr, show=False)
plt.title("SHAP Feature Importance – Linear Regression")
plt.gca().set_xlabel("Mean Absolute SHAP Value (£)")

plt.subplot(2, 2, 2)
shap.plots.bar(shap_values_ridge, show=False)
plt.title("SHAP Feature Importance – Ridge Regression")
plt.gca().set_xlabel("Mean Absolute SHAP Value (£)")

plt.subplot(2, 2, 3)
shap.plots.beeswarm(shap_values_lr, show=False)
plt.title("SHAP Beeswarm – Linear Regression")

plt.subplot(2, 2, 4)
shap.plots.beeswarm(shap_values_ridge, show=False)
plt.title("SHAP Beeswarm – Ridge Regression")

plt.tight_layout()
plt.savefig("audi_shap_importance.png")
plt.show()
# %% [markdown]

# %% [markdown]
"""
## 8. Standardized coefficients with 95% confidence intervals

Raw coefficients aren't comparable across features with different
scales — `Mileage`'s coefficient is "£ per mile" while `PS`'s is
"£ per horsepower." Standardizing every feature (mean 0, std 1) puts
them all on the same scale: "£ per one standard-deviation change,"
directly comparable. This also lets us build a 95% confidence
interval per feature via `statsmodels` (scikit-learn's
LinearRegression doesn't report standard errors, so it can't).
"""

#X_scaled = pd.DataFrame(
 #   StandardScaler().fit_transform(X), columns=feature_names
#)

X_scaled = pd.DataFrame(X, columns=feature_names)

X_sm = sm.add_constant(X_scaled)
ols_model = sm.OLS(y, X_sm).fit()

coefs = ols_model.params.drop("const")
ci = ols_model.conf_int(alpha=0.05).drop("const")
ci.columns = ["lower", "upper"]

order = coefs.abs().sort_values().index
coefs = coefs.loc[order]
lower = ci["lower"].loc[order]
upper = ci["upper"].loc[order]
err_lo = (coefs - lower).values
err_hi = (upper - coefs).values

significant = (lower > 0) | (upper < 0)
colors = np.where(significant, "#ff2d78", "#9aa0aa")

fig, ax = plt.subplots(figsize=(8, 5))
for i, f in enumerate(order):
    ax.errorbar(
        coefs[f], i, xerr=[[err_lo[i]], [err_hi[i]]], fmt="o",
        color=colors[i], ecolor=colors[i], capsize=4, markersize=7
    )

ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_yticks(range(len(coefs)))
ax.set_yticklabels(order)
ax.set_xlabel(
    "Standardized coefficient (£ per 1 std dev change), 95% CI"
)
ax.set_title("Linear Regression Coefficients (Standardized Features)")
plt.tight_layout()
plt.savefig("audi_coef_ci.png")
plt.show()



# %% [markdown]
"""
## 9. Predict a specific car

Same example as the original notebook — a 2019 Audi A1, 40,000 miles,
1.6L engine, 110 PS, one owner — but now using whichever model actually
performed best on unseen data, and with the transmission/fuel flags
made explicit instead of bare 0/1s buried in a list.
"""

example = pd.DataFrame([{
    "Year": 2019,
    "Mileage(miles)": 40000,
    "Engine": 1.6,
    "PS": 110,
    "Number_of_Owners": 1,
    "Transmission_Manual": 1,   # 1 = manual, 0 = automatic
    "Fuel_Petrol": 1,           # 1 = petrol, 0 = diesel
}])[feature_names]

predicted_price = best_model.predict(example)[0]
print(f"\nPredicted price for the example car ({best_name}): "
      f"£{predicted_price:,.0f}")