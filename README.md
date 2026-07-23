# Audi A1 Price Prediction

Predicts the resale price of a used Audi A1 from its listing attributes,
using linear models. Built while learning linear regression, Ridge/Lasso
regularization, and SHAP explainability.

**Live demo:** [kaankartalk.github.io/Audi_A1_Price](https://kaankartalk.github.io/Audi_A1_Price/)
— enter a car's year, mileage, engine, horsepower, transmission, and
fuel type to get an instant price estimate from the trained model.

## Data

`Audi_A1_listings.csv` — 471 used Audi A1 listings scraped from
AutoTrader (UK). Each row is one listing with:

- `Year`: registration year
- `Mileage(miles)`: total mileage
- `Engine`: engine size in litres
- `PS`: horsepower (Pferdestärke)
- `Transmission`: Manual / Automatic
- `Fuel`: Petrol / Diesel
- `Number_of_Owners`: previous owners
- `Price(£)`: asking price — the prediction target

(`Type` is dropped — every row is `Hatchback`, so it carries no
information. `href` and the pre-computed rank columns are scraping
artifacts, not model features.)

## Approach

1. Clean the data (numeric `Engine`, one-hot encode `Transmission`/`Fuel`).
2. Split into train/test (70/30) so performance is measured on listings
   the model hasn't seen — the original version trained and scored on
   the same data, which only measures memorization.
3. Fit and compare three linear models:
   - **Linear Regression** — plain OLS.
   - **Ridge** — L2-regularized, shrinks large coefficients. Useful here
     since `Year`, `Mileage`, and `Engine` are correlated with each other.
   - **Lasso** — L1-regularized, can zero out irrelevant features.
4. Evaluate each on the test set with MSE, RMSE, MAE, and R².
5. Use SHAP to compare how Linear Regression and Ridge assign feature
   importance — both a bar chart (average impact) and a beeswarm plot
   (impact per listing).
6. Fit an OLS model with `statsmodels` to get a 95% confidence
   interval per coefficient, flagging which effects are
   statistically significant.
7. Predict the price of an example car.

## Results

On the held-out test set:

| Model              | RMSE (£) | MAE (£) | R²     |
|---------------------|---------:|--------:|-------:|
| Linear Regression    |   1486.2 |  1208.1 | 0.8963 |
| Ridge Regression      |   1493.2 |  1210.6 | 0.8953 |
| Lasso Regression      |   1487.4 |  1208.4 | 0.8961 |

Linear Regression performs best here — the multicollinearity between
features isn't severe enough for regularization to make a real
difference, but comparing all three is what confirms that honestly
instead of assuming it.

SHAP shows `Year` and `Mileage(miles)` are by far the biggest drivers of
predicted price, followed by transmission type and horsepower —
consistent with how used cars are actually priced. The coefficient
confidence intervals (`audi_coef_ci.png`) agree: every feature's 95%
interval stays clear of zero except `Number_of_Owners`, whose effect
on price isn't statistically significant.

## Try it

`index.html` — the code behind the live demo linked above — is a
static price calculator with the trained Linear Regression
coefficients hardcoded in. Open it directly in a browser to run it
locally, no server or Python required.

## Run it

```bash
pip3 install numpy pandas matplotlib shap scikit-learn statsmodels
python3 audi_a1_pandas.py
```

Produces a model comparison table, a SHAP feature importance plot
(`audi_shap_importance.png`), a coefficient plot with confidence
intervals (`audi_coef_ci.png`), and a price prediction for an example
car.
