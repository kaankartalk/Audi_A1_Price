import json
import os

import azure.functions as func
import joblib
import pandas as pd

app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
model = joblib.load(MODEL_PATH)

FEATURE_ORDER = [
    "Year", "Mileage(miles)", "Engine", "PS",
    "Number_of_Owners", "Transmission_Manual", "Fuel_Petrol",
]


@app.route(route="predict", methods=["POST"])
def predict(req: func.HttpRequest) -> func.HttpResponse:
    try:
        body = req.get_json()
        row = {f: body[f] for f in FEATURE_ORDER}
        X = pd.DataFrame([row])[FEATURE_ORDER]
        price = float(model.predict(X)[0])
        return func.HttpResponse(
            json.dumps({"price": round(price, 2)}),
            mimetype="application/json",
            status_code=200,
        )
    except Exception as e:
        return func.HttpResponse(
            json.dumps({"error": str(e)}),
            mimetype="application/json",
            status_code=400,
        )