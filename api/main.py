"""FastAPI service that serves churn predictions from the saved pipeline."""
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI

from api.inference import risk_tier, top_factors
from api.schemas import CustomerFeatures, PredictionResponse

ROOT = Path(__file__).resolve().parent.parent
model = joblib.load(ROOT / "model" / "churn_pipeline.joblib")
meta = json.loads((ROOT / "model" / "feature_metadata.json").read_text())

app = FastAPI(title="Churn Prediction API", version="1.0.0")


@app.get("/")
def root():
    return {"service": "churn-prediction", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    data = customer.model_dump()
    # Reorder to the exact training feature order before scoring.
    row = pd.DataFrame([data])[meta["feature_order"]]
    prob = float(model.predict_proba(row)[0, 1])
    return PredictionResponse(
        churn_probability=round(prob, 4),
        churn_label=int(prob >= meta["decision_threshold"]),
        risk_tier=risk_tier(prob),
        top_factors=top_factors(data, meta["top_drivers"]),
    )
