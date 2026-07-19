"""Tests for the churn prediction API."""
from fastapi.testclient import TestClient

from api.inference import risk_tier
from api.main import app

client = TestClient(app)

# A short-tenure, month-to-month fibre customer — the model should see high risk.
SAMPLE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.0, "TotalCharges": 170.0,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_predict_shape():
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    b = r.json()
    assert 0.0 <= b["churn_probability"] <= 1.0
    assert b["churn_label"] in (0, 1)
    assert b["risk_tier"] in ("low", "medium", "high")
    assert isinstance(b["top_factors"], list) and b["top_factors"]


def test_predict_flags_high_risk():
    b = client.post("/predict", json=SAMPLE).json()
    assert b["churn_label"] == 1
    assert b["risk_tier"] in ("medium", "high")


def test_predict_validation():
    r = client.post("/predict", json={"gender": "Female"})
    assert r.status_code == 422


def test_risk_tier():
    assert risk_tier(0.9) == "high"
    assert risk_tier(0.5) == "medium"
    assert risk_tier(0.1) == "low"
