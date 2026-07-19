#!/usr/bin/env bash
# Sends a high-risk customer to the workflow webhook.
# Usage: bash n8n/test_request.sh [webhook_url]
# Default is the production URL; pass the /webhook-test/churn URL to test without activating.
URL="${1:-http://localhost:5678/webhook/churn}"

curl -s -X POST "$URL" \
  -H 'content-type: application/json' \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.0, "TotalCharges": 170.0
  }'
echo
