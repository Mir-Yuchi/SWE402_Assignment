# Customer Churn Prediction and Automated Retention

An end-to-end agentic AI system that predicts telecom customer churn and automatically acts on
it. A customer record enters an n8n workflow, a trained model scores churn risk, a Google
Gemini agent reasons over the result and drafts a retention action, and a Telegram alert is
sent for at-risk customers.

**Live prediction API:** <https://churn-prediction-api-qsac.onrender.com>

![Architecture](assets/architecture.png)

## How it works

| Layer | What it does |
|---|---|
| **Trigger** | n8n webhook receives a customer record |
| **Ingestion** | validate and normalise the incoming JSON |
| **Prediction** | FastAPI `/predict` returns churn probability, risk tier, and top factors |
| **AI Agent** | a Google Gemini agent reasons over the prediction and drafts a retention action |
| **Action** | a Telegram alert is sent for at-risk customers |

## Project structure

```
notebook/churn_analysis.ipynb   data prep, EDA, K-Means segmentation, model training
data/telco_churn.csv            IBM Telco Customer Churn dataset
model/                          trained scikit-learn pipeline + metadata
api/                            FastAPI prediction service, tests, and render.yaml
n8n/                            importable workflow + setup guide
```

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (Python manager) and Node.js.

## 1. Set up the environment

```bash
uv venv --python 3.13
uv pip install -r requirements-notebook.txt -r api/requirements.txt
```

## 2. Train the model (notebook)

```bash
uv run jupyter lab notebook/churn_analysis.ipynb
```

Or run it end to end headlessly:

```bash
uv run jupytext --to notebook --execute notebook/churn_analysis.py -o notebook/churn_analysis.ipynb
```

This writes `model/churn_pipeline.joblib` and `model/feature_metadata.json`.

## 3. Run the API locally

```bash
uv run pytest api/tests -q
uv run uvicorn api.main:app --port 8000
curl localhost:8000/health
```

## 4. Deploy the API to Render

1. Push this repository to GitHub.
2. In Render: **New → Blueprint** and select the repo (it reads `api/render.yaml`), or create a
   **Web Service** with build `pip install -r api/requirements.txt` and start
   `uvicorn api.main:app --host 0.0.0.0 --port $PORT`.
3. Verify: `curl https://churn-prediction-api-qsac.onrender.com/health`.

> The free tier sleeps when idle, so the first request after a pause can take ~30–50s.

## 5. Run the n8n workflow

See [`n8n/SETUP.md`](n8n/SETUP.md): start n8n with `npx n8n`, import
`n8n/churn_workflow.json`, point the HTTP node at your Render URL, connect the Google Gemini
and Telegram credentials, then run `bash n8n/test_request.sh`.
