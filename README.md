# RiskLens — Return-Risk Scorer
## 🚀 Live Demo

👉 [**Try RiskLens Live**](https://risklens-ai-risk-manager.vercel.app)

**Razorpay AI Buildathon · Track 02: AI Risk Manager**

RiskLens scores an incoming order for return risk **before dispatch**, so a merchant can route risky orders to manual review instead of shipping and absorbing reverse-logistics cost. The dashboard is connected to the real FastAPI model: every preset click sends the order to `POST /api/score` and displays the model's returned score and recommendation.

## Project structure

```text
risk-manager/
├── index.html                 # Vercel entry page (same dashboard as dashboard/index.html)
├── dashboard/index.html       # dashboard source
├── api/app.py                 # FastAPI + trained model endpoints
├── api/index.py               # Vercel Python entrypoint
├── model/train.py             # training/evaluation code
├── model/artifacts/
│   ├── model.joblib
│   ├── metrics.json
│   ├── flagged_sample.json
│   └── presets.json
├── data/transactions.csv
├── data/generate_data.py
├── requirements.txt
└── vercel.json
```

## Local run

From the project root:

```bash
source venv/bin/activate
cd api
uvicorn app:app --reload --port 8000
```

Then open `dashboard/index.html` directly. The dashboard detects a `file://` URL and calls `http://127.0.0.1:8000/api/*`.

## Vercel deployment

Vercel supports FastAPI on its Python runtime and uses `api/index.py` as the Python entrypoint. The production dashboard uses same-origin `/api/*` requests, so the frontend and model API can live under one Vercel deployment.

The production flow is:

```text
Browser → Vercel index.html → /api/score → FastAPI → model.joblib → risk result
```

The repository includes `requirements.txt` and `vercel.json`; do not upload `venv/`.

## API

- `GET /api/health`
- `GET /api/metrics`
- `GET /api/flagged-sample`
- `GET /api/presets`
- `POST /api/score`

The original non-prefixed routes remain available for local FastAPI development.

## Defense-only design

The system only flags an order for manual review or recommends standard fulfillment. It does not cancel payments, block customers, or autonomously move funds.
