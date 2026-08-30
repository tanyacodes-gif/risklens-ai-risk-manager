"""
AI Risk Manager — Return-Risk Scorer API

Endpoints:
  GET  /health
  GET  /metrics                -> full evaluation metrics (precision/recall/cost table/etc.)
  GET  /flagged-sample         -> top flagged test-set orders (for dashboard table)
  POST /score                  -> score a single order in real time

Run:
    uvicorn app:app --reload --port 8000
"""

import json
import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "..", "model", "artifacts")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model.joblib")
METRICS_PATH = os.path.join(ARTIFACTS_DIR, "metrics.json")
FLAGGED_SAMPLE_PATH = os.path.join(ARTIFACTS_DIR, "flagged_sample.json")
PRESETS_PATH = os.path.join(ARTIFACTS_DIR, "presets.json")

app = FastAPI(title="AI Risk Manager — Return-Risk Scorer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_metrics = None
_threshold = 0.5


def load_artifacts():
    global _model, _metrics, _threshold
    _model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH) as f:
        _metrics = json.load(f)
    _threshold = _metrics["chosen_operating_point"]["threshold"]


@app.on_event("startup")
def startup():
    load_artifacts()


class OrderInput(BaseModel):
    category: str = Field(..., examples=["Apparel"])
    payment_method: str = Field(..., examples=["COD"])
    order_value_inr: float = Field(..., examples=[1499.0])
    discount_pct: float = Field(..., examples=[20.0])
    is_flash_sale: int = Field(0, ge=0, le=1)
    customer_account_age_days: int = Field(..., examples=[45])
    is_new_customer: int = Field(0, ge=0, le=1)
    customer_past_orders: int = Field(..., examples=[2])
    customer_past_return_rate: float = Field(..., ge=0, le=1, examples=[0.1])
    size_variant_product: int = Field(0, ge=0, le=1)
    delivery_days: int = Field(..., examples=[4])
    delivery_delay_flag: int = Field(0, ge=0, le=1)
    reviews_checked_before_purchase: int = Field(0, ge=0, le=1)
    product_rating: float = Field(..., ge=1, le=5, examples=[4.2])
    num_product_reviews: int = Field(..., examples=[150])
    price_vs_category_median_z: float = Field(0.0, examples=[0.3])


@app.get("/health")
@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.get("/metrics")
@app.get("/api/metrics")
def metrics():
    if _metrics is None:
        raise HTTPException(500, "Metrics not loaded")
    return _metrics


@app.get("/flagged-sample")
@app.get("/api/flagged-sample")
def flagged_sample():
    with open(FLAGGED_SAMPLE_PATH) as f:
        return json.load(f)


@app.get("/presets")
@app.get("/api/presets")
def presets():
    with open(PRESETS_PATH) as f:
        return json.load(f)


@app.post("/score")
@app.post("/api/score")
def score(order: OrderInput):
    if _model is None:
        raise HTTPException(500, "Model not loaded")
    row = pd.DataFrame([order.model_dump()])
    prob = float(_model.predict_proba(row)[0, 1])
    flagged = prob >= _threshold
    return {
        "risk_score": round(prob, 4),
        "flagged": flagged,
        "operating_threshold": _threshold,
        "recommendation": (
            "Route for manual review / request additional confirmation before dispatch"
            if flagged
            else "Proceed with standard fulfillment"
        ),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
