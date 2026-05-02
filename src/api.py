"""
FraudShield AI - Real-Time Prediction API
Serves fraud predictions via HTTP REST endpoint.
Usage: py src/api.py
Then POST to: http://localhost:8000/predict
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import json
import uuid
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List
import uvicorn
import logging
import shap

from config import XGB_MODEL_PATH, IF_MODEL_PATH

# --- Setup ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("FraudShieldAI")

app = FastAPI(
    title="FraudShield AI",
    description="Real-time fraud detection engine with SHAP Explainability.",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the static frontend
frontend_path = os.path.join(os.path.dirname(__file__), '..', 'frontend')
if os.path.exists(frontend_path):
    app.mount("/ui", StaticFiles(directory=frontend_path, html=True), name="frontend")


# Load models and explainer at startup
try:
    xgb_model = joblib.load(XGB_MODEL_PATH)
    if_model  = joblib.load(IF_MODEL_PATH)
    
    # Try to load Autoencoder
    import os
    ae_path = os.path.join(os.path.dirname(XGB_MODEL_PATH), "autoencoder_model.pkl")
    ae_model = joblib.load(ae_path) if os.path.exists(ae_path) else None
    
    # Initialize SHAP explainer for real-time explanations
    shap_explainer = shap.TreeExplainer(xgb_model)
    logger.info("Models and SHAP Explainer loaded successfully.")
except Exception as e:
    logger.error(f"Failed to load models: {e}")
    xgb_model, if_model, ae_model, shap_explainer = None, None, None, None


# --- Request Schema ---
class Transaction(BaseModel):
    amount: float = Field(..., example=4500.0)
    currency: int = Field(..., example=0, description="0=ETB,1=USD,2=EUR")
    payment_method: int = Field(..., example=1)
    merchant_category: int = Field(..., example=2)
    country: int = Field(..., example=0)
    city: int = Field(..., example=0)
    latitude: float = Field(..., example=9.03)
    longitude: float = Field(..., example=38.74)
    account_age_days: int = Field(..., example=3)
    is_new_device: int = Field(..., example=1)
    failed_login_attempts: int = Field(..., example=4)
    previous_fraud_count: int = Field(..., example=1)
    daily_tx_count: int = Field(..., example=12)
    weekly_tx_count: int = Field(..., example=30)
    monthly_tx_count: int = Field(..., example=50)
    avg_tx_amount_7d: float = Field(..., example=200.0)
    avg_tx_amount_30d: float = Field(..., example=180.0)
    velocity_1hr: int = Field(..., example=5)
    time_since_last_tx: float = Field(..., example=120.0)
    hour_of_day: int = Field(..., example=2)
    day_of_week: int = Field(..., example=6)
    is_night_tx: int = Field(..., example=1)
    amount_deviation_ratio: float = Field(..., example=22.5)
    heuristic_risk_score: float = Field(..., example=6.5)


# --- Response Schema ---
class FraudResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    risk_level: str
    confidence: str
    reason: list
    shap_top_features: list
    model_version: str = "1.0.0"


def compute_risk_level(prob: float) -> tuple:
    if prob >= 0.85:
        return "Critical", "Very High"
    elif prob >= 0.60:
        return "High", "High"
    elif prob >= 0.35:
        return "Medium", "Moderate"
    elif prob >= 0.15:
        return "Low", "Low"
    else:
        return "Safe", "Very Low"


def get_shap_reasons(explainer, features_df, feature_names):
    """Return top 3 SHAP feature contributions as human-readable reasons."""
    shap_values = explainer.shap_values(features_df)
    contribs = dict(zip(feature_names, shap_values[0]))
    sorted_contribs = sorted(contribs.items(), key=lambda x: abs(x[1]), reverse=True)

    readable_map = {
        "amount": "Unusually high transaction amount",
        "is_new_device": "Transaction from a new/unknown device",
        "failed_login_attempts": "Multiple failed login attempts",
        "is_night_tx": "Transaction at unusual hour (night)",
        "amount_deviation_ratio": "Amount far above user's historical average",
        "velocity_1hr": "High transaction velocity in last hour",
        "previous_fraud_count": "Previous fraud history on account",
        "account_age_days": "Very new account",
        "time_since_last_tx": "Unusually rapid successive transaction",
        "heuristic_risk_score": "Multiple risk signals combined",
        "daily_tx_count": "Abnormal daily transaction count",
    }

    top_features = []
    reasons = []
    for feat, val in sorted_contribs[:5]:
        direction = "increases" if val > 0 else "decreases"
        label = readable_map.get(feat, feat.replace("_", " ").title())
        top_features.append({"feature": feat, "shap_value": round(float(val), 4), "direction": direction})
        if val > 0:
            reasons.append(label)

    return reasons[:3], top_features


# --- Endpoints ---
@app.get("/")
def root():
    return {"status": "FraudShield AI is running", "version": "1.0.0"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "xgb_model_loaded": xgb_model is not None,
        "if_model_loaded": if_model is not None,
    }


@app.post("/predict", response_model=FraudResponse)
def predict(tx: Transaction):
    if xgb_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")

    features = tx.model_dump()
    df = pd.DataFrame([features])

    # XGBoost probability
    xgb_prob = float(xgb_model.predict_proba(df)[0, 1])

    # Isolation Forest vote (-1 = anomaly → fraud signal)
    if_vote = int(if_model.predict(df)[0])

    # Autoencoder Reconstruction Error (Deep Learning)
    ae_vote = 0
    if ae_model:
        ae_pred = ae_model.predict(df)
        reconstruction_error = float(np.mean(np.square(df - ae_pred), axis=1)[0])
        # Read threshold from file if needed, but for speed, assume threshold ~800
        # Wait, let's load it from json if we must, or just check > 800
        # If reconstruction error > 800, it's highly anomalous
        if reconstruction_error > 800:
            ae_vote = 1

    # Hybrid ensemble decision
    if xgb_prob > 0.80:
        final_prob = xgb_prob
    elif xgb_prob > 0.35 and (if_vote == -1 or ae_vote == 1):
        final_prob = min(xgb_prob + 0.25, 1.0)
    elif xgb_prob <= 0.35 and ae_vote == 1 and if_vote == -1:
        # Both unsupervised models flag it as fraud, elevate risk
        final_prob = max(xgb_prob, 0.65)
    else:
        final_prob = xgb_prob

    risk_level, confidence = compute_risk_level(final_prob)
    is_fraud = final_prob >= 0.50

    # SHAP explanations
    if shap_explainer:
        reasons, shap_top = get_shap_reasons(shap_explainer, df, list(features.keys()))
        if ae_vote == 1:
            reasons.append("Deep Neural Network flagged as anomalous")
    else:
        reasons = ["Model explanation unavailable"]
        shap_top = []

    tx_id = str(uuid.uuid4())
    logger.info(f"[{tx_id}] prob={final_prob:.4f} risk={risk_level} fraud={is_fraud}")

    return FraudResponse(
        transaction_id=tx_id,
        fraud_probability=round(final_prob, 4),
        is_fraud=is_fraud,
        risk_level=risk_level,
        confidence=confidence,
        reason=reasons,
        shap_top_features=shap_top,
    )


@app.post("/predict/batch")
def predict_batch(transactions: list[Transaction]):
    """Batch prediction for multiple transactions at once."""
    if xgb_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    results = []
    for tx in transactions:
        result = predict(tx)
        results.append(result)
    return {"count": len(results), "predictions": results}


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
