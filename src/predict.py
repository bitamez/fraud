import pandas as pd
import joblib
import json
import uuid
from datetime import datetime
import numpy as np

from config import XGB_MODEL_PATH, IF_MODEL_PATH

def predict_transaction(transaction_dict):
    """
    Simulates the production API endpoint for inference.
    Takes a single transaction dictionary and returns a fraud prediction.
    """
    try:
        xgb_model = joblib.load(XGB_MODEL_PATH)
        if_model = joblib.load(IF_MODEL_PATH)
    except FileNotFoundError:
        return {"error": "Models not found. Train models first."}

    # Convert dict to DataFrame for models
    # Note: In a real system, you would apply the EXACT same preprocessing 
    # and feature engineering steps here!
    # For MVP, we assume the input dict matches the model features exactly.
    df = pd.DataFrame([transaction_dict])
    
    # Predict XGBoost Probability
    xgb_prob = float(xgb_model.predict_proba(df)[0, 1])
    
    # Predict Isolation Forest Anomaly
    if_pred = int(if_model.predict(df)[0])
    
    # Simple rule engine to determine Risk Level
    if xgb_prob > 0.8:
        risk_level = "Critical"
    elif xgb_prob > 0.4 or if_pred == -1:
        risk_level = "High"
    elif xgb_prob > 0.1:
        risk_level = "Medium"
    else:
        risk_level = "Low"
        
    # Generate mock reasons (in prod, this comes from SHAP)
    reasons = []
    if df['amount'].values[0] > 1000:
        reasons.append("Large amount")
    if df.get('is_new_device', pd.Series([0])).values[0] == 1:
        reasons.append("New device")
    if xgb_prob > 0.5:
        reasons.append("Model high confidence")
        
    output = {
        "transaction_id": str(uuid.uuid4()),
        "fraud_probability": round(xgb_prob, 4),
        "risk_level": risk_level,
        "reason": reasons
    }
    
    return json.dumps(output, indent=2)

if __name__ == "__main__":
    # Mock preprocessed feature input matching exact model training features
    mock_input = {
        "amount": 1500.50,
        "currency": 0,
        "payment_method": 1,
        "merchant_category": 2,
        "country": 0,
        "city": 0,
        "latitude": 9.03,
        "longitude": 38.74,
        "account_age_days": 2,
        "is_new_device": 1,
        "failed_login_attempts": 4,
        "previous_fraud_count": 0,
        "daily_tx_count": 5,
        "weekly_tx_count": 10,
        "monthly_tx_count": 15,
        "avg_tx_amount_7d": 100.0,
        "avg_tx_amount_30d": 120.0,
        "velocity_1hr": 3,
        "time_since_last_tx": 120.0,
        "hour_of_day": 3,
        "day_of_week": 6,
        "is_night_tx": 1,
        "amount_deviation_ratio": 12.5,
        "heuristic_risk_score": 6.5,
    }

    print("Testing single prediction...")
    result = predict_transaction(mock_input)
    print(result)
    
    print("Testing single prediction...")
    result = predict_transaction(mock_input)
    print(result)
