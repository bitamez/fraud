"""
Active Learning & Uncertainty Sampling Module
Identifies the "most uncertain" transactions (where the AI is unsure)
or where ensemble models strongly disagree. 
Routes these to a human investigator queue for manual review.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import joblib
from datetime import datetime

from config import FEATURES_DATA_PATH, XGB_MODEL_PATH, IF_MODEL_PATH, MODELS_DIR, TARGET_COL

AE_MODEL_PATH = os.path.join(MODELS_DIR, 'autoencoder_model.pkl')
QUEUE_DIR = os.path.join(os.path.dirname(__file__), '..', 'logs', 'human_review_queues')

def identify_uncertain_cases(batch_df: pd.DataFrame, xgb_model, if_model, ae_model=None):
    """
    Score transactions and find the ones the model is most confused about.
    """
    X = batch_df.drop(columns=[TARGET_COL, 'transaction_id', 'timestamp'], errors='ignore')
    
    # 1. XGBoost Probabilities
    xgb_probs = xgb_model.predict_proba(X)[:, 1]
    
    # 2. Isolation Forest
    if_preds = if_model.predict(X)
    if_binary = [1 if x == -1 else 0 for x in if_preds]
    
    # 3. Autoencoder (if available)
    ae_binary = [0] * len(X)
    if ae_model:
        import json
        ae_thresh_path = os.path.join(MODELS_DIR, 'autoencoder_threshold.json')
        if os.path.exists(ae_thresh_path):
            with open(ae_thresh_path, 'r') as f:
                thresh = json.load(f)['threshold']
            ae_preds = ae_model.predict(X)
            reconstruction_errors = np.mean(np.square(X - ae_preds), axis=1)
            ae_binary = [1 if err > thresh else 0 for err in reconstruction_errors]

    review_queue = []

    for idx, row in batch_df.iterrows():
        prob = xgb_probs[idx]
        iso = if_binary[idx]
        ae = ae_binary[idx]
        
        reasons = []
        uncertainty_score = 0.0
        
        # Condition A: XGBoost is highly uncertain (probability near 0.5)
        # Assuming threshold is ~0.35, uncertainty zone is 0.25 to 0.45
        if 0.25 <= prob <= 0.45:
            reasons.append(f"Model highly uncertain (prob: {prob:.3f})")
            uncertainty_score += 0.8
            
        # Condition B: Ensemble Disagreement
        # XGBoost says Safe (< 0.1) but Unsupervised models say Fraud
        if prob < 0.1 and (iso == 1 or ae == 1):
            reasons.append("Ensemble disagreement: Supervised=Safe, Unsupervised=Fraud")
            uncertainty_score += 1.0
            
        # Condition C: Extreme Autoencoder anomaly but XGBoost missed it
        if ae == 1 and prob < 0.2:
            reasons.append("High Autoencoder Reconstruction Error but low ML probability")
            uncertainty_score += 0.9

        if uncertainty_score > 0:
            tx_data = row.to_dict()
            tx_data['xgb_prob'] = round(prob, 4)
            tx_data['isolation_forest'] = iso
            tx_data['autoencoder'] = ae
            tx_data['review_reasons'] = " | ".join(reasons)
            tx_data['uncertainty_score'] = round(uncertainty_score, 2)
            review_queue.append(tx_data)

    # Sort by how uncertain the model is
    review_queue.sort(key=lambda x: x['uncertainty_score'], reverse=True)
    return pd.DataFrame(review_queue)

def run_active_learning():
    print("=" * 60)
    print("  FRAUDSHIELD AI -- ACTIVE LEARNING (HUMAN-IN-THE-LOOP)")
    print("=" * 60)

    try:
        df = pd.read_csv(FEATURES_DATA_PATH)
        # Simulate taking the last 2000 transactions as "today's batch"
        batch_df = df.tail(2000).copy().reset_index(drop=True)
        
        xgb_model = joblib.load(XGB_MODEL_PATH)
        if_model = joblib.load(IF_MODEL_PATH)
        ae_model = joblib.load(AE_MODEL_PATH) if os.path.exists(AE_MODEL_PATH) else None
    except FileNotFoundError as e:
        print(f"[ERROR] Required files missing: {e}")
        return

    print(f"Scanning {len(batch_df)} transactions for uncertainty and disagreement...")
    
    queue_df = identify_uncertain_cases(batch_df, xgb_model, if_model, ae_model)
    
    if queue_df.empty:
        print("  [OK] No uncertain transactions found. Model is confident.")
    else:
        print(f"\n  [ALERT] Identified {len(queue_df)} highly uncertain transactions for manual review.")
        print("  Top 5 most confusing transactions:")
        
        display_cols = ['amount', 'xgb_prob', 'isolation_forest', 'autoencoder', 'review_reasons']
        print(queue_df[display_cols].head(5).to_string(index=False))
        
        os.makedirs(QUEUE_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(QUEUE_DIR, f"review_queue_{timestamp}.csv")
        queue_df.to_csv(out_path, index=False)
        
        print(f"\n  Exported Investigator Queue to: {out_path}")
        print("  (Investigators will label these, and they will be fed back into training)")

    print("=" * 60)

if __name__ == "__main__":
    run_active_learning()
