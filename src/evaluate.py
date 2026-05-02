import pandas as pd
import numpy as np
import joblib
import os
import sys
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from config import FEATURES_DATA_PATH, XGB_MODEL_PATH, IF_MODEL_PATH, MODELS_DIR, TARGET_COL, TEST_SIZE, RANDOM_STATE

AE_MODEL_PATH = os.path.join(MODELS_DIR, 'autoencoder_model.pkl')

def evaluate_models():
    print("Loading data and models...")
    try:
        df = pd.read_csv(FEATURES_DATA_PATH)
        xgb_model = joblib.load(XGB_MODEL_PATH)
        if_model = joblib.load(IF_MODEL_PATH)
        ae_model = joblib.load(AE_MODEL_PATH) if os.path.exists(AE_MODEL_PATH) else None
    except FileNotFoundError as e:
        print(f"Required files missing: {e}")
        return

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    
    # We evaluate on a test split
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print("\n--- XGBoost Evaluation ---")
    xgb_preds = xgb_model.predict(X_test)
    xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
    
    print(classification_report(y_test, xgb_preds))
    print(f"ROC-AUC: {roc_auc_score(y_test, xgb_probs):.4f}")
    
    print("\n--- Isolation Forest Evaluation ---")
    # IF returns 1 for inliers, -1 for outliers. We map -1 to 1 (fraud), and 1 to 0 (legit)
    if_preds_raw = if_model.predict(X_test)
    if_preds = [1 if x == -1 else 0 for x in if_preds_raw]
    
    print(classification_report(y_test, if_preds))
    
    if ae_model is not None:
        print("\n--- Deep Autoencoder Evaluation ---")
        ae_preds = ae_model.predict(X_test)
        reconstruction_errors = np.mean(np.square(X_test - ae_preds), axis=1)
        
        ae_auc = roc_auc_score(y_test, reconstruction_errors)
        print(f"Autoencoder Anomaly ROC-AUC: {ae_auc:.4f}")
        
        import json
        ae_thresh_path = os.path.join(MODELS_DIR, 'autoencoder_threshold.json')
        if os.path.exists(ae_thresh_path):
            with open(ae_thresh_path, 'r') as f:
                thresh = json.load(f)['threshold']
            
            ae_binary_preds = [1 if err > thresh else 0 for err in reconstruction_errors]
            print(f"Classification Report using thresh={thresh:.4f}:")
            print(classification_report(y_test, ae_binary_preds))
    
    print("\n--- Ensemble Hybrid Evaluation ---")
    # A simple ensemble: we use IF as a feature or weight the probabilities
    # Here, we'll combine them: if XGBoost probability is marginal, let IF vote
    # Alternatively, average the anomaly scores. For simplicity, we just look at agreement.
    hybrid_preds = []
    for x_prob, i_pred in zip(xgb_probs, if_preds):
        if x_prob > 0.8:
            hybrid_preds.append(1)
        elif x_prob > 0.4 and i_pred == 1:
            hybrid_preds.append(1)
        else:
            hybrid_preds.append(0)
            
    print(classification_report(y_test, hybrid_preds))

if __name__ == "__main__":
    evaluate_models()
