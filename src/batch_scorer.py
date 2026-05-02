"""
Batch Daily Fraud Scanner
Runs fraud detection on a batch of transactions from a CSV file.
Outputs a scored report with risk levels and flags.
Usage: py src/batch_scorer.py --input data/raw/transactions.csv
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime
from config import XGB_MODEL_PATH, IF_MODEL_PATH, FEATURES_DATA_PATH, TARGET_COL

# Load business thresholds if available
THRESHOLD_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'thresholds.json')


def load_thresholds():
    try:
        with open(THRESHOLD_PATH) as f:
            t = json.load(f)
        return t.get('f1', {}).get('threshold', 0.5)
    except Exception:
        return 0.5


def risk_label(prob):
    if prob >= 0.85:
        return "CRITICAL"
    elif prob >= 0.60:
        return "HIGH"
    elif prob >= 0.35:
        return "MEDIUM"
    elif prob >= 0.15:
        return "LOW"
    else:
        return "SAFE"


def run_batch_scoring(input_path=None, output_path=None):
    print("=" * 60)
    print("  FRAUDSHIELD AI -- BATCH DAILY SCORER")
    print("=" * 60)

    # Load models
    try:
        xgb = joblib.load(XGB_MODEL_PATH)
        iso = joblib.load(IF_MODEL_PATH)
        print(f"Models loaded.")
    except FileNotFoundError as e:
        print(f"[ERROR] {e}. Run training first.")
        return

    threshold = load_thresholds()
    print(f"Decision threshold: {threshold:.3f}")

    # Load data — use features file if no input given
    if input_path is None:
        input_path = FEATURES_DATA_PATH
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        print(f"[ERROR] Input file not found: {input_path}")
        return

    # Drop label if present
    feature_cols = [c for c in df.columns if c != TARGET_COL]
    X = df[feature_cols]

    print(f"Scoring {len(X):,} transactions...")

    # Predict
    xgb_probs = xgb.predict_proba(X)[:, 1]
    iso_votes  = iso.predict(X)  # -1 = anomaly

    # Ensemble
    final_probs = []
    for prob, vote in zip(xgb_probs, iso_votes):
        if prob > 0.80:
            final_probs.append(prob)
        elif prob > 0.35 and vote == -1:
            final_probs.append(min(prob + 0.15, 1.0))
        else:
            final_probs.append(prob)
    final_probs = np.array(final_probs)

    # Build report
    results_df = df.copy()
    results_df['fraud_probability'] = np.round(final_probs, 4)
    results_df['is_fraud_predicted'] = (final_probs >= threshold).astype(int)
    results_df['risk_level']         = [risk_label(p) for p in final_probs]
    results_df['if_anomaly']         = (iso_votes == -1).astype(int)
    results_df['scored_at']          = datetime.now().isoformat()

    # Summary stats
    total    = len(results_df)
    flagged  = results_df['is_fraud_predicted'].sum()
    critical = (results_df['risk_level'] == 'CRITICAL').sum()
    high     = (results_df['risk_level'] == 'HIGH').sum()

    print()
    print("-" * 40)
    print(f"  Total Transactions  : {total:,}")
    print(f"  Flagged as Fraud    : {flagged:,}  ({100*flagged/total:.2f}%)")
    print(f"  Critical Risk       : {critical:,}")
    print(f"  High Risk           : {high:,}")
    print(f"  Avg Fraud Prob      : {final_probs.mean():.4f}")
    print(f"  Max Fraud Prob      : {final_probs.max():.4f}")
    print("-" * 40)

    # Top suspicious transactions
    top_fraud = results_df.nlargest(5, 'fraud_probability')[
        ['fraud_probability', 'risk_level', 'amount', 'is_new_device']
    ] if 'amount' in results_df.columns else results_df.nlargest(5, 'fraud_probability')

    print("\n  TOP 5 HIGHEST RISK TRANSACTIONS:")
    print(top_fraud.to_string(index=False))

    # Save report
    if output_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"logs/batch_report_{ts}.csv"
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    results_df.to_csv(output_path, index=False)
    print(f"\n  Full report saved to: {output_path}")
    print("=" * 60)
    return results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FraudShield AI Batch Scorer")
    parser.add_argument('--input',  type=str, default=None, help="Path to CSV input")
    parser.add_argument('--output', type=str, default=None, help="Path to CSV output")
    args = parser.parse_args()
    run_batch_scoring(args.input, args.output)
