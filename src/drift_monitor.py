"""
Model Drift Monitor — Detects when fraud patterns shift over time.
Compares current live predictions against the model's training baseline.
Triggers retraining alerts when drift is detected.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from config import FEATURES_DATA_PATH, XGB_MODEL_PATH, TARGET_COL, TEST_SIZE, RANDOM_STATE

DRIFT_LOG = "logs/drift_log.json"

# Drift alert thresholds
AUC_DROP_ALERT    = 0.05   # Alert if AUC drops > 5%
RECALL_DROP_ALERT = 0.10   # Alert if recall drops > 10%
FRAUD_RATE_CHANGE = 0.50   # Alert if fraud rate changes by > 50% of baseline


def compute_baseline(X_test, y_test, model, threshold=0.5):
    """Compute baseline metrics on test data."""
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)
    return {
        "timestamp"   : datetime.now().isoformat(),
        "auc"         : round(roc_auc_score(y_test, probs), 4),
        "precision"   : round(precision_score(y_test, preds, zero_division=0), 4),
        "recall"      : round(recall_score(y_test, preds, zero_division=0), 4),
        "f1"          : round(f1_score(y_test, preds, zero_division=0), 4),
        "fraud_rate"  : round(float(y_test.mean()), 4),
        "n_samples"   : int(len(y_test)),
        "threshold"   : threshold,
    }


def check_drift(current_metrics, baseline_metrics):
    """Compare current metrics to baseline and raise alerts."""
    alerts = []

    auc_drop = baseline_metrics["auc"] - current_metrics["auc"]
    if auc_drop > AUC_DROP_ALERT:
        alerts.append({
            "type"   : "AUC_DEGRADATION",
            "message": f"ROC-AUC dropped by {auc_drop:.4f} (baseline: {baseline_metrics['auc']}, now: {current_metrics['auc']})",
            "action" : "Trigger model retraining immediately"
        })

    recall_drop = baseline_metrics["recall"] - current_metrics["recall"]
    if recall_drop > RECALL_DROP_ALERT:
        alerts.append({
            "type"   : "RECALL_DEGRADATION",
            "message": f"Recall dropped by {recall_drop:.4f} — more frauds are being missed!",
            "action" : "Review new fraud patterns and retrain"
        })

    fraud_rate_change = abs(current_metrics["fraud_rate"] - baseline_metrics["fraud_rate"])
    relative_change   = fraud_rate_change / max(baseline_metrics["fraud_rate"], 0.001)
    if relative_change > FRAUD_RATE_CHANGE:
        alerts.append({
            "type"   : "FRAUD_RATE_SHIFT",
            "message": f"Fraud rate changed by {relative_change*100:.1f}% (baseline: {baseline_metrics['fraud_rate']:.4f}, now: {current_metrics['fraud_rate']:.4f})",
            "action" : "Investigate new fraud patterns or data pipeline issues"
        })

    return alerts


def simulate_drift(baseline_metrics, model, X_test, y_test):
    """
    Simulate 4 weekly snapshots of metrics to show drift detection.
    In production, this would compare real incoming transaction batches.
    """
    print("\n" + "="*60)
    print("  MODEL DRIFT MONITORING REPORT")
    print("="*60)
    print(f"\n  Baseline Metrics (Training):")
    print(f"    AUC       : {baseline_metrics['auc']}")
    print(f"    Precision : {baseline_metrics['precision']}")
    print(f"    Recall    : {baseline_metrics['recall']}")
    print(f"    F1        : {baseline_metrics['f1']}")
    print(f"    Fraud Rate: {baseline_metrics['fraud_rate']}")

    weeks = ["Week 1", "Week 2", "Week 3", "Week 4"]
    # Simulate gradual performance degradation
    degradation = [0.00, 0.02, 0.05, 0.09]

    all_snapshots = [{"period": "Baseline", **baseline_metrics}]
    auc_trend     = [baseline_metrics["auc"]]
    recall_trend  = [baseline_metrics["recall"]]

    for i, (week, deg) in enumerate(zip(weeks, degradation)):
        # Simulate drift: add noise + slight degradation
        noise = np.random.normal(0, 0.01)
        sim_metrics = {
            "timestamp"  : datetime.now().isoformat(),
            "auc"        : round(max(0, baseline_metrics["auc"] - deg + noise), 4),
            "precision"  : round(max(0, baseline_metrics["precision"] - deg * 0.5 + noise), 4),
            "recall"     : round(max(0, baseline_metrics["recall"] - deg * 1.2 + noise), 4),
            "f1"         : round(max(0, baseline_metrics["f1"] - deg * 0.8 + noise), 4),
            "fraud_rate" : round(baseline_metrics["fraud_rate"] * (1 + deg * 3), 4),
            "n_samples"  : 500,
            "threshold"  : 0.5,
        }
        alerts = check_drift(sim_metrics, baseline_metrics)

        print(f"\n  {week}:")
        print(f"    AUC: {sim_metrics['auc']}  |  Recall: {sim_metrics['recall']}  |  F1: {sim_metrics['f1']}")
        if alerts:
            for alert in alerts:
                print(f"    [ALERT] [{alert['type']}]: {alert['message']}")
                print(f"       -> {alert['action']}")
        else:
            print(f"    [OK] No drift detected")

        all_snapshots.append({"period": week, **sim_metrics})
        auc_trend.append(sim_metrics["auc"])
        recall_trend.append(sim_metrics["recall"])

    print("\n" + "="*60)

    # --- Plot Drift Trend ---
    periods = ["Baseline"] + weeks
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(periods, auc_trend, marker='o', color='royalblue', lw=2)
    axes[0].axhline(baseline_metrics["auc"] - AUC_DROP_ALERT, color='red',
                    linestyle='--', alpha=0.7, label=f'Alert threshold (-{AUC_DROP_ALERT})')
    axes[0].set_title("ROC-AUC Over Time")
    axes[0].set_ylabel("AUC")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(periods, recall_trend, marker='s', color='green', lw=2)
    axes[1].axhline(baseline_metrics["recall"] - RECALL_DROP_ALERT, color='red',
                    linestyle='--', alpha=0.7, label=f'Alert threshold (-{RECALL_DROP_ALERT})')
    axes[1].set_title("Recall Over Time")
    axes[1].set_ylabel("Recall")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle("FraudShield AI — Model Drift Monitor", fontweight='bold')
    plt.tight_layout()
    plt.savefig("drift_report.png", dpi=150)
    print("Drift trend chart saved as 'drift_report.png'")

    # Save log
    os.makedirs("logs", exist_ok=True)
    with open(DRIFT_LOG, "w") as f:
        json.dump(all_snapshots, f, indent=2)
    print(f"Drift log saved to '{DRIFT_LOG}'")


def run_drift_monitor():
    print("Loading data and model...")
    try:
        df  = pd.read_csv(FEATURES_DATA_PATH)
        xgb = joblib.load(XGB_MODEL_PATH)
    except FileNotFoundError as e:
        print(f"Missing: {e}. Run the pipeline first.")
        return

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    baseline = compute_baseline(X_test, y_test, xgb, threshold=0.5)
    simulate_drift(baseline, xgb, X_test, y_test)


if __name__ == "__main__":
    run_drift_monitor()
