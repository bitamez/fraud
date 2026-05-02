"""
Auto-Retrainer
Checks drift log and automatically retrains the model if drift is detected.
Usage: py src/auto_retrain.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import json
import subprocess
from datetime import datetime

DRIFT_LOG = os.path.join(os.path.dirname(__file__), '..', 'logs', 'drift_log.json')
RETRAIN_LOG = os.path.join(os.path.dirname(__file__), '..', 'logs', 'retrain_log.json')

AUC_RETRAIN_THRESHOLD    = 0.05
RECALL_RETRAIN_THRESHOLD = 0.10


def check_should_retrain():
    """Read drift log and decide if retraining is needed."""
    try:
        with open(DRIFT_LOG) as f:
            snapshots = json.load(f)
    except FileNotFoundError:
        print("[INFO] No drift log found. Run drift_monitor.py first.")
        return False, "No drift log"

    if len(snapshots) < 2:
        return False, "Not enough snapshots"

    baseline = snapshots[0]
    latest   = snapshots[-1]

    auc_drop    = baseline['auc'] - latest['auc']
    recall_drop = baseline['recall'] - latest['recall']

    reasons = []
    if auc_drop > AUC_RETRAIN_THRESHOLD:
        reasons.append(f"AUC dropped by {auc_drop:.4f}")
    if recall_drop > RECALL_RETRAIN_THRESHOLD:
        reasons.append(f"Recall dropped by {recall_drop:.4f}")

    return len(reasons) > 0, reasons


def retrain():
    """Run the training scripts."""
    print("Starting retraining pipeline...")
    steps = [
        ("Preprocessing",      "src/preprocessing.py"),
        ("Feature Engineering","src/feature_engineering.py"),
        ("XGBoost Training",   "src/train_xgboost.py"),
        ("Isolation Forest",   "src/train_isolation_forest.py"),
    ]
    for label, script in steps:
        print(f"  Running {label}...")
        result = subprocess.run([sys.executable, script], capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  [FAILED] {script}")
            print(result.stderr[-500:])
            return False
        print(f"  [OK] {label} complete")
    return True


def run_auto_retrain():
    print("=" * 60)
    print("  FRAUDSHIELD AI -- AUTO-RETRAINER")
    print("=" * 60)
    print(f"  Checking drift log: {DRIFT_LOG}")

    should_retrain, reasons = check_should_retrain()

    if not should_retrain:
        print(f"\n  [OK] No retraining needed. ({reasons})")
        print("=" * 60)
        return

    print(f"\n  [ALERT] Drift detected! Reasons:")
    for r in reasons:
        print(f"    - {r}")
    print("\n  Initiating automatic retraining...")

    success = retrain()

    # Log retrain event
    os.makedirs(os.path.dirname(RETRAIN_LOG), exist_ok=True)
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "triggered_by": reasons,
        "success": success,
    }
    history = []
    try:
        with open(RETRAIN_LOG) as f:
            history = json.load(f)
    except Exception:
        pass
    history.append(log_entry)
    with open(RETRAIN_LOG, 'w') as f:
        json.dump(history, f, indent=2)

    if success:
        print("\n  [SUCCESS] Model retrained successfully!")
        print(f"  Retrain event logged to: {RETRAIN_LOG}")
    else:
        print("\n  [ERROR] Retraining failed. Check logs.")
    print("=" * 60)


if __name__ == "__main__":
    run_auto_retrain()
