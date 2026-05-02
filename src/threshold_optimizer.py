"""
Threshold Optimizer — Business-cost based decision threshold tuning.
Real-world fraud detection doesn't use 0.5 by default.
Different business contexts need different thresholds:
  - Banking: maximize recall (catch all fraud, accept some false positives)
  - Payroll: maximize precision (don't block legitimate salaries)
  - Mobile Money: balance F1
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, roc_curve, f1_score
from config import FEATURES_DATA_PATH, XGB_MODEL_PATH, TARGET_COL, TEST_SIZE, RANDOM_STATE

# --- Business Cost Parameters ---
# Adjust these for your use case:
COST_FALSE_NEGATIVE = 1000  # Cost of missing a fraud (e.g. ETB 1000 loss)
COST_FALSE_POSITIVE = 50    # Cost of blocking a legit transaction (customer friction)


def find_optimal_threshold(y_true, y_probs, mode="f1"):
    """
    mode: 'f1'       → Best F1 (default, balanced)
          'recall'   → Best recall at min 60% precision (banking)
          'precision'→ Best precision at min 70% recall (payroll)
          'cost'     → Minimize total business cost
    """
    precision_arr, recall_arr, thresholds = precision_recall_curve(y_true, y_probs)

    if mode == "f1":
        f1_scores = 2 * (precision_arr * recall_arr) / (precision_arr + recall_arr + 1e-9)
        best_idx = np.argmax(f1_scores[:-1])
        best_threshold = float(thresholds[best_idx])
        best_score = float(f1_scores[best_idx])
        return best_threshold, best_score, "F1"

    elif mode == "recall":
        # Maximize recall where precision >= 60%
        valid = precision_arr[:-1] >= 0.60
        if not valid.any():
            print("Warning: Cannot achieve 60% precision. Relaxing to 40%.")
            valid = precision_arr[:-1] >= 0.40
        best_idx = np.argmax(recall_arr[:-1][valid])
        real_idx = np.where(valid)[0][best_idx]
        best_threshold = float(thresholds[real_idx])
        best_score = float(recall_arr[real_idx])
        return best_threshold, best_score, "Recall@60%Precision"

    elif mode == "precision":
        # Maximize precision where recall >= 70%
        valid = recall_arr[:-1] >= 0.70
        if not valid.any():
            print("Warning: Cannot achieve 70% recall. Relaxing to 50%.")
            valid = recall_arr[:-1] >= 0.50
        best_idx = np.argmax(precision_arr[:-1][valid])
        real_idx = np.where(valid)[0][best_idx]
        best_threshold = float(thresholds[real_idx])
        best_score = float(precision_arr[real_idx])
        return best_threshold, best_score, "Precision@70%Recall"

    elif mode == "cost":
        # Minimize total business cost
        costs = []
        for thresh in thresholds:
            preds = (y_probs >= thresh).astype(int)
            fn = ((preds == 0) & (y_true == 1)).sum()  # Missed frauds
            fp = ((preds == 1) & (y_true == 0)).sum()  # False alarms
            total_cost = (fn * COST_FALSE_NEGATIVE) + (fp * COST_FALSE_POSITIVE)
            costs.append(total_cost)
        best_idx = np.argmin(costs)
        best_threshold = float(thresholds[best_idx])
        return best_threshold, float(costs[best_idx]), "Min-Cost"


def run_threshold_analysis():
    print("Loading data and XGBoost model...")
    try:
        df = pd.read_csv(FEATURES_DATA_PATH)
        xgb = joblib.load(XGB_MODEL_PATH)
    except FileNotFoundError as e:
        print(f"Missing: {e}. Run the pipeline first.")
        return

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    y_probs = xgb.predict_proba(X_test)[:, 1]

    print("\n" + "="*55)
    print("  THRESHOLD OPTIMIZATION REPORT")
    print("="*55)

    results = {}
    for mode in ["f1", "recall", "precision", "cost"]:
        thresh, score, label = find_optimal_threshold(y_test, y_probs, mode=mode)
        preds = (y_probs >= thresh).astype(int)
        f1 = f1_score(y_test, preds, zero_division=0)
        results[mode] = {"threshold": thresh, "score": score, "f1": f1, "label": label}
        print(f"\n  Mode: {label}")
        print(f"    Threshold : {thresh:.3f}")
        print(f"    Score     : {score:.4f}")
        print(f"    F1        : {f1:.4f}")

    print("\n" + "="*55)
    print("  RECOMMENDATION:")
    print("    Banking/Mobile Money -> Use 'recall' mode threshold")
    print("    Payroll Fraud        -> Use 'precision' mode threshold")
    print("    General Purpose      -> Use 'f1' mode threshold")
    print("="*55)

    # Plot Precision-Recall curve
    precision_arr, recall_arr, thresholds = precision_recall_curve(y_test, y_probs)
    plt.figure(figsize=(9, 5))
    plt.plot(recall_arr, precision_arr, color='royalblue', lw=2, label='PR Curve')
    for mode, r in results.items():
        if mode != "cost":
            thresh = r["threshold"]
            # Find closest PR point
            idx = np.argmin(np.abs(thresholds - thresh))
            plt.scatter(recall_arr[idx], precision_arr[idx], s=100,
                        label=f"{r['label']} (t={thresh:.2f})", zorder=5)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("FraudShield AI — Precision-Recall Curve with Optimal Thresholds")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("pr_curve.png", dpi=150)
    print("\nPrecision-Recall curve saved as 'pr_curve.png'")

    # Save recommended thresholds
    import json
    with open("models/thresholds.json", "w") as f:
        json.dump({k: {"threshold": v["threshold"], "mode": v["label"]} for k, v in results.items()}, f, indent=2)
    print("Thresholds saved to 'models/thresholds.json'")


if __name__ == "__main__":
    run_threshold_analysis()
