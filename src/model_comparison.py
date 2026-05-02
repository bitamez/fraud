"""
Model Comparison & SHAP Visualization Report
Compares XGBoost vs LightGBM vs Isolation Forest and generates SHAP plots.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                              f1_score, average_precision_score)
from config import FEATURES_DATA_PATH, XGB_MODEL_PATH, IF_MODEL_PATH, TARGET_COL, TEST_SIZE, RANDOM_STATE

LGB_MODEL_PATH = os.path.join(os.path.dirname(XGB_MODEL_PATH), 'lightgbm_model.pkl')
REPORT_DIR = os.path.join(os.path.dirname(__file__), '..', 'logs')


def evaluate_model(model, X_test, y_test, name, threshold=0.5):
    """Evaluate a classifier and return metrics dict."""
    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs >= threshold).astype(int)
        auc   = roc_auc_score(y_test, probs)
        prauc = average_precision_score(y_test, probs)
    else:
        # Isolation Forest: -1 anomaly -> 1 fraud
        raw   = model.predict(X_test)
        preds = np.where(raw == -1, 1, 0)
        probs = preds.astype(float)
        auc   = roc_auc_score(y_test, probs)
        prauc = average_precision_score(y_test, probs)

    return {
        "Model"    : name,
        "ROC-AUC"  : round(auc, 4),
        "PR-AUC"   : round(prauc, 4),
        "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
        "Recall"   : round(recall_score(y_test, preds, zero_division=0), 4),
        "F1"       : round(f1_score(y_test, preds, zero_division=0), 4),
    }


def plot_shap(model, X_sample, model_name, out_dir):
    """Generate and save SHAP summary + bar plot."""
    try:
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        # Handle LightGBM returning list
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        # Summary dot plot
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_sample, show=False, plot_size=None)
        plt.title(f"{model_name} — SHAP Feature Impact", fontsize=13, fontweight='bold')
        plt.tight_layout()
        path1 = os.path.join(out_dir, f"shap_summary_{model_name.lower().replace(' ', '_')}.png")
        plt.savefig(path1, dpi=130)
        plt.close()

        # Bar plot (mean |SHAP|)
        plt.figure(figsize=(9, 5))
        shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
        plt.title(f"{model_name} — Mean |SHAP| Feature Importance", fontsize=13, fontweight='bold')
        plt.tight_layout()
        path2 = os.path.join(out_dir, f"shap_bar_{model_name.lower().replace(' ', '_')}.png")
        plt.savefig(path2, dpi=130)
        plt.close()

        print(f"  SHAP plots saved for {model_name}")
    except Exception as e:
        print(f"  SHAP failed for {model_name}: {e}")


def plot_comparison(results_df, out_dir):
    """Bar chart comparing all models across metrics."""
    metrics = ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1"]
    models  = results_df["Model"].tolist()
    x       = np.arange(len(metrics))
    width   = 0.25
    colors  = ['#2563EB', '#16A34A', '#DC2626']

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (_, row) in enumerate(results_df.iterrows()):
        vals = [row[m] for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=row['Model'],
                      color=colors[i % len(colors)], alpha=0.85)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{bar.get_height():.2f}", ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("FraudShield AI — Model Comparison Report", fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(out_dir, "model_comparison.png")
    plt.savefig(path, dpi=140)
    plt.close()
    print(f"  Model comparison chart saved: {path}")


def run_comparison():
    print("=" * 60)
    print("  FRAUDSHIELD AI -- MODEL COMPARISON & SHAP REPORT")
    print("=" * 60)

    try:
        df  = pd.read_csv(FEATURES_DATA_PATH)
        xgb = joblib.load(XGB_MODEL_PATH)
        iso = joblib.load(IF_MODEL_PATH)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        return

    # Try loading LightGBM (optional)
    lgb_model = None
    try:
        lgb_model = joblib.load(LGB_MODEL_PATH)
    except FileNotFoundError:
        print("  LightGBM model not found — run train_lightgbm.py to include it.")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_sample = shap.sample(X_test, min(200, len(X_test)), random_state=RANDOM_STATE)

    os.makedirs(REPORT_DIR, exist_ok=True)

    # Evaluate all models
    results = [evaluate_model(xgb, X_test, y_test, "XGBoost")]
    if lgb_model:
        results.append(evaluate_model(lgb_model, X_test, y_test, "LightGBM"))
    results.append(evaluate_model(iso, X_test, y_test, "Isolation Forest"))

    results_df = pd.DataFrame(results)

    print("\n  MODEL COMPARISON TABLE:")
    print(results_df.to_string(index=False))

    # Best model
    best = results_df.loc[results_df["ROC-AUC"].idxmax(), "Model"]
    print(f"\n  Best Model (by ROC-AUC): {best}")

    # Save comparison table
    results_df.to_csv(os.path.join(REPORT_DIR, "model_comparison.csv"), index=False)

    # SHAP plots
    print("\n  Generating SHAP visualizations...")
    plot_shap(xgb, X_sample, "XGBoost", REPORT_DIR)
    if lgb_model:
        plot_shap(lgb_model, X_sample, "LightGBM", REPORT_DIR)

    # Comparison bar chart
    print("\n  Generating model comparison chart...")
    plot_comparison(results_df, REPORT_DIR)

    print("\n" + "=" * 60)
    print("  All reports saved to: logs/")
    print("=" * 60)


if __name__ == "__main__":
    run_comparison()
