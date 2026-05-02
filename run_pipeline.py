"""
FraudShield AI -- Full Pipeline Orchestrator
Runs the complete ML pipeline end-to-end with one command.
Usage: py run_pipeline.py
"""

import subprocess
import sys
import os
import time

STEPS = [
    ("Generating realistic Ethiopian mobile money data", "src/data_simulator.py"),
    ("Preprocessing & cleaning",                        "src/preprocessing.py"),
    ("Feature engineering",                             "src/feature_engineering.py"),
    ("Training XGBoost (supervised)",                   "src/train_xgboost.py"),
    ("Hyperparameter tuning (Optuna)",                  "src/hyperparameter_tuning.py"),
    ("Training LightGBM (supervised, fast)",            "src/train_lightgbm.py"),
    ("Training Isolation Forest (unsupervised)",        "src/train_isolation_forest.py"),
    ("Training Autoencoder (Deep Learning)",            "src/train_autoencoder.py"),
    ("Evaluating models",                               "src/evaluate.py"),
    ("Optimizing decision threshold",                   "src/threshold_optimizer.py"),
    ("Running drift monitor",                           "src/drift_monitor.py"),
    ("Model comparison & SHAP visualizations",         "src/model_comparison.py"),
    ("Batch daily fraud scan",                          "src/batch_scorer.py"),
    ("Rule engine (BLOCK/FLAG/PASS decisions)",          "src/rule_engine.py"),
    ("Fraud ring detection (graph analysis)",            "src/fraud_ring_detector.py"),
    ("Behavioral sequence analyzer (Markov)",            "src/behavioral_sequence.py"),
    ("Active Learning (uncertainty sampling)",           "src/active_learning.py"),
    ("Adversarial AI Defense Testing",                  "src/adversarial_testing.py"),
    ("Auto-retraining check",                           "src/auto_retrain.py"),
    ("Running sample prediction",                       "src/predict.py"),
]


def run_step(label, script):
    print(f"\n{'='*60}")
    print(f"  STEP: {label}")
    print(f"{'='*60}")
    start  = time.time()
    result = subprocess.run([sys.executable, script], capture_output=False, text=True)
    elapsed = time.time() - start
    if result.returncode != 0:
        print(f"\n[FAILED]: {script} (exit code {result.returncode})")
        return False
    print(f"\n[OK] Done in {elapsed:.1f}s")
    return True


if __name__ == "__main__":
    print("\n" + "="*60)
    print("   FRAUDSHIELD AI --- FULL PIPELINE")
    print("="*60)
    print(f"  Total steps: {len(STEPS)}")

    passed = 0
    failed_at = None
    for label, script in STEPS:
        ok = run_step(label, script)
        if ok:
            passed += 1
        else:
            failed_at = label
            print(f"Stopping pipeline at: {label}")
            break

    print("\n" + "="*60)
    print(f"  Pipeline complete: {passed}/{len(STEPS)} steps succeeded")
    if passed == len(STEPS):
        print("  [SUCCESS] All steps passed! System is production ready.")
        print()
        print("  WHAT TO DO NEXT:")
        print("    >> Start REST API : py src/api.py")
        print("    >> Test API       : py test_api.py")
        print("    >> Swagger UI     : http://localhost:8000/docs")
        print("    >> Daily scan     : py src/batch_scorer.py")
        print("    >> Check drift    : py src/drift_monitor.py")
        print()
        print("  OUTPUT FILES:")
        print("    logs/model_comparison.png         - Model comparison chart")
        print("    logs/shap_summary_xgboost.png     - XGBoost SHAP feature impact")
        print("    logs/shap_summary_lightgbm.png    - LightGBM SHAP feature impact")
        print("    logs/pr_curve.png                 - Precision-Recall curve")
        print("    logs/drift_report.png             - Drift monitoring trend")
        print("    logs/batch_report_*.csv           - Daily fraud scan report")
        print("    models/thresholds.json            - Optimized decision thresholds")
    else:
        print(f"  [ERROR] Pipeline stopped at: {failed_at}")
    print("="*60)
