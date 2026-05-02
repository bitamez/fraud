"""
Hyperparameter Tuning with Optuna
Automatically finds the absolute best hyperparameters for the XGBoost model
to maximize F1-Score on the fraud detection dataset.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import f1_score
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import optuna

from config import FEATURES_DATA_PATH, TARGET_COL, RANDOM_STATE

def objective(trial):
    """Optuna objective function for tuning XGBoost."""
    # 1. Load Data
    try:
        df = pd.read_csv(FEATURES_DATA_PATH)
    except FileNotFoundError:
        print("Features not found. Run feature_engineering.py first.")
        return 0.0

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # 3. SMOTE Oversampling
    if sum(y_train == 1) > 5:
        smote = SMOTE(random_state=RANDOM_STATE)
        X_train, y_train = smote.fit_resample(X_train, y_train)

    # 4. Suggest Hyperparameters
    param = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'gamma': trial.suggest_float('gamma', 0.0, 5.0),
        'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1.0, 10.0),
        'eval_metric': 'logloss',
        'random_state': RANDOM_STATE,
        'n_jobs': -1
    }

    # 5. Train Model
    model = xgb.XGBClassifier(**param)
    model.fit(X_train, y_train)

    # 6. Evaluate
    preds = model.predict(X_test)
    score = f1_score(y_test, preds)

    return score


def run_hyperparameter_tuning(n_trials=20):
    print("=" * 60)
    print("  FRAUDSHIELD AI -- HYPERPARAMETER TUNING (OPTUNA)")
    print("=" * 60)
    
    # Create Optuna study
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize")
    
    print(f"Starting {n_trials} trials to find optimal XGBoost parameters...")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print("\n" + "=" * 60)
    print("  TUNING COMPLETE")
    print("=" * 60)
    print(f"  Best F1-Score: {study.best_value:.4f}")
    print("  Best Parameters:")
    
    best_params = study.best_params
    for key, value in best_params.items():
        if isinstance(value, float):
            print(f"    {key}: {value:.4f}")
        else:
            print(f"    {key}: {value}")

    # Save best parameters
    import json
    os.makedirs("models", exist_ok=True)
    with open("models/xgboost_best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)
        
    print("\n  Best parameters saved to: models/xgboost_best_params.json")
    print("  (You can load these in train_xgboost.py for production training)")
    print("=" * 60)
    
    return best_params

if __name__ == "__main__":
    run_hyperparameter_tuning(n_trials=10)
