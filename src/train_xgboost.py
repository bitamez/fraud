import sys
import os
import json
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import joblib
import xgboost as xgb
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import mlflow
import mlflow.xgboost

from config import FEATURES_DATA_PATH, XGB_MODEL_PATH, TARGET_COL, TEST_SIZE, RANDOM_STATE, MODELS_DIR

def train_xgboost():
    print("Loading feature data...")
    try:
        df = pd.read_csv(FEATURES_DATA_PATH)
    except FileNotFoundError:
        print("Features data not found. Run feature_engineering.py first.")
        return

    if TARGET_COL not in df.columns:
        print(f"Target column '{TARGET_COL}' not found in data.")
        return
        
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    
    print(f"Class distribution before SMOTE: \n{y.value_counts()}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print("Applying SMOTE to handle class imbalance...")
    # Only apply SMOTE to training data to avoid data leakage
    # Checking if there are enough samples for SMOTE (requires >1 samples of minority class)
    if sum(y_train == 1) > 5:
        smote = SMOTE(random_state=RANDOM_STATE)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
        print(f"Class distribution after SMOTE: \n{y_train_resampled.value_counts()}")
    else:
        print("Not enough fraud samples for SMOTE. Using original training data.")
        X_train_resampled, y_train_resampled = X_train, y_train

    print("Training XGBoost model...")
    mlflow.set_experiment("Fraud_Detection_XGBoost")
    
    # Load Optuna best params if they exist
    best_params_path = os.path.join(MODELS_DIR, "xgboost_best_params.json")
    if os.path.exists(best_params_path):
        import json
        with open(best_params_path, "r") as f:
            xgb_params = json.load(f)
        print("Loaded optimized hyperparameters from Optuna.")
    else:
        xgb_params = {
            'n_estimators': 200,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'scale_pos_weight': 1,
            'random_state': RANDOM_STATE,
            'n_jobs': -1
        }
        
    xgb_params['eval_metric'] = 'logloss'

    with mlflow.start_run():
        xgb_model = xgb.XGBClassifier(**xgb_params)
        
        xgb_model.fit(
            X_train_resampled, y_train_resampled,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        
        # Save model
        joblib.dump(xgb_model, XGB_MODEL_PATH)
        mlflow.xgboost.log_model(xgb_model, "model")
        print(f"XGBoost model saved to {XGB_MODEL_PATH}")
        
    return xgb_model

if __name__ == "__main__":
    train_xgboost()
