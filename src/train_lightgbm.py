"""
LightGBM Trainer — Fast gradient boosting for large-scale fraud detection.
Complements XGBoost: faster on large datasets and handles categorical features natively.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import joblib
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import mlflow
import mlflow.lightgbm

from config import FEATURES_DATA_PATH, MODELS_DIR, TARGET_COL, TEST_SIZE, RANDOM_STATE

LGB_MODEL_PATH = os.path.join(MODELS_DIR, 'lightgbm_model.pkl')


def train_lightgbm():
    print("Loading feature data...")
    try:
        df = pd.read_csv(FEATURES_DATA_PATH)
    except FileNotFoundError:
        print("Features not found. Run feature_engineering.py first.")
        return

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    print(f"Class distribution before SMOTE:\n{y.value_counts()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    if sum(y_train == 1) > 5:
        smote = SMOTE(random_state=RANDOM_STATE)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        print(f"After SMOTE:\n{y_train.value_counts()}")

    print("Training LightGBM model...")
    mlflow.set_experiment("Fraud_Detection_LightGBM")

    with mlflow.start_run():
        lgb_model = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            class_weight='balanced',
            random_state=RANDOM_STATE,
            verbose=-1,
        )
        lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False),
                       lgb.log_evaluation(period=-1)]
        )

        joblib.dump(lgb_model, LGB_MODEL_PATH)
        mlflow.lightgbm.log_model(lgb_model, "model")
        print(f"LightGBM model saved to {LGB_MODEL_PATH}")

    return lgb_model


if __name__ == "__main__":
    train_lightgbm()
