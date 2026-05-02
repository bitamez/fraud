import os
from pathlib import Path

# Project Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_PATH = os.path.join(DATA_DIR, 'raw', 'transactions.csv')
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, 'processed', 'transactions_processed.csv')
FEATURES_DATA_PATH = os.path.join(DATA_DIR, 'processed', 'transactions_features.csv')

MODELS_DIR = os.path.join(BASE_DIR, 'models')
XGB_MODEL_PATH = os.path.join(MODELS_DIR, 'xgboost_model.pkl')
IF_MODEL_PATH = os.path.join(MODELS_DIR, 'isolation_model.pkl')
SCALER_PATH = os.path.join(MODELS_DIR, 'scaler.pkl')

# Model Parameters
TARGET_COL = 'label'
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Features
CATEGORICAL_FEATURES = ['currency', 'payment_method', 'merchant_category', 'country', 'city']
NUMERICAL_FEATURES = ['amount', 'account_age_days', 'failed_login_attempts', 
                     'previous_fraud_count', 'daily_tx_count', 'weekly_tx_count', 
                     'monthly_tx_count', 'avg_tx_amount_7d', 'avg_tx_amount_30d']
