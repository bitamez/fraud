import pandas as pd
import numpy as np
import os
import random
from datetime import datetime, timedelta

from src.config import RAW_DATA_PATH, DATA_DIR

def generate_synthetic_data(num_samples=1000):
    np.random.seed(42)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(RAW_DATA_PATH), exist_ok=True)
    
    # Create base data
    data = {
        'transaction_id': [f'TXN{i:05d}' for i in range(num_samples)],
        'user_id': [f'USR{np.random.randint(1, 100):03d}' for _ in range(num_samples)],
        'receiver_id': [f'REC{np.random.randint(1, 50):03d}' for _ in range(num_samples)],
        'amount': np.random.lognormal(mean=3, sigma=1, size=num_samples), # Skewed amounts
        'currency': ['USD'] * num_samples, # Simplified
        'payment_method': np.random.choice(['credit_card', 'bank_transfer', 'mobile_money'], num_samples),
        'merchant_category': np.random.choice(['retail', 'travel', 'electronics', 'food'], num_samples),
        'device_id': [f'DEV{np.random.randint(1, 200):03d}' for _ in range(num_samples)],
        'ip_address': [f'192.168.1.{np.random.randint(1, 255)}' for _ in range(num_samples)],
        'country': np.random.choice(['US', 'CA', 'GB', 'FR', 'NG'], num_samples),
        'city': np.random.choice(['New York', 'Toronto', 'London', 'Paris', 'Lagos'], num_samples),
        'latitude': np.random.uniform(-90, 90, num_samples),
        'longitude': np.random.uniform(-180, 180, num_samples),
        'account_age_days': np.random.randint(1, 1000, num_samples),
        'is_new_device': np.random.choice([0, 1], num_samples, p=[0.9, 0.1]),
        'failed_login_attempts': np.random.poisson(lam=0.2, size=num_samples),
        'previous_fraud_count': np.random.choice([0, 1, 2], num_samples, p=[0.98, 0.015, 0.005]),
        'daily_tx_count': np.random.poisson(lam=2, size=num_samples),
        'weekly_tx_count': np.random.poisson(lam=10, size=num_samples),
        'monthly_tx_count': np.random.poisson(lam=40, size=num_samples),
        'avg_tx_amount_7d': np.random.uniform(10, 500, num_samples),
        'avg_tx_amount_30d': np.random.uniform(10, 500, num_samples),
        'label': np.random.choice([0, 1], num_samples, p=[0.95, 0.05]) # 5% fraud rate for testing
    }
    
    # Generate sequential timestamps
    start_time = datetime.now() - timedelta(days=30)
    timestamps = [start_time + timedelta(minutes=random.randint(1, 40000)) for _ in range(num_samples)]
    timestamps.sort() # Sort to simulate a time series
    data['timestamp'] = timestamps
    
    df = pd.DataFrame(data)
    
    # Inject some fraud patterns explicitly
    fraud_indices = df[df['label'] == 1].index
    
    # Pattern 1: High amounts for fraud
    df.loc[fraud_indices[:len(fraud_indices)//2], 'amount'] = np.random.uniform(1000, 5000, len(fraud_indices)//2)
    
    # Pattern 2: New devices and failed logins for fraud
    df.loc[fraud_indices, 'is_new_device'] = np.random.choice([0, 1], len(fraud_indices), p=[0.2, 0.8])
    df.loc[fraud_indices, 'failed_login_attempts'] = np.random.randint(2, 6, len(fraud_indices))
    
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Synthetic dataset with {num_samples} records saved to {RAW_DATA_PATH}")

if __name__ == "__main__":
    generate_synthetic_data()
