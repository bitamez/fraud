import pandas as pd
import numpy as np
from config import PROCESSED_DATA_PATH, FEATURES_DATA_PATH

def create_features(df):
    """Generate velocity, deviation, and risk-based features."""
    if df is None or df.empty:
        return df
        
    df_feat = df.copy()
    
    # 1. Time-based features
    if 'timestamp' in df_feat.columns:
        df_feat['timestamp'] = pd.to_datetime(df_feat['timestamp'])
        df_feat['hour_of_day'] = df_feat['timestamp'].dt.hour
        df_feat['day_of_week'] = df_feat['timestamp'].dt.dayofweek
        df_feat['is_night_tx'] = df_feat['hour_of_day'].apply(lambda x: 1 if (x >= 0 and x <= 5) else 0)
        
        # Sort by user and time for rolling features
        if 'user_id' in df_feat.columns:
            df_feat = df_feat.sort_values(by=['user_id', 'timestamp'])
            
            # Time since last transaction
            df_feat['time_since_last_tx'] = df_feat.groupby('user_id')['timestamp'].diff().dt.total_seconds()
            df_feat['time_since_last_tx'] = df_feat['time_since_last_tx'].fillna(-1)
            
            # Short burst velocity (transactions in last hour) - approximated by rolling window if index is set
            # For simplicity in MVP without a true rolling window on time index:
            df_feat['velocity_1hr'] = df_feat.groupby('user_id')['timestamp'].transform(
                lambda x: x.diff().dt.total_seconds().lt(3600).astype(int).rolling(window=3, min_periods=1).sum()
            )

    # 2. Amount deviation features
    if 'amount' in df_feat.columns and 'avg_tx_amount_30d' in df_feat.columns:
        # Avoid division by zero
        safe_avg = df_feat['avg_tx_amount_30d'].replace(0, 1)
        df_feat['amount_deviation_ratio'] = df_feat['amount'] / safe_avg
        
    # 3. Simple Risk Score heuristic (before ML model)
    risk_score = pd.Series(np.zeros(len(df_feat)), index=df_feat.index)
    
    if 'is_new_device' in df_feat.columns:
        risk_score += df_feat['is_new_device'] * 2
        
    if 'failed_login_attempts' in df_feat.columns:
        risk_score += (df_feat['failed_login_attempts'] > 3).astype(int) * 3
        
    if 'is_night_tx' in df_feat.columns:
        risk_score += df_feat['is_night_tx'] * 1.5
        
    df_feat['heuristic_risk_score'] = risk_score
    
    # Drop IDs and Timestamp for ML
    cols_to_drop = ['transaction_id', 'user_id', 'receiver_id', 'device_id', 
                    'ip_address', 'timestamp', 'last_transaction_time']
    cols_to_drop = [c for c in cols_to_drop if c in df_feat.columns]
    df_feat = df_feat.drop(columns=cols_to_drop)
    
    return df_feat

if __name__ == "__main__":
    print("Loading processed data...")
    try:
        df = pd.read_csv(PROCESSED_DATA_PATH)
        print("Creating features...")
        df_features = create_features(df)
        df_features.to_csv(FEATURES_DATA_PATH, index=False)
        print(f"Features saved to {FEATURES_DATA_PATH}")
    except FileNotFoundError:
        print(f"Processed data not found at {PROCESSED_DATA_PATH}. Run preprocessing first.")
