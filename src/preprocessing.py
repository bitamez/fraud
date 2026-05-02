import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from config import RAW_DATA_PATH, PROCESSED_DATA_PATH, SCALER_PATH, CATEGORICAL_FEATURES, NUMERICAL_FEATURES

def load_data(filepath):
    try:
        return pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"File not found: {filepath}")
        return None

def clean_data(df):
    """Handle missing values and duplicates."""
    df = df.drop_duplicates()
    
    # Fill numeric missing with median
    for col in df.select_dtypes(include=['float64', 'int64']).columns:
        if col != 'label':
            df[col] = df[col].fillna(df[col].median())
            
    # Fill categorical missing with 'Unknown'
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].fillna('Unknown')
        
    return df

def preprocess_data(df, is_training=True):
    """Encode categoricals and scale numericals."""
    processed_df = df.copy()
    
    # Label Encoding for categoricals (simplified for MVP, robust approach would use OneHotEncoding)
    for col in CATEGORICAL_FEATURES:
        if col in processed_df.columns:
            le = LabelEncoder()
            processed_df[col] = le.fit_transform(processed_df[col].astype(str))
            
    # Scaling numericals
    scaler = StandardScaler()
    num_cols = [c for c in NUMERICAL_FEATURES if c in processed_df.columns]
    
    if num_cols:
        if is_training:
            processed_df[num_cols] = scaler.fit_transform(processed_df[num_cols])
            joblib.dump(scaler, SCALER_PATH)
        else:
            try:
                scaler = joblib.load(SCALER_PATH)
                processed_df[num_cols] = scaler.transform(processed_df[num_cols])
            except Exception as e:
                print(f"Could not load scaler: {e}")
                
    # Parse timestamps
    if 'timestamp' in processed_df.columns:
        processed_df['timestamp'] = pd.to_datetime(processed_df['timestamp'])
        
    return processed_df

if __name__ == "__main__":
    print("Loading raw data...")
    df = load_data(RAW_DATA_PATH)
    if df is not None:
        print("Cleaning data...")
        df_clean = clean_data(df)
        print("Preprocessing data...")
        df_processed = preprocess_data(df_clean, is_training=True)
        df_processed.to_csv(PROCESSED_DATA_PATH, index=False)
        print(f"Processed data saved to {PROCESSED_DATA_PATH}")
    else:
        print("Please place your raw data at the correct path to run preprocessing.")
