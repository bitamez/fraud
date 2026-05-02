import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
import mlflow
import mlflow.sklearn

from config import FEATURES_DATA_PATH, IF_MODEL_PATH, TARGET_COL, RANDOM_STATE

def train_isolation_forest():
    print("Loading feature data...")
    try:
        df = pd.read_csv(FEATURES_DATA_PATH)
    except FileNotFoundError:
        print("Features data not found. Run feature_engineering.py first.")
        return

    # Unsupervised method, so we drop the target for training
    # In a real scenario, you might train IF only on 'legitimate' data (novelty detection)
    # or on all data (outlier detection)
    X = df.drop(columns=[TARGET_COL]) if TARGET_COL in df.columns else df
    
    print("Training Isolation Forest model...")
    
    mlflow.set_experiment("Fraud_Detection_IsolationForest")
    
    with mlflow.start_run():
        # contamination assumes roughly 0.5% fraud rate
        if_model = IsolationForest(
            n_estimators=100,
            max_samples='auto',
            contamination=0.01,  
            random_state=RANDOM_STATE
        )
        
        if_model.fit(X)
        
        # Save model
        joblib.dump(if_model, IF_MODEL_PATH)
        mlflow.sklearn.log_model(if_model, "model")
        print(f"Isolation Forest model saved to {IF_MODEL_PATH}")
        
    return if_model

if __name__ == "__main__":
    train_isolation_forest()
