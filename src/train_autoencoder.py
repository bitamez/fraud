"""
Deep Learning Autoencoder for Anomaly Detection
Uses a Neural Network to learn the "normal" transaction patterns.
When a fraud transaction comes in, the network struggles to reconstruct it,
resulting in a high "Reconstruction Error", which we use as a fraud score.

(Implemented using scikit-learn's MLPRegressor to avoid heavy PyTorch/TF dependencies)
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, roc_auc_score, precision_recall_curve

from config import FEATURES_DATA_PATH, MODELS_DIR, TARGET_COL, RANDOM_STATE

AE_MODEL_PATH = os.path.join(MODELS_DIR, 'autoencoder_model.pkl')
AE_THRESHOLD_PATH = os.path.join(MODELS_DIR, 'autoencoder_threshold.json')


def train_autoencoder():
    print("=" * 60)
    print("  FRAUDSHIELD AI -- DEEP AUTOENCODER TRAINING")
    print("=" * 60)

    print("Loading feature data...")
    try:
        df = pd.read_csv(FEATURES_DATA_PATH)
    except FileNotFoundError:
        print("Features not found. Run feature_engineering.py first.")
        return

    # Split features and labels
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # ONLY train the autoencoder on NORMAL transactions (label == 0)
    # This teaches it what "normal" looks like.
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    X_train_normal = X_train_full[y_train_full == 0]

    print(f"Training Autoencoder on {len(X_train_normal)} normal transactions...")

    # Build a bottleneck neural network
    # Input -> 16 -> 8 (bottleneck) -> 16 -> Output
    autoencoder = MLPRegressor(
        hidden_layer_sizes=(16, 8, 16),
        activation='relu',
        solver='adam',
        max_iter=200,
        random_state=RANDOM_STATE,
        early_stopping=True,
        validation_fraction=0.1,
        verbose=False
    )

    # Train to predict its own input
    autoencoder.fit(X_train_normal, X_train_normal)

    print("Training complete. Calculating reconstruction errors...")

    # Test the model on the mixed test set
    X_test_pred = autoencoder.predict(X_test)
    
    # Calculate Mean Squared Error per row (Reconstruction Error)
    reconstruction_errors = np.mean(np.square(X_test - X_test_pred), axis=1)

    # Evaluate how well Reconstruction Error predicts Fraud
    auc = roc_auc_score(y_test, reconstruction_errors)
    print(f"Autoencoder Anomaly ROC-AUC: {auc:.4f}")

    # Find the optimal threshold for reconstruction error
    precision, recall, thresholds = precision_recall_curve(y_test, reconstruction_errors)
    
    # We want a threshold that catches anomalies (high recall) while maintaining decent precision
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-9)
    best_idx = np.argmax(f1_scores[:-1])
    optimal_threshold = thresholds[best_idx]
    
    print(f"Optimal Reconstruction Error Threshold: {optimal_threshold:.4f}")

    # Save model and threshold
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(autoencoder, AE_MODEL_PATH)
    
    import json
    with open(AE_THRESHOLD_PATH, 'w') as f:
        json.dump({"threshold": float(optimal_threshold)}, f)

    print(f"\nAutoencoder saved to {AE_MODEL_PATH}")
    print("=" * 60)

    return autoencoder, optimal_threshold


if __name__ == "__main__":
    train_autoencoder()
