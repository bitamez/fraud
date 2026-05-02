import shap
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from config import FEATURES_DATA_PATH, XGB_MODEL_PATH, TARGET_COL, TEST_SIZE, RANDOM_STATE

def explain_model():
    print("Loading data and model for explainability...")
    try:
        df = pd.read_csv(FEATURES_DATA_PATH)
        xgb_model = joblib.load(XGB_MODEL_PATH)
    except FileNotFoundError as e:
        print(f"Required files missing: {e}")
        return

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    
    _, X_test, _, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    # We'll use a sample of the test set for SHAP to speed things up
    X_sample = shap.sample(X_test, 100)
    
    print("Calculating SHAP values...")
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_sample)
    
    print("Generating SHAP summary plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig('shap_summary.png')
    print("SHAP summary plot saved as 'shap_summary.png'")
    
    # Explain a single prediction (e.g., the first one in our sample)
    print("\nExplaining specific transaction (Index 0 in sample):")
    transaction = X_sample.iloc[0]
    prediction = xgb_model.predict_proba(transaction.values.reshape(1, -1))[0, 1]
    
    print(f"Fraud Probability: {prediction:.4f}")
    
    # Get top contributing features
    feature_contributions = pd.DataFrame({
        'Feature': X_sample.columns,
        'Contribution': shap_values[0]
    }).sort_values(by='Contribution', ascending=False)
    
    print("\nTop features increasing fraud risk:")
    print(feature_contributions.head(3))
    
    print("\nTop features decreasing fraud risk:")
    print(feature_contributions.tail(3))

if __name__ == "__main__":
    explain_model()
