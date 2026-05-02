"""
Adversarial Evasion Testing Module
Simulates how intelligent fraudsters might try to "hack" the AI.
It takes known blocked fraud transactions and applies minor perturbations
(e.g., splitting amounts, waiting a few hours) to see if it can trick
the XGBoost model into classifying the transaction as SAFE.

Measures the Adversarial Robustness of the model.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import joblib

from config import FEATURES_DATA_PATH, XGB_MODEL_PATH, TARGET_COL

def run_adversarial_testing():
    print("=" * 60)
    print("  FRAUDSHIELD AI -- ADVERSARIAL ROBUSTNESS TESTING")
    print("=" * 60)

    try:
        df = pd.read_csv(FEATURES_DATA_PATH)
        xgb_model = joblib.load(XGB_MODEL_PATH)
    except FileNotFoundError as e:
        print(f"[ERROR] Required files missing: {e}")
        return

    # 1. Find True Positives (Fraud that the model correctly caught)
    X = df.drop(columns=[TARGET_COL, 'transaction_id', 'timestamp'], errors='ignore')
    y = df[TARGET_COL]
    
    probs = xgb_model.predict_proba(X)[:, 1]
    
    # Get 100 true positive frauds
    fraud_indices = np.where((y == 1) & (probs > 0.5))[0]
    if len(fraud_indices) == 0:
        print("No caught frauds to test against.")
        return
        
    test_cases = fraud_indices[:100]
    print(f"Selecting {len(test_cases)} known fraudulent transactions to test evasion tactics...")
    
    successful_evasions = 0
    evasion_tactics_success = {
        "split_amount": 0,
        "wait_for_daytime": 0,
        "reduce_velocity": 0,
        "combined_stealth": 0
    }

    original_X = X.iloc[test_cases].copy()

    for idx, (original_idx, row) in enumerate(original_X.iterrows()):
        
        # Tactic 1: Split the amount into smaller chunks (reduce amount by 75%)
        hacked_1 = row.copy()
        hacked_1['amount'] *= 0.25
        if 'amount_deviation_ratio' in hacked_1:
            hacked_1['amount_deviation_ratio'] *= 0.25
            
        # Tactic 2: Wait for daytime (change night_tx to 0, hour to 14)
        hacked_2 = row.copy()
        if 'is_night_tx' in hacked_2: hacked_2['is_night_tx'] = 0
        if 'hour_of_day' in hacked_2: hacked_2['hour_of_day'] = 14
            
        # Tactic 3: Reduce Velocity (wait between transactions)
        hacked_3 = row.copy()
        if 'velocity_1hr' in hacked_3: hacked_3['velocity_1hr'] = max(1, hacked_3['velocity_1hr'] - 5)
        if 'time_since_last_tx' in hacked_3: hacked_3['time_since_last_tx'] += 86400  # Wait a full day
            
        # Tactic 4: Combined Stealth (do all of the above)
        hacked_4 = row.copy()
        hacked_4['amount'] *= 0.25
        if 'amount_deviation_ratio' in hacked_4: hacked_4['amount_deviation_ratio'] *= 0.25
        if 'is_night_tx' in hacked_4: hacked_4['is_night_tx'] = 0
        if 'velocity_1hr' in hacked_4: hacked_4['velocity_1hr'] = 1
        
        # Score the hacked transactions
        # Convert to DataFrame to maintain feature names
        tactics_df = pd.DataFrame([hacked_1, hacked_2, hacked_3, hacked_4])
        new_probs = xgb_model.predict_proba(tactics_df)[:, 1]
        
        evaded = False
        if new_probs[0] < 0.5:
            evasion_tactics_success["split_amount"] += 1
            evaded = True
        if new_probs[1] < 0.5:
            evasion_tactics_success["wait_for_daytime"] += 1
            evaded = True
        if new_probs[2] < 0.5:
            evasion_tactics_success["reduce_velocity"] += 1
            evaded = True
        if new_probs[3] < 0.5:
            evasion_tactics_success["combined_stealth"] += 1
            evaded = True
            
        if evaded:
            successful_evasions += 1

    robustness_score = 100 - (successful_evasions / len(test_cases) * 100)
    
    print("\n  [ADVERSARIAL ATTACK RESULTS]")
    print(f"  Total Attacks Attempted : {len(test_cases)}")
    print(f"  Successful Evasions     : {successful_evasions}")
    print(f"  Adversarial Robustness  : {robustness_score:.1f}%")
    
    print("\n  [VULNERABILITY BY TACTIC]")
    print(f"  - Amount Splitting       : {evasion_tactics_success['split_amount']} evasions")
    print(f"  - Time-shifting (Daytime): {evasion_tactics_success['wait_for_daytime']} evasions")
    print(f"  - Velocity Reduction     : {evasion_tactics_success['reduce_velocity']} evasions")
    print(f"  - Combined Stealth       : {evasion_tactics_success['combined_stealth']} evasions")
    
    if robustness_score < 80:
        print("\n  [WARNING] Model is vulnerable to intelligent evasion!")
        print("  Recommendation: Train on synthetically perturbed adversarial examples.")
    else:
        print("\n  [OK] Model is highly robust against standard evasion tactics.")

    print("=" * 60)

if __name__ == "__main__":
    run_adversarial_testing()
