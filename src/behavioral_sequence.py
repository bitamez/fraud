"""
Behavioral Sequence Analyzer
Analyzes sequence of user transactions to detect anomalies.
Uses Markov Chain transition matrices to model normal behavior.
If a user makes a sequence of transactions that is highly improbable
based on their past behavior (e.g., Login -> Change Password -> Large Transfer),
it flags the sequence as suspicious.

(Lightweight alternative to LSTM, zero heavy dependencies)
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
from collections import defaultdict
import json
from config import RAW_DATA_PATH

class BehavioralSequenceModel:
    def __init__(self):
        # Maps (state_A) -> dict of (state_B -> count)
        self.transitions = defaultdict(lambda: defaultdict(int))
        self.state_counts = defaultdict(int)
        self.vocab = set()

    def _get_state(self, row):
        """Map a transaction to a categorical state."""
        amount_bucket = "Low"
        amt = row.get("amount", 0)
        if amt > 10000:
            amount_bucket = "High"
        elif amt > 1000:
            amount_bucket = "Med"

        category = row.get("merchant_category", 0)
        method = row.get("payment_method", 0)
        night = row.get("is_night_tx", 0)
        
        # E.g., "Cat2_Method1_MedAmt_Night0"
        return f"C{category}_M{method}_{amount_bucket}_N{night}"

    def fit(self, df: pd.DataFrame):
        """Train the Markov model on sequences of user transactions."""
        print("Training Behavioral Sequence Model...")
        # Sort by user and time
        df = df.sort_values(by=["user_id", "timestamp"])
        
        current_user = None
        prev_state = None
        
        for _, row in df.iterrows():
            user = row.get("user_id")
            state = self._get_state(row)
            self.vocab.add(state)
            
            if user != current_user:
                # New user sequence
                current_user = user
                prev_state = "START"
            
            self.transitions[prev_state][state] += 1
            self.state_counts[prev_state] += 1
            prev_state = state
            
    def predict_sequence_score(self, sequence: list) -> float:
        """
        Calculate the negative log likelihood of a sequence.
        Higher score = more anomalous.
        """
        if not sequence:
            return 0.0
            
        nll = 0.0
        prev_state = "START"
        
        for state in sequence:
            # Add smoothing (Laplace)
            count_A_to_B = self.transitions[prev_state].get(state, 0)
            count_A = self.state_counts.get(prev_state, 0)
            
            vocab_size = len(self.vocab)
            # P(B | A)
            prob = (count_A_to_B + 1) / (count_A + vocab_size)
            
            nll -= np.log(prob)
            prev_state = state
            
        return nll / len(sequence)  # Normalize by length

def run_sequence_analysis():
    print("=" * 60)
    print("  FRAUDSHIELD AI -- BEHAVIORAL SEQUENCE ANALYZER")
    print("=" * 60)

    try:
        df = pd.read_csv(RAW_DATA_PATH)
    except FileNotFoundError:
        print(f"[ERROR] Raw data not found at {RAW_DATA_PATH}")
        return

    # To create time sequences, we need the timestamp parsed
    if 'timestamp' not in df.columns:
        print("[ERROR] Timestamp column required for sequence analysis.")
        return
        
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Train the model
    model = BehavioralSequenceModel()
    model.fit(df)
    
    print(f"  Vocab Size (Unique States): {len(model.vocab)}")
    
    # Test on a few users
    print("\n  Scoring User Sequences:")
    
    user_scores = []
    df_sorted = df.sort_values(by=["user_id", "timestamp"])
    
    for user_id, group in df_sorted.groupby("user_id"):
        seq = [model._get_state(row) for _, row in group.iterrows()]
        score = model.predict_sequence_score(seq)
        
        # Check if user had any fraud labels
        has_fraud = group.get('label', pd.Series([0])).max()
        
        user_scores.append({
            "user_id": user_id,
            "seq_len": len(seq),
            "anomaly_score": round(score, 4),
            "has_fraud": bool(has_fraud)
        })
        
    results_df = pd.DataFrame(user_scores)
    results_df = results_df.sort_values(by="anomaly_score", ascending=False)
    
    print(results_df.head(15).to_string(index=False))
    
    # Save the model
    os.makedirs("models", exist_ok=True)
    
    model_data = {
        "transitions": {k: dict(v) for k, v in model.transitions.items()},
        "state_counts": dict(model.state_counts),
        "vocab": list(model.vocab)
    }
    with open("models/behavioral_markov.json", "w") as f:
        json.dump(model_data, f)
        
    print("\n  Behavioral model saved to: models/behavioral_markov.json")
    print("=" * 60)


if __name__ == "__main__":
    run_sequence_analysis()
