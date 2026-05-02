"""
Rule Engine — Hard business rules for fraud detection.
Runs BEFORE the ML model as a fast pre-filter.
Complements ML with explainable, regulatory-compliant decisions.

Rule philosophy:
  - BLOCK  : Automatic rejection (very high confidence fraud signal)
  - FLAG   : Send to ML model for deeper analysis
  - PASS   : Low risk, allow through
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from dataclasses import dataclass, field
from typing import List, Tuple
import pandas as pd
import json


@dataclass
class RuleResult:
    action: str          # "BLOCK", "FLAG", "PASS"
    triggered_rules: List[str] = field(default_factory=list)
    rule_score: float = 0.0


def apply_rules(tx: dict) -> RuleResult:
    """
    Apply all business rules to a transaction dict.
    Returns RuleResult with action and which rules fired.
    """
    triggered = []
    score = 0.0

    amount           = tx.get("amount", 0)
    failed_logins    = tx.get("failed_login_attempts", 0)
    is_new_device    = tx.get("is_new_device", 0)
    prev_fraud       = tx.get("previous_fraud_count", 0)
    velocity         = tx.get("velocity_1hr", 0)
    deviation        = tx.get("amount_deviation_ratio", 1)
    is_night         = tx.get("is_night_tx", 0)
    account_age      = tx.get("account_age_days", 999)
    country          = tx.get("country", 0)
    hour             = tx.get("hour_of_day", 12)
    daily_count      = tx.get("daily_tx_count", 0)
    heuristic        = tx.get("heuristic_risk_score", 0)

    # ============================================================
    # BLOCK RULES — Automatic rejection
    # ============================================================

    # Rule B1: Previous confirmed fraudster
    if prev_fraud >= 2:
        triggered.append("B1: Account has 2+ prior fraud cases — AUTO BLOCK")
        score += 10.0

    # Rule B2: Extreme velocity — more than 10 tx in last hour
    if velocity >= 10:
        triggered.append("B2: Extreme transaction velocity (>=10/hr) — AUTO BLOCK")
        score += 8.0

    # Rule B3: Very large amount + new device + night
    if amount > 10000 and is_new_device == 1 and is_night == 1:
        triggered.append("B3: Large amount + new device + night — AUTO BLOCK")
        score += 9.0

    # Rule B4: New account (< 3 days) + large amount (> ETB 5000)
    if account_age < 3 and amount > 5000:
        triggered.append("B4: New account (<3 days) with large transfer — AUTO BLOCK")
        score += 8.5

    # ============================================================
    # FLAG RULES — Send to ML model
    # ============================================================

    # Rule F1: New device + multiple failed logins
    if is_new_device == 1 and failed_logins >= 3:
        triggered.append("F1: New device with 3+ failed logins")
        score += 3.0

    # Rule F2: Amount > 5x 30-day average
    if deviation > 5:
        triggered.append(f"F2: Amount is {deviation:.1f}x the 30-day average")
        score += 2.5

    # Rule F3: Midnight transactions (00:00 - 04:00) with new device
    if hour in range(0, 4) and is_new_device == 1:
        triggered.append("F3: Midnight transaction from new device")
        score += 2.0

    # Rule F4: Foreign country (non-ET)
    if country != 0:
        triggered.append(f"F4: Transaction from foreign country (code={country})")
        score += 2.0

    # Rule F5: High daily count (possible card testing)
    if daily_count >= 15:
        triggered.append(f"F5: High daily transaction count ({daily_count} today)")
        score += 2.0

    # Rule F6: Previous fraud history
    if prev_fraud == 1:
        triggered.append("F6: Account has 1 prior fraud case")
        score += 3.0

    # Rule F7: High heuristic risk score
    if heuristic >= 5:
        triggered.append(f"F7: High heuristic risk score ({heuristic:.1f})")
        score += 2.0

    # ============================================================
    # Determine Action
    # ============================================================
    block_rules = [r for r in triggered if r.startswith("B")]

    if block_rules:
        action = "BLOCK"
    elif score >= 3.0:
        action = "FLAG"
    else:
        action = "PASS"

    return RuleResult(action=action, triggered_rules=triggered, rule_score=round(score, 2))


def run_rule_engine_on_batch(csv_path: str, output_path: str = None):
    """Run the rule engine on a full CSV batch."""
    print("=" * 60)
    print("  FRAUDSHIELD AI -- RULE ENGINE BATCH RUN")
    print("=" * 60)

    df = pd.read_csv(csv_path)
    print(f"Processing {len(df):,} transactions...")

    actions      = []
    rule_scores  = []
    rules_fired  = []

    for _, row in df.iterrows():
        result = apply_rules(row.to_dict())
        actions.append(result.action)
        rule_scores.append(result.rule_score)
        rules_fired.append(" | ".join(result.triggered_rules) if result.triggered_rules else "None")

    df["rule_action"]     = actions
    df["rule_score"]      = rule_scores
    df["rules_triggered"] = rules_fired

    # Summary
    block_count = actions.count("BLOCK")
    flag_count  = actions.count("FLAG")
    pass_count  = actions.count("PASS")
    total       = len(df)

    print(f"\n  Rule Engine Decision Summary:")
    print(f"  {'BLOCK':<10}: {block_count:>5}  ({100*block_count/total:.2f}%)")
    print(f"  {'FLAG':<10}: {flag_count:>5}  ({100*flag_count/total:.2f}%)")
    print(f"  {'PASS':<10}: {pass_count:>5}  ({100*pass_count/total:.2f}%)")
    print(f"  {'TOTAL':<10}: {total:>5}")

    if output_path is None:
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"logs/rule_engine_report_{ts}.csv"

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n  Report saved to: {output_path}")
    print("=" * 60)
    return df


def demo_single_transaction():
    """Test the rule engine on individual fraud scenarios."""
    print("=" * 60)
    print("  RULE ENGINE -- SINGLE TRANSACTION DEMO")
    print("=" * 60)

    scenarios = [
        ("Normal TX", {"amount": 200, "is_new_device": 0, "failed_login_attempts": 0,
                       "velocity_1hr": 1, "amount_deviation_ratio": 1.1,
                       "is_night_tx": 0, "account_age_days": 500,
                       "previous_fraud_count": 0, "country": 0,
                       "hour_of_day": 10, "daily_tx_count": 2, "heuristic_risk_score": 0}),
        ("Account Takeover", {"amount": 9000, "is_new_device": 1, "failed_login_attempts": 5,
                              "velocity_1hr": 3, "amount_deviation_ratio": 45.0,
                              "is_night_tx": 1, "account_age_days": 300,
                              "previous_fraud_count": 0, "country": 1,
                              "hour_of_day": 2, "daily_tx_count": 8, "heuristic_risk_score": 7}),
        ("Fraud Ring Member", {"amount": 500, "is_new_device": 0, "failed_login_attempts": 0,
                               "velocity_1hr": 12, "amount_deviation_ratio": 2.5,
                               "is_night_tx": 0, "account_age_days": 200,
                               "previous_fraud_count": 2, "country": 0,
                               "hour_of_day": 14, "daily_tx_count": 22, "heuristic_risk_score": 4}),
        ("New Account Fraud", {"amount": 45000, "is_new_device": 1, "failed_login_attempts": 1,
                               "velocity_1hr": 2, "amount_deviation_ratio": 300.0,
                               "is_night_tx": 0, "account_age_days": 1,
                               "previous_fraud_count": 0, "country": 0,
                               "hour_of_day": 9, "daily_tx_count": 3, "heuristic_risk_score": 2}),
    ]

    for name, tx in scenarios:
        result = apply_rules(tx)
        print(f"\n  [{name}]")
        print(f"    Action      : {result.action}")
        print(f"    Rule Score  : {result.rule_score}")
        if result.triggered_rules:
            for r in result.triggered_rules:
                print(f"    - {r}")
        else:
            print(f"    - No rules triggered")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    demo_single_transaction()

    # Run on the features CSV
    features_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'transactions_features.csv')
    if os.path.exists(features_path):
        run_rule_engine_on_batch(features_path)
