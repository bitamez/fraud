"""
FraudShield AI -- API Test Client
Tests the live REST API with multiple transaction scenarios.
Usage: py test_api.py
"""

import urllib.request
import urllib.error
import json

BASE_URL = "http://localhost:8000"

def post_predict(payload, label=""):
    data = json.dumps(payload).encode('utf-8')
    req  = urllib.request.Request(
        f"{BASE_URL}/predict",
        data=data,
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            result = json.loads(r.read().decode())
            print(f"\n  [{label}]")
            print(f"    Fraud Probability : {result['fraud_probability']}")
            print(f"    Risk Level        : {result['risk_level']}")
            print(f"    Is Fraud          : {result['is_fraud']}")
            print(f"    Confidence        : {result['confidence']}")
            print(f"    Reasons           : {', '.join(result['reason']) if result['reason'] else 'None'}")
            return result
    except urllib.error.URLError as e:
        print(f"\n  [ERROR] API not reachable: {e}")
        print("  Start the API first: py src/api.py")
        return None

# ---- Base feature template ----
BASE = {
    "amount": 200.0, "currency": 0, "payment_method": 0,
    "merchant_category": 0, "country": 0, "city": 0,
    "latitude": 9.03, "longitude": 38.74,
    "account_age_days": 500, "is_new_device": 0,
    "failed_login_attempts": 0, "previous_fraud_count": 0,
    "daily_tx_count": 2, "weekly_tx_count": 10, "monthly_tx_count": 35,
    "avg_tx_amount_7d": 180.0, "avg_tx_amount_30d": 190.0,
    "velocity_1hr": 1, "time_since_last_tx": 7200.0,
    "hour_of_day": 10, "day_of_week": 2, "is_night_tx": 0,
    "amount_deviation_ratio": 1.05, "heuristic_risk_score": 0.0
}

print("=" * 60)
print("  FRAUDSHIELD AI -- LIVE API TEST CLIENT")
print("=" * 60)

# Test 1: Normal legit transaction
t1 = BASE.copy()
post_predict(t1, "SCENARIO 1: Normal Legitimate Transaction")

# Test 2: New device + night + failed logins
t2 = {**BASE, "is_new_device": 1, "hour_of_day": 2, "is_night_tx": 1,
      "failed_login_attempts": 5, "heuristic_risk_score": 7.5,
      "amount": 8000.0, "amount_deviation_ratio": 42.0}
post_predict(t2, "SCENARIO 2: Account Takeover (SIM Swap)")

# Test 3: Velocity burst — many transactions quickly
t3 = {**BASE, "velocity_1hr": 15, "daily_tx_count": 45,
      "time_since_last_tx": 30.0, "weekly_tx_count": 80,
      "heuristic_risk_score": 3.0}
post_predict(t3, "SCENARIO 3: Velocity Burst Fraud")

# Test 4: New account + huge payroll amount
t4 = {**BASE, "account_age_days": 2, "amount": 45000.0,
      "merchant_category": 4, "amount_deviation_ratio": 237.0,
      "heuristic_risk_score": 4.0, "previous_fraud_count": 1}
post_predict(t4, "SCENARIO 4: New Account Large Amount (Payroll Fraud)")

# Test 5: Foreign IP + new device + night
t5 = {**BASE, "country": 3, "city": 99, "latitude": -1.29, "longitude": 36.82,
      "is_new_device": 1, "is_night_tx": 1, "hour_of_day": 3,
      "amount": 3500.0, "amount_deviation_ratio": 18.4, "heuristic_risk_score": 5.5}
post_predict(t5, "SCENARIO 5: Foreign Location Fraud")

print("\n" + "=" * 60)
print("  Swagger UI available at: http://localhost:8000/docs")
print("=" * 60)
