"""
Realistic Ethiopian Mobile Money Fraud Data Generator
Simulates Telebirr/CBE Birr-style transaction patterns with real fraud scenarios.
"""

import pandas as pd
import numpy as np
import os
import random
from datetime import datetime, timedelta
import sys
sys.path.insert(0, os.path.dirname(__file__))
from config import RAW_DATA_PATH

# --- Encoding Maps (for reference) ---
CURRENCIES  = {'ETB': 0, 'USD': 1, 'EUR': 2}
METHODS     = {'telebirr': 0, 'cbe_birr': 1, 'awash_bank': 2, 'dashen_bank': 3, 'cash_agent': 4}
CATEGORIES  = {'airtime': 0, 'utility': 1, 'merchant': 2, 'p2p': 3, 'payroll': 4, 'loan_repay': 5}
COUNTRIES   = {'ET': 0, 'US': 1, 'CN': 2, 'NG': 3, 'KE': 4}
CITIES      = {'Addis Ababa': 0, 'Dire Dawa': 1, 'Mekelle': 2, 'Bahir Dar': 3, 'Hawassa': 4, 'Adama': 5}

# Ethiopian city coordinates
CITY_COORDS = {
    0: (9.03, 38.74),   # Addis Ababa
    1: (9.59, 41.87),   # Dire Dawa
    2: (13.49, 39.47),  # Mekelle
    3: (11.59, 37.39),  # Bahir Dar
    4: (7.06, 38.48),   # Hawassa
    5: (8.54, 39.27),   # Adama
}

def make_legit_tx(user_profile, ts):
    """Create a realistic legitimate transaction."""
    city = random.choice(list(CITIES.values()))
    lat, lon = CITY_COORDS[city]
    # Add small GPS noise
    lat += np.random.uniform(-0.05, 0.05)
    lon += np.random.uniform(-0.05, 0.05)

    amount = max(1, np.random.lognormal(mean=user_profile['mean_log_amount'], sigma=0.5))
    avg7  = user_profile['avg_amount'] * np.random.uniform(0.8, 1.2)
    avg30 = user_profile['avg_amount'] * np.random.uniform(0.9, 1.1)

    return {
        'amount': round(amount, 2),
        'currency': 0,  # ETB
        'payment_method': random.choice([0, 1, 2, 3]),
        'merchant_category': random.choices(list(CATEGORIES.values()), weights=[0.3, 0.2, 0.2, 0.2, 0.05, 0.05])[0],
        'country': 0,  # ET
        'city': city,
        'latitude': round(lat, 5),
        'longitude': round(lon, 5),
        'account_age_days': user_profile['account_age_days'],
        'is_new_device': 0,
        'failed_login_attempts': random.choices([0, 1, 2], weights=[0.90, 0.08, 0.02])[0],
        'previous_fraud_count': user_profile['prev_fraud'],
        'daily_tx_count': random.randint(1, 5),
        'weekly_tx_count': random.randint(3, 20),
        'monthly_tx_count': random.randint(10, 60),
        'avg_tx_amount_7d': round(avg7, 2),
        'avg_tx_amount_30d': round(avg30, 2),
        'last_transaction_time': (ts - timedelta(hours=random.randint(1, 48))).isoformat(),
        'timestamp': ts.isoformat(),
        'label': 0
    }


def make_fraud_tx(user_profile, ts, fraud_type):
    """Create a transaction with realistic fraud patterns."""
    base = make_legit_tx(user_profile, ts)

    if fraud_type == 'account_takeover':
        # SIM swap / new device, failed logins, unusual location
        base['is_new_device'] = 1
        base['failed_login_attempts'] = random.randint(3, 7)
        base['country'] = random.choice([1, 2, 3])  # Foreign country
        base['city'] = 99
        base['latitude'] = round(np.random.uniform(-90, 90), 5)
        base['longitude'] = round(np.random.uniform(-180, 180), 5)
        base['amount'] = round(user_profile['avg_amount'] * random.uniform(8, 20), 2)

    elif fraud_type == 'velocity_burst':
        # Many transactions very quickly
        base['daily_tx_count'] = random.randint(20, 50)
        base['weekly_tx_count'] = random.randint(60, 120)
        base['velocity_1hr'] = random.randint(8, 20)
        base['time_since_last_tx'] = random.randint(5, 60)  # seconds
        base['amount'] = round(user_profile['avg_amount'] * random.uniform(1, 3), 2)

    elif fraud_type == 'large_amount':
        # Unusual spike in amount
        base['amount'] = round(user_profile['avg_amount'] * random.uniform(10, 30), 2)
        base['amount_deviation_ratio'] = round(base['amount'] / max(user_profile['avg_amount'], 1), 2)

    elif fraud_type == 'midnight_fraud':
        # Midnight transactions with suspicious characteristics
        base['hour_of_day'] = random.randint(0, 4)
        base['is_night_tx'] = 1
        base['is_new_device'] = random.choice([0, 1])
        base['amount'] = round(user_profile['avg_amount'] * random.uniform(3, 10), 2)

    elif fraud_type == 'new_account':
        # New account with high amounts - loan/payroll fraud
        base['account_age_days'] = random.randint(1, 7)
        base['amount'] = round(random.uniform(5000, 50000), 2)
        base['merchant_category'] = 4  # payroll
        base['previous_fraud_count'] = random.choice([0, 1])

    # Compute derived features after all base fields are set
    ts = pd.Timestamp(base.get('timestamp', datetime.now().isoformat()))
    base.setdefault('hour_of_day', ts.hour)
    base.setdefault('day_of_week', ts.dayofweek)
    base.setdefault('is_night_tx', 1 if ts.hour in range(0, 5) else 0)
    base.setdefault('velocity_1hr', random.randint(0, 3))
    base.setdefault('time_since_last_tx', random.randint(60, 86400))
    base['amount_deviation_ratio'] = round(base['amount'] / max(base['avg_tx_amount_30d'], 1), 2)
    base['heuristic_risk_score'] = (
        base['is_new_device'] * 2
        + (base['failed_login_attempts'] > 3) * 3
        + base['is_night_tx'] * 1.5
        + (base['amount_deviation_ratio'] > 5) * 2
    )
    base['label'] = 1
    return base


def generate_realistic_data(num_users=200, tx_per_user=25, fraud_rate=0.04):
    """Generate realistic Ethiopian mobile money transaction dataset."""
    os.makedirs(os.path.dirname(RAW_DATA_PATH), exist_ok=True)

    records = []
    fraud_types = ['account_takeover', 'velocity_burst', 'large_amount', 'midnight_fraud', 'new_account']
    start_time = datetime.now() - timedelta(days=90)

    print(f"Generating {num_users * tx_per_user:,} transactions from {num_users} users...")

    for u in range(num_users):
        avg_amount = np.random.lognormal(mean=5.5, sigma=1.2)  # ~ETB 245 avg
        profile = {
            'user_id': f'USR{u:04d}',
            'avg_amount': avg_amount,
            'mean_log_amount': np.log(max(avg_amount, 1)),
            'account_age_days': random.randint(1, 2000),
            'prev_fraud': random.choices([0, 1, 2], weights=[0.96, 0.03, 0.01])[0],
        }

        user_txs = []
        current_time = start_time + timedelta(minutes=random.randint(0, 43200))

        for t in range(tx_per_user):
            current_time += timedelta(minutes=random.randint(30, 1440))

            if random.random() < fraud_rate:
                fraud_type = random.choice(fraud_types)
                tx = make_fraud_tx(profile, current_time, fraud_type)
            else:
                tx = make_legit_tx(profile, current_time)

            tx['transaction_id'] = f'TXN{u:04d}{t:04d}'
            tx['user_id']        = profile['user_id']
            tx['receiver_id']    = f'REC{random.randint(0, 500):04d}'
            tx['device_id']      = f'DEV{random.randint(0, 300):04d}'
            tx['ip_address']     = f'196.188.{random.randint(0,255)}.{random.randint(1,254)}'

            # Compute missing derived features if not set
            if 'velocity_1hr' not in tx:
                tx['velocity_1hr'] = random.randint(0, 3)
            if 'time_since_last_tx' not in tx:
                tx['time_since_last_tx'] = random.randint(300, 86400)
            if 'hour_of_day' not in tx:
                tx['hour_of_day'] = current_time.hour
            if 'day_of_week' not in tx:
                tx['day_of_week'] = current_time.weekday()
            if 'is_night_tx' not in tx:
                tx['is_night_tx'] = 1 if current_time.hour in range(0, 5) else 0
            if 'amount_deviation_ratio' not in tx:
                tx['amount_deviation_ratio'] = round(tx['amount'] / max(tx['avg_tx_amount_30d'], 1), 2)
            if 'heuristic_risk_score' not in tx:
                tx['heuristic_risk_score'] = (
                    tx['is_new_device'] * 2
                    + (tx['failed_login_attempts'] > 3) * 3
                    + tx['is_night_tx'] * 1.5
                )

            user_txs.append(tx)
        records.extend(user_txs)

    df = pd.DataFrame(records)
    df = df.sort_values('timestamp').reset_index(drop=True)

    total   = len(df)
    fraud_n = df['label'].sum()
    print(f"Total transactions : {total:,}")
    print(f"Fraudulent         : {fraud_n:,} ({100*fraud_n/total:.2f}%)")
    print(f"Legitimate         : {total - fraud_n:,}")
    print(f"\nFraud type breakdown:")
    print("  - Account Takeover (SIM swap / new device)")
    print("  - Velocity Burst (rapid small transactions)")
    print("  - Large Amount Spike")
    print("  - Midnight Fraud")
    print("  - New Account Fraud")

    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"\nDataset saved to: {RAW_DATA_PATH}")
    return df


if __name__ == "__main__":
    df = generate_realistic_data(num_users=300, tx_per_user=30, fraud_rate=0.05)
    print(df.head())
