# FraudShield AI

> **Production-grade AI fraud detection engine for banking and mobile money transactions.**
> Built for Ethiopian Telebirr / CBE Birr and international payment systems.

---

## Architecture

```
Incoming Transaction
        |
Feature Extractor
        |
  +-----+-----+-----+
  |           |     |
XGBoost  LightGBM  Isolation Forest
  |           |     |
  +-----+-----+-----+
        |
  Ensemble Score
        |
 Risk Level + SHAP Explanation
        |
     Output JSON
```

## Models

| Model | Type | Use Case |
|---|---|---|
| XGBoost | Supervised | Known fraud patterns |
| LightGBM | Supervised | Large-scale, fast inference |
| Isolation Forest | Unsupervised | Unknown/novel fraud |
| Hybrid Ensemble | Combined | Best of all three |

## Fraud Types Detected

- Account Takeover (SIM swap, new device)
- Velocity Burst (rapid transaction flooding)
- Large Amount Spike (payroll / loan fraud)
- Midnight Fraud (off-hours unusual activity)
- New Account Fraud (fresh accounts, big transfers)
- Foreign Location Anomaly

## Project Structure

```
fraud/
├── src/
│   ├── config.py              # Global paths & settings
│   ├── data_simulator.py      # Ethiopian Telebirr realistic data generator
│   ├── preprocessing.py       # Cleaning, encoding, scaling
│   ├── feature_engineering.py # Velocity, deviation, heuristic risk score
│   ├── train_xgboost.py       # XGBoost + SMOTE training
│   ├── train_lightgbm.py      # LightGBM training
│   ├── train_isolation_forest.py # Unsupervised anomaly detection
│   ├── evaluate.py            # Precision/Recall/ROC-AUC evaluation
│   ├── threshold_optimizer.py # Business-cost threshold optimization
│   ├── model_comparison.py    # Model comparison + SHAP visualization
│   ├── drift_monitor.py       # Weekly drift detection & alerts
│   ├── auto_retrain.py        # Auto-retrain on drift detection
│   ├── batch_scorer.py        # Daily batch CSV fraud scanner
│   ├── predict.py             # Single transaction prediction
│   └── api.py                 # FastAPI REST endpoint
├── models/
│   ├── xgboost_model.pkl
│   ├── lightgbm_model.pkl
│   ├── isolation_model.pkl
│   └── thresholds.json
├── data/
│   ├── raw/                   # Raw transactions.csv
│   ├── processed/             # Cleaned & feature-engineered data
│   └── synthetic/
├── logs/
│   ├── drift_log.json
│   ├── retrain_log.json
│   ├── batch_report_*.csv
│   ├── model_comparison.csv
│   ├── shap_summary_xgboost.png
│   └── model_comparison.png
├── run_pipeline.py            # Full pipeline (one command)
├── test_api.py                # Live API test client
└── requirements.txt
```

## Quick Start

### 1. Install dependencies
```powershell
py -m pip install -r requirements.txt
```

### 2. Run the full pipeline
```powershell
py run_pipeline.py
```

### 3. Start the REST API
```powershell
py src/api.py
```

### 4. Open the Web Dashboard
Open your browser and navigate to the beautiful real-time dashboard:
👉 **http://localhost:8000/ui**

### 5. API Documentation (Swagger UI)
Interactive API testing in browser:
👉 **http://localhost:8000/docs**

## API Usage

**POST** `http://localhost:8000/predict`

```json
{
  "amount": 4500.0,
  "currency": 0,
  "payment_method": 0,
  "merchant_category": 2,
  "country": 0,
  "city": 0,
  "latitude": 9.03,
  "longitude": 38.74,
  "account_age_days": 2,
  "is_new_device": 1,
  "failed_login_attempts": 5,
  "previous_fraud_count": 0,
  "daily_tx_count": 3,
  "weekly_tx_count": 10,
  "monthly_tx_count": 30,
  "avg_tx_amount_7d": 200.0,
  "avg_tx_amount_30d": 180.0,
  "velocity_1hr": 2,
  "time_since_last_tx": 7200.0,
  "hour_of_day": 3,
  "day_of_week": 6,
  "is_night_tx": 1,
  "amount_deviation_ratio": 25.0,
  "heuristic_risk_score": 6.5
}
```

**Response:**
```json
{
  "transaction_id": "uuid",
  "fraud_probability": 0.996,
  "is_fraud": true,
  "risk_level": "Critical",
  "confidence": "Very High",
  "reason": ["New device", "Unusual time", "Large amount"],
  "shap_top_features": [...]
}
```

## Production Deployment (Docker)

To deploy FraudShield AI in a production environment, use the provided Docker configuration. This encapsulates the FastAPI server and ML pipeline in an isolated environment.

### 1. Build and Run via Docker Compose
```powershell
docker-compose up -d --build
```

### 2. Monitor Logs
```powershell
docker-compose logs -f fraud-api
```

### 3. Stop the Service
```powershell
docker-compose down
```

The Web Dashboard will be available at `http://localhost:8000/ui` as usual, but running isolated inside the Docker container.

| Model | ROC-AUC | F1 | Recall |
|---|---|---|---|
| XGBoost + SMOTE | 0.9998 | 0.97 | 0.96 |
| LightGBM + SMOTE | ~0.999 | ~0.97 | ~0.96 |
| Isolation Forest | 0.59 | 0.31 | 0.18 |
| **Hybrid Ensemble** | **0.9999** | **0.96** | **0.92** |

> Note: On real-world data expect 85-95% ROC-AUC.

## Threshold Modes

| Mode | Threshold | Best For |
|---|---|---|
| F1 (balanced) | 0.302 | General use |
| Recall (banking) | 0.006 | Catch all fraud |
| Precision (payroll) | 0.990 | Avoid false blocks |
| Min-Cost | 0.105 | Minimize ETB loss |

## Retraining Schedule

| Trigger | Action |
|---|---|
| AUC drops > 5% | Auto-retrain |
| Recall drops > 10% | Auto-retrain |
| Weekly | Minor retrain |
| Monthly | Full retrain on new data |

## Tech Stack

- **Python 3.14**
- **XGBoost** — Primary fraud classifier
- **LightGBM** — Fast ensemble member
- **Scikit-Learn** — Isolation Forest, preprocessing
- **Imbalanced-Learn** — SMOTE oversampling
- **SHAP** — Model explainability
- **MLflow** — Experiment tracking
- **FastAPI** — REST prediction API
- **Uvicorn** — ASGI server

## License
MIT
