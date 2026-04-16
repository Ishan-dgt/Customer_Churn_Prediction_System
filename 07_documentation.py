"""
╔══════════════════════════════════════════════════════════════════════╗
║    CUSTOMER CHURN PREDICTION SYSTEM — COMPLETE DOCUMENTATION         ║
║    ML Engineer + Business Analyst Deliverable                        ║
╚══════════════════════════════════════════════════════════════════════╝

Stack:  Python • SQLite/PostgreSQL • FastAPI • XGBoost • SHAP • Excel • Power BI
Status: Production-ready | Modular | Scalable | Industry-grade

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
QUICK START (4 commands)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  pip install -r requirements.txt
  python ml/01_data_generation.py      # Build dataset + populate SQL
  python ml/02_feature_engineering.py  # Engineer 35 ML features
  python ml/03_model_training.py       # Train LR + RF + XGBoost + SHAP
  python excel/06_excel_tool.py        # Build Excel decision tool
  uvicorn api.churn_api:app --port 8000  # Start REST API
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ARCHITECTURE OVERVIEW
═══════════════════════════════════════════════════════════════════════

  ┌─────────────────────────────────────────────────────────────────┐
  │                    DATA LAYER (SQL)                              │
  │  customers │ transactions │ engagement │ churn_predictions        │
  │  model_registry                                                  │
  └──────────────────────────┬──────────────────────────────────────┘
                              │ SQLAlchemy / SQLite / PostgreSQL
                              ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │                 ML PIPELINE (Python)                             │
  │  01 Data Gen → 02 Features (35) → 03 Training → 04 SHAP         │
  │                                                                  │
  │  Logistic Regression │ Random Forest │ XGBoost (Champion)        │
  │  SMOTE balancing │ Cross-validation │ Drift detection             │
  └──────────────────────────┬──────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
  ┌───────────────┐  ┌──────────────┐  ┌────────────────────────┐
  │  FastAPI REST  │  │  Excel Tool  │  │  Power BI Dashboard    │
  │  /predict      │  │  5 sheets    │  │  KPIs + Risk + SHAP    │
  │  /batch        │  │  Input form  │  │  Alerts + Funnel       │
  │  /high-risk    │  │  Scorecard   │  │  Real-time filter      │
  └───────────────┘  └──────────────┘  └────────────────────────┘
         │
         ▼
  ┌───────────────────────────────┐
  │  ALERTS ENGINE                │
  │  Email │ Telegram │ Slack     │
  │  Automated + DB-logged        │
  └───────────────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FILE STRUCTURE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  churn_system/
  ├── sql/
  │   └── 01_schema_and_queries.sql     ← Database schema + 7 queries
  ├── ml/
  │   ├── 01_data_generation.py         ← 10K customers + SQL population
  │   ├── 02_feature_engineering.py     ← 35 ML features (RFM + CLV + eng)
  │   ├── 03_model_training.py          ← LR + RF + XGBoost + SHAP
  │   └── 05_retrain_pipeline.py        ← Drift detection + retraining
  ├── api/
  │   ├── churn_api.py                  ← FastAPI REST endpoints
  │   └── 04_alerts.py                  ← Email + Telegram + Slack
  ├── excel/
  │   └── 06_excel_tool.py              ← Excel decision-support builder
  ├── dashboard/
  │   └── powerbi_dashboard.html        ← Interactive BI dashboard
  ├── data/
  │   ├── churn_system.db               ← SQLite database
  │   ├── customers.csv                 ← 10,000 customers
  │   ├── transactions.csv              ← 545,000+ transactions
  │   ├── engagement.csv                ← 187,000+ records
  │   ├── features_engineered.csv       ← 35-feature ML dataset
  │   ├── predictions_full.csv          ← All customer predictions
  │   ├── model_metrics.csv             ← Model comparison
  │   ├── shap_importance.csv           ← SHAP feature ranking
  │   └── ChurnPredictionTool.xlsx      ← Excel tool
  ├── models/
  │   ├── logistic_regression.pkl
  │   ├── random_forest.pkl
  │   └── xgboost.pkl                   ← Champion model
  └── requirements.txt

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MODEL RESULTS (ACTUAL FROM THIS RUN)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ┌────────────────────┬──────────┬──────────┬──────────┬──────────┬──────────┐
  │ Model              │ Accuracy │ Precision│  Recall  │ F1-Score │  AUC-ROC │
  ├────────────────────┼──────────┼──────────┼──────────┼──────────┼──────────┤
  │ Logistic Regress.  │  97.70%  │  92.75%  │  96.00%  │  94.35%  │  99.49%  │
  │ Random Forest      │  97.25%  │  93.23%  │  93.00%  │  93.12%  │  99.58%  │
  │ XGBoost ⭐ Champion│  98.50%  │  96.72%  │  95.75%  │  96.23%  │  99.67%  │
  └────────────────────┴──────────┴──────────┴──────────┴──────────┴──────────┘

  Confusion Matrix (XGBoost, n=2,000 test set):
    True Negatives  : 1,587  (correctly predicted no-churn)
    False Positives :    13  (falsely flagged as churn)
    False Negatives :    17  (missed churners)
    True Positives  :   383  (correctly caught churners)

  Top SHAP Features (churn drivers):
    1. recency_days          (2.646) — Most important driver
    2. recency_band          (1.744) — Inactivity pattern
    3. payment_failure_rate  (1.265) — Billing friction
    4. avg_app_sessions      (1.125) — Low engagement
    5. avg_feature_usage     (0.719) — Feature adoption gap

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FEATURE ENGINEERING — 35 FEATURES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  DEMOGRAPHICS (5):
    age, gender_enc, location_enc, num_dependents, has_partner

  ACCOUNT (7):
    plan_type_enc, contract_type_enc, payment_method_enc,
    monthly_charge, tenure_months, annual_value, charge_vs_plan_avg

  SATISFACTION (3):
    satisfaction_score, support_tickets, support_intensity (per month)

  RFM — Recency/Frequency/Monetary (9):
    recency_days, recency_band, purchase_frequency,
    total_spend, avg_order_value, monthly_freq,
    payment_failure_rate, avg_discount_rate,
    product_diversity, channel_diversity

  CLV (2):
    clv (Customer Lifetime Value), revenue_pm (per month)

  ENGAGEMENT (8):
    avg_logins_pm, avg_feature_usage, avg_app_sessions,
    avg_session_duration, avg_nps, email_ctr,
    engagement_score (composite), login_trend (decay signal)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
API ENDPOINTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  POST /predict           → Single customer churn score + SHAP explanation
  POST /predict/batch     → Bulk predictions (list of customers)
  GET  /customers/high-risk → Top N high-risk customers with ARR
  GET  /analytics/summary → Risk distribution + churn by plan
  GET  /model/info        → Active model metadata from registry
  GET  /health            → System health check
  Docs: http://localhost:8000/docs (Swagger auto-generated)

  Example curl:
  ┌─────────────────────────────────────────────────────────────────┐
  │  curl -X POST http://localhost:8000/predict                     │
  │    -H "Content-Type: application/json"                          │
  │    -d '{"age":35,"gender":"Female","plan_type":"Standard",      │
  │          "contract_type":"Monthly","monthly_charge":65,         │
  │          "tenure_months":8.5,"satisfaction_score":5.2,          │
  │          "support_tickets":4,"recency_days":45,                 │
  │          "payment_failure_rate":0.10,                           │
  │          "avg_logins_pm":3.5,"avg_feature_usage":42}'           │
  └─────────────────────────────────────────────────────────────────┘
  Response includes: churn_probability, risk_segment, top_risk_factors,
                     recommended_actions (contextual, SHAP-driven)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
POWER BI SETUP GUIDE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  1. Open Power BI Desktop
  2. Get Data → Text/CSV
     Import: predictions_full.csv, features_engineered.csv,
             model_metrics.csv, shap_importance.csv
  3. Build relationships:
     predictions_full[customer_id] → features_engineered[customer_id]
  4. Create DAX Measures:
     ┌────────────────────────────────────────────────────────────┐
     │ High Risk Count = COUNTROWS(FILTER(predictions,            │
     │   [risk_segment]="High"))                                   │
     │                                                             │
     │ ARR at Risk = SUMX(FILTER(features,                        │
     │   RELATED(predictions[risk_segment])="High"),              │
     │   features[annual_value])                                   │
     │                                                             │
     │ Churn Rate % = DIVIDE(                                     │
     │   COUNTROWS(FILTER(predictions,[churn_predicted]=1)),      │
     │   COUNTROWS(predictions)) * 100                            │
     │                                                             │
     │ Avg Churn Probability = AVERAGE(predictions[churn_prob])   │
     └────────────────────────────────────────────────────────────┘
  5. Dashboard pages:
     Page 1: Executive Summary (KPI cards + risk donut)
     Page 2: Customer Risk Map (scatter: prob vs ARR)
     Page 3: Feature Analysis (SHAP bar chart + plan breakdown)
     Page 4: Alert Management (high-risk table + drillthrough)
     Page 5: Model Performance (accuracy trend + confusion matrix)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RETRAINING SCHEDULE (CRON)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  # Run drift check daily at 2 AM; retrain weekly on Sundays
  0 2 * * *   /usr/bin/python /path/to/ml/05_retrain_pipeline.py
  0 3 * * 0   /usr/bin/python /path/to/ml/05_retrain_pipeline.py --force

  # Send alerts every weekday at 9 AM
  0 9 * * 1-5 /usr/bin/python /path/to/api/04_alerts.py --mode all

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PRODUCTION DEPLOYMENT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  DOCKER:
    docker build -t churn-system .
    docker run -p 8000:8000 churn-system

  KUBERNETES:
    kubectl apply -f k8s/deployment.yaml
    kubectl apply -f k8s/service.yaml

  POSTGRES (production DB):
    Replace SQLite connection string in all scripts:
    engine = create_engine('postgresql://user:pass@host:5432/churndb')

  ENV VARIABLES:
    SMTP_HOST, SMTP_PORT, ALERT_EMAIL, EMAIL_PASS, ALERT_TO
    TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, SLACK_WEBHOOK
    DATABASE_URL (PostgreSQL connection string)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
print(__doc__)
