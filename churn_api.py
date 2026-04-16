"""
============================================================
CUSTOMER CHURN PREDICTION SYSTEM
Step 4: Real-Time Prediction API (FastAPI)
============================================================
Endpoints:
  POST /predict          → Single customer churn prediction
  POST /predict/batch    → Batch predictions
  GET  /health           → System health check
  GET  /model/info       → Active model metadata
  GET  /customers/high-risk → Top N high-risk customers
  POST /retrain          → Trigger model retraining

Run:
  uvicorn api.churn_api:app --reload --port 8000

Docs:
  http://localhost:8000/docs  (Swagger UI)
============================================================
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
import pickle
import json
import sqlite3
import pandas as pd
import numpy as np
import shap
from datetime import datetime
from pathlib import Path
import uvicorn

# ── App Setup ───────────────────────────────────────────────
app = FastAPI(
    title="Customer Churn Prediction API",
    description="AI-powered churn prediction with SHAP explanations",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR  = BASE_DIR / "data"
DB_PATH   = DATA_DIR / "churn_system.db"

# ── Load Model at Startup ────────────────────────────────────
model      = None
explainer  = None
feat_names = None

@app.on_event("startup")
def load_model():
    global model, explainer, feat_names
    model_path = MODEL_DIR / "xgboost.pkl"
    if model_path.exists():
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        explainer  = shap.TreeExplainer(model)
        feat_names = pd.read_csv(DATA_DIR / "feature_names.csv")["0"].tolist()
        print(f"✅  Model loaded: {model_path}")
    else:
        print("⚠️  Model not found. Run 03_model_training.py first.")


# ════════════════════════════════════════════════════════════
# PYDANTIC SCHEMAS
# ════════════════════════════════════════════════════════════

class CustomerInput(BaseModel):
    customer_id:        Optional[str] = "TEMP-000001"
    age:                int           = Field(..., ge=18, le=100)
    gender:             str           = Field(..., pattern="^(Male|Female|Other)$")
    location:           str
    plan_type:          str           = Field(..., pattern="^(Basic|Standard|Premium|Enterprise)$")
    contract_type:      str           = Field(..., pattern="^(Monthly|Quarterly|Annual)$")
    payment_method:     str
    monthly_charge:     float         = Field(..., ge=0)
    tenure_months:      float         = Field(..., ge=0)
    num_dependents:     int           = Field(0, ge=0, le=10)
    has_partner:        int           = Field(0, ge=0, le=1)
    satisfaction_score: float         = Field(..., ge=1, le=10)
    support_tickets:    int           = Field(0, ge=0)
    # RFM
    recency_days:       float         = Field(30, ge=0)
    purchase_frequency: int           = Field(1, ge=0)
    total_spend:        float         = Field(0, ge=0)
    avg_order_value:    float         = Field(0, ge=0)
    payment_failure_rate: float       = Field(0, ge=0, le=1)
    # Engagement
    avg_logins_pm:      float         = Field(5, ge=0)
    avg_feature_usage:  float         = Field(50, ge=0, le=100)
    avg_app_sessions:   float         = Field(8, ge=0)
    avg_nps:            float         = Field(0, ge=-100, le=100)
    email_ctr:          float         = Field(0.15, ge=0, le=1)

    class Config:
        json_schema_extra = {
            "example": {
                "customer_id":       "CUST-001234",
                "age":               35,
                "gender":            "Female",
                "location":          "New York",
                "plan_type":         "Standard",
                "contract_type":     "Monthly",
                "payment_method":    "Credit Card",
                "monthly_charge":    65.0,
                "tenure_months":     8.5,
                "num_dependents":    1,
                "has_partner":       1,
                "satisfaction_score":5.2,
                "support_tickets":   4,
                "recency_days":      45,
                "purchase_frequency":3,
                "total_spend":       520.0,
                "avg_order_value":   87.5,
                "payment_failure_rate": 0.10,
                "avg_logins_pm":     3.5,
                "avg_feature_usage": 42.0,
                "avg_app_sessions":  4.0,
                "avg_nps":           -15,
                "email_ctr":         0.08,
            }
        }


class PredictionResponse(BaseModel):
    customer_id:        str
    churn_probability:  float
    churn_predicted:    bool
    risk_segment:       str
    confidence:         float
    top_risk_factors:   List[Dict[str, Any]]
    recommended_actions: List[str]
    prediction_time:    str


class BatchRequest(BaseModel):
    customers: List[CustomerInput]


# ════════════════════════════════════════════════════════════
# FEATURE ENGINEERING (for API inputs)
# ════════════════════════════════════════════════════════════

GENDER_MAP   = {"Male":1,"Female":0,"Other":2}
PLAN_MAP     = {"Basic":0,"Standard":3,"Premium":2,"Enterprise":1}
CONTRACT_MAP = {"Monthly":1,"Quarterly":2,"Annual":0}
PAYMENT_MAP  = {"Credit Card":0,"Debit Card":1,"Bank Transfer":2,"PayPal":3,"Auto-Pay":4}
LOCATION_MAP = {l:i for i,l in enumerate([
    "Chicago","Dallas","Houston","Los Angeles","New York",
    "Philadelphia","Phoenix","San Antonio","San Diego","Seattle"
])}

MARGIN_MAP   = {"Basic":0.55,"Standard":0.60,"Premium":0.65,"Enterprise":0.70}
LIFESPAN_MAP = {"Monthly":12,"Quarterly":18,"Annual":36}

def engineer_features(c: CustomerInput) -> pd.DataFrame:
    """Convert CustomerInput → ML feature vector."""
    annual_value        = c.monthly_charge * 12
    charge_vs_plan_avg  = c.monthly_charge - {"Basic":29,"Standard":62,"Premium":119,"Enterprise":350}[c.plan_type]
    support_intensity   = c.support_tickets / max(c.tenure_months, 1)
    monthly_freq        = c.purchase_frequency / max(c.tenure_months, 1)
    clv                 = (c.avg_order_value * monthly_freq
                           * MARGIN_MAP[c.plan_type]
                           * LIFESPAN_MAP[c.contract_type])
    revenue_pm          = c.total_spend / max(c.tenure_months, 1)
    recency_band        = (1 if c.recency_days<=30 else 2 if c.recency_days<=60
                          else 3 if c.recency_days<=120 else 4 if c.recency_days<=365 else 5)
    engagement_score    = (
        c.avg_logins_pm * 0.25
        + c.avg_feature_usage * 0.30
        + c.avg_app_sessions * 0.20
        + c.email_ctr * 100 * 0.10
        + max(0, c.avg_nps) / 10 * 0.10
    )
    row = {
        "age":                  c.age,
        "gender_enc":           GENDER_MAP.get(c.gender, 0),
        "location_enc":         LOCATION_MAP.get(c.location, 0),
        "num_dependents":       c.num_dependents,
        "has_partner":          c.has_partner,
        "plan_type_enc":        PLAN_MAP[c.plan_type],
        "contract_type_enc":    CONTRACT_MAP[c.contract_type],
        "payment_method_enc":   PAYMENT_MAP.get(c.payment_method, 0),
        "monthly_charge":       c.monthly_charge,
        "tenure_months":        c.tenure_months,
        "annual_value":         annual_value,
        "charge_vs_plan_avg":   charge_vs_plan_avg,
        "satisfaction_score":   c.satisfaction_score,
        "support_tickets":      c.support_tickets,
        "support_intensity":    support_intensity,
        "recency_days":         c.recency_days,
        "recency_band":         float(recency_band),
        "purchase_frequency":   c.purchase_frequency,
        "total_spend":          c.total_spend,
        "avg_order_value":      c.avg_order_value,
        "monthly_freq":         monthly_freq,
        "payment_failure_rate": c.payment_failure_rate,
        "avg_discount_rate":    0.0,
        "product_diversity":    2.0,
        "channel_diversity":    2.0,
        "clv":                  clv,
        "revenue_pm":           revenue_pm,
        "avg_logins_pm":        c.avg_logins_pm,
        "avg_feature_usage":    c.avg_feature_usage,
        "avg_app_sessions":     c.avg_app_sessions,
        "avg_session_duration": 15.0,
        "avg_nps":              c.avg_nps,
        "email_ctr":            c.email_ctr,
        "engagement_score":     engagement_score,
        "login_trend":          0.0,
    }
    return pd.DataFrame([row])


def risk_actions(prob: float, shap_top: list) -> list:
    """Generate context-aware retention recommendations."""
    actions = []
    if prob >= 0.70:
        actions.append("🚨 Trigger immediate VIP outreach call within 24 hours")
        actions.append("💳 Offer 30% loyalty discount on next billing cycle")
        actions.append("📦 Escalate to retention specialist team")
    elif prob >= 0.40:
        actions.append("📧 Send personalized re-engagement email campaign")
        actions.append("🎁 Offer complimentary product upgrade for 1 month")

    # Feature-specific actions
    feat_names_top = [f["feature"] for f in shap_top]
    if any("recency" in f for f in feat_names_top):
        actions.append("🔔 Send win-back campaign — customer has been inactive")
    if any("payment_failure" in f for f in feat_names_top):
        actions.append("💳 Proactively assist with payment method update")
    if any("satisfaction" in f for f in feat_names_top):
        actions.append("📞 Schedule satisfaction survey + problem resolution call")
    if any("engagement" in f or "logins" in f or "feature" in f for f in feat_names_top):
        actions.append("🎓 Offer personalized onboarding / feature adoption session")
    if any("support" in f for f in feat_names_top):
        actions.append("🛠️ Fast-track open support tickets; assign senior agent")
    if any("contract" in f for f in feat_names_top):
        actions.append("📋 Present annual contract with loyalty incentive pricing")

    return list(dict.fromkeys(actions))[:5]  # dedupe, max 5


# ════════════════════════════════════════════════════════════
# ENDPOINTS
# ════════════════════════════════════════════════════════════

@app.get("/health")
def health_check():
    return {
        "status":     "healthy",
        "model":      "XGBoost v1.0",
        "model_loaded": model is not None,
        "timestamp":  datetime.now().isoformat(),
    }


@app.get("/model/info")
def model_info():
    conn = sqlite3.connect(DB_PATH)
    row  = pd.read_sql("SELECT * FROM model_registry WHERE is_active=1 ORDER BY trained_at DESC LIMIT 1", conn)
    conn.close()
    if row.empty:
        raise HTTPException(404, "No active model found")
    return row.to_dict(orient="records")[0]


@app.post("/predict", response_model=PredictionResponse)
def predict_single(customer: CustomerInput):
    if model is None:
        raise HTTPException(503, "Model not loaded. Run training pipeline first.")

    X = engineer_features(customer)

    # Prediction
    prob      = float(model.predict_proba(X)[0, 1])
    predicted = prob >= 0.50
    risk_seg  = "High" if prob >= 0.70 else "Medium" if prob >= 0.40 else "Low"
    confidence= round(abs(prob - 0.5) * 2, 4)

    # SHAP explanation
    shap_row  = explainer.shap_values(X)[0]
    shap_pairs= sorted(zip(feat_names, shap_row), key=lambda x: abs(x[1]), reverse=True)[:5]
    top_feats = [
        {
            "feature":   f,
            "shap_value":round(float(v), 4),
            "direction": "↑ increases churn risk" if v > 0 else "↓ reduces churn risk",
        }
        for f, v in shap_pairs
    ]

    actions = risk_actions(prob, top_feats)

    # Log to DB
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""
            INSERT INTO churn_predictions
            (customer_id, model_name, churn_probability, churn_predicted,
             risk_segment, confidence_score, top_features, alert_sent)
            VALUES (?,?,?,?,?,?,?,?)
        """, (
            customer.customer_id, "XGBoost", round(prob,4),
            int(predicted), risk_seg, round(confidence,4),
            json.dumps({f["feature"]: f["shap_value"] for f in top_feats}), 0
        ))
        conn.commit()
        conn.close()
    except Exception:
        pass  # Non-blocking

    return PredictionResponse(
        customer_id        = customer.customer_id,
        churn_probability  = round(prob, 4),
        churn_predicted    = predicted,
        risk_segment       = risk_seg,
        confidence         = confidence,
        top_risk_factors   = top_feats,
        recommended_actions= actions,
        prediction_time    = datetime.now().isoformat(),
    )


@app.post("/predict/batch")
def predict_batch(batch: BatchRequest):
    if model is None:
        raise HTTPException(503, "Model not loaded.")
    results = [predict_single(c) for c in batch.customers]
    return {
        "count":     len(results),
        "high_risk": sum(1 for r in results if r.risk_segment == "High"),
        "results":   results,
    }


@app.get("/customers/high-risk")
def get_high_risk(limit: int = 50, min_annual_value: float = 0):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(f"""
        SELECT
            p.customer_id, c.plan_type, c.contract_type,
            ROUND(c.monthly_charge * 12, 2) AS annual_value,
            p.churn_probability, p.risk_segment,
            p.top_features, c.satisfaction_score,
            c.support_tickets
        FROM churn_predictions p
        JOIN customers c ON p.customer_id = c.customer_id
        WHERE p.risk_segment = 'High'
          AND c.monthly_charge * 12 >= {min_annual_value}
        ORDER BY p.churn_probability DESC
        LIMIT {limit}
    """, conn)
    conn.close()
    return {"count": len(df), "customers": df.to_dict(orient="records")}


@app.get("/analytics/summary")
def analytics_summary():
    conn = sqlite3.connect(DB_PATH)
    summary = {
        "risk_distribution": pd.read_sql("""
            SELECT risk_segment,
                   COUNT(*) as count,
                   ROUND(AVG(churn_probability)*100,2) as avg_prob_pct
            FROM churn_predictions GROUP BY risk_segment
        """, conn).to_dict(orient="records"),

        "churn_by_plan": pd.read_sql("""
            SELECT c.plan_type,
                   COUNT(*) as total,
                   ROUND(AVG(c.churned)*100,2) as actual_churn_pct,
                   ROUND(AVG(p.churn_probability)*100,2) as predicted_churn_pct
            FROM customers c
            LEFT JOIN churn_predictions p ON c.customer_id = p.customer_id
            GROUP BY c.plan_type
        """, conn).to_dict(orient="records"),

        "revenue_at_risk": pd.read_sql("""
            SELECT
                SUM(CASE WHEN p.risk_segment='High'
                    THEN c.monthly_charge*12 ELSE 0 END) AS high_risk_arr,
                COUNT(CASE WHEN p.risk_segment='High' THEN 1 END) AS high_risk_count
            FROM churn_predictions p
            JOIN customers c ON c.customer_id = p.customer_id
        """, conn).to_dict(orient="records")[0],
    }
    conn.close()
    return summary


# ════════════════════════════════════════════════════════════
# RUN
# ════════════════════════════════════════════════════════════
if __name__ == "__main__":
    uvicorn.run("churn_api:app", host="0.0.0.0", port=8000, reload=True)
