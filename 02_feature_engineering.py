"""
============================================================
CUSTOMER CHURN PREDICTION SYSTEM
Step 2: Feature Engineering Pipeline
============================================================
Extracts and engineers 35+ features from SQL:
  • RFM (Recency, Frequency, Monetary)
  • Customer Lifetime Value
  • Engagement decay signals
  • Behavioral ratios
  • Demographic + account features
============================================================
"""

import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

DB_PATH   = Path("data/churn_system.db")
DATA_PATH = Path("data")

print("📂  Connecting to database …")
conn = sqlite3.connect(DB_PATH)
REF_DATE = pd.Timestamp("2024-04-01")


# ════════════════════════════════════════════════════════════
# BLOCK 1: DEMOGRAPHICS + ACCOUNT FEATURES
# ════════════════════════════════════════════════════════════
print("⚙️   Extracting demographics …")

cust_df = pd.read_sql("""
    SELECT
        customer_id, age, gender, location, plan_type,
        contract_type, payment_method, monthly_charge,
        num_dependents, has_partner, satisfaction_score,
        support_tickets, signup_date, churned
    FROM customers
""", conn, parse_dates=["signup_date"])

cust_df["tenure_days"]   = (REF_DATE - cust_df["signup_date"]).dt.days
cust_df["tenure_months"] = (cust_df["tenure_days"] / 30.44).round(1)
cust_df["annual_value"]  = (cust_df["monthly_charge"] * 12).round(2)


# ════════════════════════════════════════════════════════════
# BLOCK 2: RFM FROM TRANSACTIONS
# ════════════════════════════════════════════════════════════
print("⚙️   Computing RFM metrics …")

rfm_df = pd.read_sql("""
    SELECT
        customer_id,
        CAST(JULIANDAY('2024-04-01') - JULIANDAY(MAX(transaction_date)) AS INTEGER)
            AS recency_days,
        COUNT(transaction_id)               AS purchase_frequency,
        ROUND(SUM(amount), 2)               AS total_spend,
        ROUND(AVG(amount), 2)               AS avg_order_value,
        ROUND(MAX(amount), 2)               AS max_order_value,
        ROUND(MIN(amount), 2)               AS min_order_value,
        ROUND(SUM(CASE WHEN payment_status='Failed'
                  THEN 1.0 ELSE 0 END) / COUNT(*), 4) AS payment_failure_rate,
        ROUND(SUM(discount_applied) / COUNT(*), 4)    AS avg_discount_rate,
        COUNT(DISTINCT product_category)    AS product_diversity,
        COUNT(DISTINCT channel)             AS channel_diversity,
        MIN(transaction_date)               AS first_purchase_date,
        MAX(transaction_date)               AS last_purchase_date
    FROM transactions
    WHERE payment_status != 'Refunded'
    GROUP BY customer_id
""", conn)


# ════════════════════════════════════════════════════════════
# BLOCK 3: ENGAGEMENT AGGREGATES
# ════════════════════════════════════════════════════════════
print("⚙️   Computing engagement metrics …")

eng_df = pd.read_sql("""
    SELECT
        customer_id,
        ROUND(AVG(logins_per_month), 2)          AS avg_logins_pm,
        ROUND(AVG(feature_usage_score), 2)        AS avg_feature_usage,
        ROUND(AVG(app_sessions), 2)               AS avg_app_sessions,
        ROUND(AVG(avg_session_mins), 2)           AS avg_session_duration,
        ROUND(AVG(nps_score), 1)                  AS avg_nps,
        SUM(emails_opened)                        AS total_emails_opened,
        SUM(emails_clicked)                       AS total_emails_clicked,
        ROUND(SUM(emails_clicked)*1.0
              / NULLIF(SUM(emails_opened),0), 4)  AS email_ctr,
        COUNT(*)                                  AS months_observed,
        -- Trend: last 3 months vs first 3 months (engagement decay signal)
        ROUND(AVG(CASE WHEN event_date >= date('2024-01-01')
                  THEN logins_per_month END)
            - AVG(CASE WHEN event_date <= date('2022-06-30')
                  THEN logins_per_month END), 2) AS login_trend
    FROM engagement
    GROUP BY customer_id
""", conn)

conn.close()


# ════════════════════════════════════════════════════════════
# BLOCK 4: ADVANCED FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════
print("⚙️   Engineering advanced features …")

# Merge all sources
df = cust_df.merge(rfm_df, on="customer_id", how="left")
df = df.merge(eng_df,  on="customer_id", how="left")

# ── CLV: Customer Lifetime Value ──────────────────────────
# CLV = (AOV × Purchase_Freq_monthly × Margin) × Lifespan
margin_map = {"Basic":0.55,"Standard":0.60,"Premium":0.65,"Enterprise":0.70}
df["margin"]          = df["plan_type"].map(margin_map)
df["monthly_freq"]    = (df["purchase_frequency"] / df["tenure_months"].clip(lower=1)).round(4)
lifespan_map          = {"Monthly":12,"Quarterly":18,"Annual":36}
df["expected_months"] = df["contract_type"].map(lifespan_map)
df["clv"]             = (
    df["avg_order_value"].fillna(0)
    * df["monthly_freq"]
    * df["margin"]
    * df["expected_months"]
).round(2)

# ── Revenue per month ─────────────────────────────────────
df["revenue_pm"] = (df["total_spend"] / df["tenure_months"].clip(lower=1)).round(2)

# ── Support intensity (tickets per tenure month) ──────────
df["support_intensity"] = (df["support_tickets"] / df["tenure_months"].clip(lower=1)).round(4)

# ── Engagement score (composite) ─────────────────────────
df["engagement_score"] = (
    df["avg_logins_pm"].fillna(0) * 0.25
    + df["avg_feature_usage"].fillna(0) * 0.30
    + df["avg_app_sessions"].fillna(0) * 0.20
    + df["avg_session_duration"].fillna(0) * 0.05
    + df["email_ctr"].fillna(0) * 100 * 0.10
    + df["avg_nps"].fillna(0).clip(lower=0) / 10 * 0.10
).round(2)

# ── Recency bins ──────────────────────────────────────────
df["recency_days"] = df["recency_days"].fillna(df["tenure_days"])
df["recency_band"] = pd.cut(
    df["recency_days"],
    bins=[0, 30, 60, 120, 365, 9999],
    labels=[1, 2, 3, 4, 5]  # 1=recent, 5=dormant
).astype(float)

# ── Age group ─────────────────────────────────────────────
df["age_group"] = pd.cut(
    df["age"], bins=[0,25,35,45,55,65,100],
    labels=["18-25","26-35","36-45","46-55","56-65","65+"]
)

# ── Monthly charge vs plan average ───────────────────────
plan_avg = df.groupby("plan_type")["monthly_charge"].mean()
df["charge_vs_plan_avg"] = (
    df["monthly_charge"] - df["plan_type"].map(plan_avg)
).round(2)

# ── Handle missing values ────────────────────────────────
fill_zero = [
    "total_spend","avg_order_value","max_order_value","min_order_value",
    "payment_failure_rate","avg_discount_rate","product_diversity",
    "channel_diversity","avg_logins_pm","avg_feature_usage","avg_app_sessions",
    "avg_session_duration","avg_nps","email_ctr","login_trend",
    "monthly_freq","clv","revenue_pm","engagement_score",
]
for col in fill_zero:
    if col in df.columns:
        df[col] = df[col].fillna(0)

df["purchase_frequency"] = df["purchase_frequency"].fillna(0)
df["recency_band"]       = df["recency_band"].fillna(5)

# ── Encode categoricals ───────────────────────────────────
print("⚙️   Encoding categorical features …")

cat_cols = ["gender","location","plan_type","contract_type","payment_method"]
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[f"{col}_enc"] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# ════════════════════════════════════════════════════════════
# FINAL FEATURE SET
# ════════════════════════════════════════════════════════════
FEATURE_COLS = [
    # Demographics
    "age","gender_enc","location_enc","num_dependents","has_partner",
    # Account
    "plan_type_enc","contract_type_enc","payment_method_enc",
    "monthly_charge","tenure_months","annual_value",
    "charge_vs_plan_avg",
    # Satisfaction & support
    "satisfaction_score","support_tickets","support_intensity",
    # RFM
    "recency_days","recency_band","purchase_frequency",
    "total_spend","avg_order_value","monthly_freq",
    "payment_failure_rate","avg_discount_rate",
    "product_diversity","channel_diversity",
    # CLV
    "clv","revenue_pm",
    # Engagement
    "avg_logins_pm","avg_feature_usage","avg_app_sessions",
    "avg_session_duration","avg_nps","email_ctr",
    "engagement_score","login_trend",
]

X = df[FEATURE_COLS].copy()
y = df["churned"].copy()

print(f"\n{'─'*55}")
print("📊  FEATURE ENGINEERING SUMMARY")
print(f"{'─'*55}")
print(f"  Total customers   : {len(df):>8,}")
print(f"  Features built    : {len(FEATURE_COLS):>8}")
print(f"  Churn rate        : {y.mean()*100:>7.1f}%")
print(f"  Missing values    : {X.isnull().sum().sum():>8}")
print(f"  Top correlations with churn:")
corr = df[FEATURE_COLS + ["churned"]].corr()["churned"].drop("churned").abs().nlargest(8)
for feat, val in corr.items():
    print(f"    {feat:<30}  r={val:.3f}")
print(f"{'─'*55}")

# Save processed data
df.to_csv("data/features_engineered.csv", index=False)
X.to_csv("data/X_features.csv",           index=False)
y.to_csv("data/y_target.csv",             index=False)
pd.Series(FEATURE_COLS).to_csv("data/feature_names.csv", index=False)

print("\n🎉  Feature engineering complete!")
print("   Saved: data/features_engineered.csv, X_features.csv, y_target.csv")
