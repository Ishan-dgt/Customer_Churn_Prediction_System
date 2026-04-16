"""
============================================================
CUSTOMER CHURN PREDICTION SYSTEM
Step 1: Data Generation + SQLite Population
============================================================
Generates 10,000 realistic customers with:
• Demographics + account info
• 3 years of transaction history
• Monthly engagement metrics
• ~26% natural churn rate (industry-realistic)
============================================================
"""

import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import json
import uuid

np.random.seed(2024)

DB_PATH   = Path("data/churn_system.db")
DATA_PATH = Path("data")
DATA_PATH.mkdir(exist_ok=True)

N_CUSTOMERS = 10_000
START_DATE  = datetime(2021, 1, 1)
END_DATE    = datetime(2024, 3, 31)

# ── Config ──────────────────────────────────────────────────
PLANS = {
    "Basic":      {"price_range":(19,39),  "churn_base":0.35, "weight":0.30},
    "Standard":   {"price_range":(45,79),  "churn_base":0.25, "weight":0.35},
    "Premium":    {"price_range":(89,149), "churn_base":0.18, "weight":0.25},
    "Enterprise": {"price_range":(200,500),"churn_base":0.08, "weight":0.10},
}
CONTRACTS = {
    "Monthly":   {"churn_mult":1.6, "weight":0.45},
    "Quarterly": {"churn_mult":1.1, "weight":0.30},
    "Annual":    {"churn_mult":0.5, "weight":0.25},
}
LOCATIONS = ["New York","Los Angeles","Chicago","Houston","Phoenix",
             "Philadelphia","San Antonio","San Diego","Dallas","Seattle"]
PAYMENTS  = ["Credit Card","Debit Card","Bank Transfer","PayPal","Auto-Pay"]
CATEGORIES= ["Software","Hardware","Support","Training","Consulting"]
CHANNELS  = ["Web","Mobile","In-Store","Phone"]


def random_date(start, end):
    delta = end - start
    return start + timedelta(days=np.random.randint(0, delta.days))


# ════════════════════════════════════════════════════════════
# GENERATE CUSTOMERS
# ════════════════════════════════════════════════════════════
print("⏳  Generating customers …")
customers = []

for i in range(N_CUSTOMERS):
    cid       = f"CUST-{i+1:06d}"
    plan      = np.random.choice(list(PLANS.keys()),
                    p=[v["weight"] for v in PLANS.values()])
    plan_cfg  = PLANS[plan]
    contract  = np.random.choice(list(CONTRACTS.keys()),
                    p=[v["weight"] for v in CONTRACTS.values()])
    contract_cfg = CONTRACTS[contract]

    age             = int(np.random.normal(42, 14))
    age             = max(18, min(80, age))
    gender          = np.random.choice(["Male","Female","Other"], p=[0.48,0.49,0.03])
    location        = np.random.choice(LOCATIONS)
    payment_method  = np.random.choice(PAYMENTS)
    signup_date     = random_date(START_DATE, datetime(2023, 12, 31))
    monthly_charge  = round(np.random.uniform(*plan_cfg["price_range"]), 2)
    num_dependents  = int(np.random.choice([0,1,2,3,4], p=[0.35,0.25,0.22,0.12,0.06]))
    has_partner     = int(np.random.random() < 0.52)
    satisfaction    = round(np.random.beta(4, 2) * 9 + 1, 1)
    support_tickets = int(np.random.poisson(lam=1.5))

    # Churn probability (realistic multi-factor)
    churn_prob = plan_cfg["churn_base"] * contract_cfg["churn_mult"]
    if satisfaction < 4:       churn_prob *= 1.8
    elif satisfaction > 8:     churn_prob *= 0.5
    if support_tickets > 5:    churn_prob *= 1.4
    if payment_method == "Auto-Pay": churn_prob *= 0.7
    tenure_days = (END_DATE - signup_date).days
    if tenure_days < 90:       churn_prob *= 1.3
    elif tenure_days > 730:    churn_prob *= 0.6
    churn_prob = min(0.90, max(0.02, churn_prob))

    churned    = int(np.random.random() < churn_prob)
    churn_date = None
    if churned:
        churn_date = random_date(
            signup_date + timedelta(days=30),
            END_DATE
        ).date()

    customers.append({
        "customer_id":     cid,
        "age":             age,
        "gender":          gender,
        "location":        location,
        "plan_type":       plan,
        "signup_date":     signup_date.date(),
        "contract_type":   contract,
        "payment_method":  payment_method,
        "monthly_charge":  monthly_charge,
        "num_dependents":  num_dependents,
        "has_partner":     has_partner,
        "satisfaction_score": satisfaction,
        "support_tickets": support_tickets,
        "churned":         churned,
        "churn_date":      churn_date,
    })

cust_df = pd.DataFrame(customers)
print(f"   ✅  {len(cust_df):,} customers | Churn rate: {cust_df['churned'].mean()*100:.1f}%")


# ════════════════════════════════════════════════════════════
# GENERATE TRANSACTIONS
# ════════════════════════════════════════════════════════════
print("⏳  Generating transactions …")
transactions = []

for _, cust in cust_df.iterrows():
    signup   = pd.Timestamp(cust["signup_date"])
    end      = pd.Timestamp(cust["churn_date"]) if cust["churned"] else pd.Timestamp(END_DATE)
    tenure_m = max(1, (end - signup).days // 30)
    base_freq= {"Basic":1.2,"Standard":2.5,"Premium":4.0,"Enterprise":6.0}[cust["plan_type"]]
    n_txn    = max(0, int(np.random.poisson(base_freq * tenure_m)))

    for _ in range(n_txn):
        txn_date = random_date(signup.to_pydatetime(), end.to_pydatetime())
        amount   = round(cust["monthly_charge"] * np.random.uniform(0.3, 3.5), 2)
        # Churning customers have more failed payments
        if cust["churned"] and np.random.random() < 0.12:
            status = "Failed"
        else:
            status = np.random.choice(
                ["Completed","Completed","Completed","Refunded","Pending"],
                p=[0.88, 0.00, 0.00, 0.07, 0.05]  # fixed
            )
        status = np.random.choice(
            ["Completed","Failed","Refunded","Pending"],
            p=[0.88 - (0.08 if cust["churned"] else 0),
               0.04 + (0.08 if cust["churned"] else 0),
               0.06, 0.02]
        )
        transactions.append({
            "transaction_id":  f"TXN-{len(transactions):08d}",
            "customer_id":     cust["customer_id"],
            "transaction_date":txn_date.date(),
            "amount":          amount,
            "product_category":np.random.choice(CATEGORIES),
            "payment_status":  status,
            "channel":         np.random.choice(CHANNELS, p=[0.45,0.30,0.15,0.10]),
            "discount_applied":round(np.random.choice([0,0,0,0.05,0.10,0.15],
                                    p=[0.60,0.00,0.10,0.15,0.10,0.05]),2),
        })

txn_df = pd.DataFrame(transactions)
print(f"   ✅  {len(txn_df):,} transactions generated")


# ════════════════════════════════════════════════════════════
# GENERATE ENGAGEMENT (monthly records)
# ════════════════════════════════════════════════════════════
print("⏳  Generating engagement records …")
engagement = []

for _, cust in cust_df.iterrows():
    signup  = pd.Timestamp(cust["signup_date"])
    end_dt  = pd.Timestamp(cust["churn_date"]) if cust["churned"] else pd.Timestamp(END_DATE)
    months  = pd.date_range(signup, end_dt, freq="MS")[:36]  # max 3 years

    for month in months:
        # Engagement drops as churn nears
        months_to_churn = (end_dt - month).days / 30 if cust["churned"] else 99
        decay = max(0.2, 1 - 0.07 * max(0, 6 - months_to_churn))

        base_logins = {"Basic":4,"Standard":8,"Premium":14,"Enterprise":22}[cust["plan_type"]]
        engagement.append({
            "customer_id":      cust["customer_id"],
            "event_date":       month.date(),
            "logins_per_month": max(0, int(np.random.poisson(base_logins * decay))),
            "feature_usage_score": round(np.clip(np.random.normal(60,20)*decay, 0, 100),1),
            "emails_opened":    max(0, int(np.random.poisson(8 * decay))),
            "emails_clicked":   max(0, int(np.random.poisson(2 * decay))),
            "app_sessions":     max(0, int(np.random.poisson(12 * decay))),
            "avg_session_mins": round(max(0, np.random.normal(18,8)*decay), 1),
            "nps_score":        int(np.clip(np.random.normal(
                                    cust["satisfaction_score"]*8-40, 15),  -100, 100)),
        })

eng_df = pd.DataFrame(engagement)
print(f"   ✅  {len(eng_df):,} engagement records generated")


# ════════════════════════════════════════════════════════════
# WRITE TO SQLITE
# ════════════════════════════════════════════════════════════
print("⏳  Writing to SQLite database …")
conn = sqlite3.connect(DB_PATH)

# Create tables
conn.executescript(open("sql/01_schema_and_queries.sql").read())

cust_df.to_sql("customers",     conn, if_exists="replace", index=False)
txn_df.to_sql("transactions",   conn, if_exists="replace", index=False)
eng_df.to_sql("engagement",     conn, if_exists="replace", index=False)

conn.commit()
conn.close()
print(f"   ✅  Database: {DB_PATH}")


# ════════════════════════════════════════════════════════════
# ALSO EXPORT CSVs (for Power BI + Excel)
# ════════════════════════════════════════════════════════════
print("⏳  Exporting CSVs …")
cust_df.to_csv("data/customers.csv",     index=False)
txn_df.to_csv("data/transactions.csv",   index=False)
eng_df.to_csv("data/engagement.csv",     index=False)
print(f"   ✅  CSVs exported to data/")

print(f"\n{'─'*55}")
print("📊  DATA SUMMARY")
print(f"{'─'*55}")
print(f"  Customers        : {len(cust_df):>8,}")
print(f"  Churned          : {cust_df['churned'].sum():>8,}  ({cust_df['churned'].mean()*100:.1f}%)")
print(f"  Transactions     : {len(txn_df):>8,}")
print(f"  Engagement rows  : {len(eng_df):>8,}")
print(f"  Plans breakdown  :")
for plan, grp in cust_df.groupby("plan_type"):
    print(f"    {plan:<12} : {len(grp):>5,} customers | "
          f"churn={grp['churned'].mean()*100:.1f}%")
print(f"{'─'*55}")
print("🎉  Data generation complete!")
