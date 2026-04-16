-- ============================================================
-- CUSTOMER CHURN PREDICTION SYSTEM
-- Database Schema + Extraction Queries
-- ============================================================
-- Engine: SQLite (dev) / PostgreSQL (prod)
-- Tables: customers, transactions, engagement, predictions
-- ============================================================

-- ─────────────────────────────────────────────────────────────
-- TABLE 1: CUSTOMERS (Demographics + Account Info)
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS customers (
    customer_id       TEXT PRIMARY KEY,
    age               INTEGER,
    gender            TEXT CHECK(gender IN ('Male','Female','Other')),
    location          TEXT,
    plan_type         TEXT CHECK(plan_type IN ('Basic','Standard','Premium','Enterprise')),
    signup_date       DATE,
    contract_type     TEXT CHECK(contract_type IN ('Monthly','Quarterly','Annual')),
    payment_method    TEXT,
    monthly_charge    REAL,
    num_dependents    INTEGER DEFAULT 0,
    has_partner       INTEGER DEFAULT 0,  -- boolean
    satisfaction_score REAL,              -- 1-10
    support_tickets    INTEGER DEFAULT 0,
    churned           INTEGER DEFAULT 0,  -- target: 0=active, 1=churned
    churn_date        DATE,
    created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ─────────────────────────────────────────────────────────────
-- TABLE 2: TRANSACTIONS (Purchase History)
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id    TEXT PRIMARY KEY,
    customer_id       TEXT REFERENCES customers(customer_id),
    transaction_date  DATE NOT NULL,
    amount            REAL NOT NULL,
    product_category  TEXT,
    payment_status    TEXT CHECK(payment_status IN ('Completed','Failed','Refunded','Pending')),
    channel           TEXT CHECK(channel IN ('Web','Mobile','In-Store','Phone')),
    discount_applied  REAL DEFAULT 0,
    created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ─────────────────────────────────────────────────────────────
-- TABLE 3: ENGAGEMENT (Behavioral Metrics)
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS engagement (
    engagement_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id       TEXT REFERENCES customers(customer_id),
    event_date        DATE NOT NULL,
    logins_per_month  INTEGER DEFAULT 0,
    feature_usage_score REAL,            -- 0-100
    emails_opened     INTEGER DEFAULT 0,
    emails_clicked    INTEGER DEFAULT 0,
    app_sessions      INTEGER DEFAULT 0,
    avg_session_mins  REAL DEFAULT 0,
    nps_score         INTEGER,           -- -100 to 100
    created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ─────────────────────────────────────────────────────────────
-- TABLE 4: CHURN PREDICTIONS (ML Output Store)
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS churn_predictions (
    prediction_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id       TEXT REFERENCES customers(customer_id),
    prediction_date   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    model_name        TEXT,
    churn_probability REAL,
    churn_predicted   INTEGER,
    risk_segment      TEXT CHECK(risk_segment IN ('High','Medium','Low')),
    confidence_score  REAL,
    top_features      TEXT,              -- JSON string of SHAP top features
    alert_sent        INTEGER DEFAULT 0,
    action_taken      TEXT
);

-- ─────────────────────────────────────────────────────────────
-- TABLE 5: MODEL REGISTRY
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS model_registry (
    model_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name        TEXT NOT NULL,
    version           TEXT,
    trained_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    accuracy          REAL,
    precision_score   REAL,
    recall_score      REAL,
    f1_score          REAL,
    auc_roc           REAL,
    training_rows     INTEGER,
    feature_count     INTEGER,
    model_path        TEXT,
    is_active         INTEGER DEFAULT 1,
    notes             TEXT
);

-- ─────────────────────────────────────────────────────────────
-- INDEXES for Performance
-- ─────────────────────────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_transactions_customer ON transactions(customer_id);
CREATE INDEX IF NOT EXISTS idx_transactions_date     ON transactions(transaction_date);
CREATE INDEX IF NOT EXISTS idx_engagement_customer   ON engagement(customer_id);
CREATE INDEX IF NOT EXISTS idx_predictions_customer  ON churn_predictions(customer_id);
CREATE INDEX IF NOT EXISTS idx_predictions_risk      ON churn_predictions(risk_segment);


-- ============================================================
-- EXTRACTION QUERIES
-- ============================================================

-- ─────────────────────────────────────────────────────────────
-- Q1: Customer Demographics with Account Age
-- ─────────────────────────────────────────────────────────────
-- SELECT
--     c.customer_id,
--     c.age,
--     c.gender,
--     c.location,
--     c.plan_type,
--     c.contract_type,
--     c.payment_method,
--     c.monthly_charge,
--     c.num_dependents,
--     c.has_partner,
--     c.satisfaction_score,
--     c.support_tickets,
--     CAST(JULIANDAY('now') - JULIANDAY(c.signup_date) AS INTEGER) AS tenure_days,
--     ROUND(CAST(JULIANDAY('now') - JULIANDAY(c.signup_date) AS REAL) / 30.44, 1) AS tenure_months,
--     c.churned
-- FROM customers c;

-- ─────────────────────────────────────────────────────────────
-- Q2: RFM Metrics per Customer
-- ─────────────────────────────────────────────────────────────
-- SELECT
--     t.customer_id,
--     CAST(JULIANDAY('now') - JULIANDAY(MAX(t.transaction_date)) AS INTEGER)
--         AS recency_days,
--     COUNT(t.transaction_id)
--         AS frequency,
--     ROUND(SUM(t.amount), 2)
--         AS monetary_total,
--     ROUND(AVG(t.amount), 2)
--         AS avg_order_value,
--     ROUND(SUM(CASE WHEN t.payment_status = 'Failed' THEN 1.0 ELSE 0 END)
--           / COUNT(*), 4) AS payment_failure_rate,
--     MIN(t.transaction_date) AS first_purchase,
--     MAX(t.transaction_date) AS last_purchase
-- FROM transactions t
-- WHERE t.payment_status != 'Refunded'
-- GROUP BY t.customer_id;

-- ─────────────────────────────────────────────────────────────
-- Q3: Engagement Aggregates per Customer
-- ─────────────────────────────────────────────────────────────
-- SELECT
--     e.customer_id,
--     ROUND(AVG(e.logins_per_month), 2)     AS avg_logins_pm,
--     ROUND(AVG(e.feature_usage_score), 2)   AS avg_feature_usage,
--     SUM(e.emails_opened)                   AS total_emails_opened,
--     SUM(e.emails_clicked)                  AS total_emails_clicked,
--     ROUND(AVG(e.app_sessions), 2)          AS avg_app_sessions,
--     ROUND(AVG(e.avg_session_mins), 2)      AS avg_session_duration,
--     ROUND(AVG(e.nps_score), 1)             AS avg_nps,
--     ROUND(SUM(e.emails_clicked) * 1.0
--           / NULLIF(SUM(e.emails_opened),0), 4) AS email_ctr
-- FROM engagement e
-- GROUP BY e.customer_id;

-- ─────────────────────────────────────────────────────────────
-- Q4: MASTER CHURN FEATURE TABLE (joins all 3 sources)
-- ─────────────────────────────────────────────────────────────
-- SELECT
--     c.customer_id,
--     -- Demographics
--     c.age, c.gender, c.location, c.plan_type,
--     c.contract_type, c.payment_method,
--     c.monthly_charge, c.num_dependents, c.has_partner,
--     c.satisfaction_score, c.support_tickets,
--     ROUND(CAST(JULIANDAY('now')-JULIANDAY(c.signup_date) AS REAL)/30.44,1) AS tenure_months,
--     -- Transactions (RFM)
--     COALESCE(rfm.recency_days, 999)       AS recency_days,
--     COALESCE(rfm.frequency, 0)            AS purchase_frequency,
--     COALESCE(rfm.monetary_total, 0)       AS total_revenue,
--     COALESCE(rfm.avg_order_value, 0)      AS avg_order_value,
--     COALESCE(rfm.payment_failure_rate, 0) AS payment_failure_rate,
--     -- Engagement
--     COALESCE(eng.avg_logins_pm, 0)        AS avg_logins_pm,
--     COALESCE(eng.avg_feature_usage, 0)    AS feature_usage_score,
--     COALESCE(eng.avg_nps, 0)              AS nps_score,
--     COALESCE(eng.avg_app_sessions, 0)     AS app_sessions_pm,
--     COALESCE(eng.email_ctr, 0)            AS email_ctr,
--     -- Target
--     c.churned
-- FROM customers c
-- LEFT JOIN (...Q2...) rfm ON c.customer_id = rfm.customer_id
-- LEFT JOIN (...Q3...) eng ON c.customer_id = eng.customer_id;

-- ─────────────────────────────────────────────────────────────
-- Q5: High-Risk Customer Alert List (for notifications)
-- ─────────────────────────────────────────────────────────────
-- SELECT
--     p.customer_id,
--     c.plan_type,
--     c.monthly_charge,
--     ROUND(c.monthly_charge * 12, 2) AS annual_value,
--     p.churn_probability,
--     p.risk_segment,
--     p.top_features,
--     p.alert_sent,
--     c.satisfaction_score
-- FROM churn_predictions p
-- JOIN customers c ON p.customer_id = c.customer_id
-- WHERE p.risk_segment = 'High'
--   AND p.alert_sent = 0
--   AND p.prediction_date = (
--       SELECT MAX(p2.prediction_date)
--       FROM churn_predictions p2
--       WHERE p2.customer_id = p.customer_id
--   )
-- ORDER BY p.churn_probability DESC;

-- ─────────────────────────────────────────────────────────────
-- Q6: Model Performance Tracking Over Time
-- ─────────────────────────────────────────────────────────────
-- SELECT
--     model_name, version, trained_at,
--     ROUND(accuracy*100,2)        AS accuracy_pct,
--     ROUND(precision_score*100,2) AS precision_pct,
--     ROUND(recall_score*100,2)    AS recall_pct,
--     ROUND(f1_score*100,2)        AS f1_pct,
--     ROUND(auc_roc*100,2)         AS auc_roc_pct,
--     training_rows
-- FROM model_registry
-- ORDER BY trained_at DESC;

-- ─────────────────────────────────────────────────────────────
-- Q7: Churn Rate by Segment (for Power BI KPIs)
-- ─────────────────────────────────────────────────────────────
-- SELECT
--     plan_type,
--     contract_type,
--     COUNT(*) AS total_customers,
--     SUM(churned) AS churned_count,
--     ROUND(AVG(churned)*100, 2) AS churn_rate_pct,
--     ROUND(AVG(monthly_charge), 2) AS avg_monthly_charge,
--     ROUND(SUM(CASE WHEN churned=1 THEN monthly_charge ELSE 0 END)*12, 0)
--         AS annual_revenue_at_risk
-- FROM customers
-- GROUP BY plan_type, contract_type
-- ORDER BY churn_rate_pct DESC;

SELECT 'Schema and queries ready.' AS status;
