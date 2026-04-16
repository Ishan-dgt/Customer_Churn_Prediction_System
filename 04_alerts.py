"""
============================================================
CUSTOMER CHURN PREDICTION SYSTEM
Step 5: Automated Alerts Engine
============================================================
Channels:
  • Email (SMTP / SendGrid)
  • Telegram Bot
  • Slack Webhook
  • Internal DB alert log

Run modes:
  python 04_alerts.py --email
  python 04_alerts.py --telegram
  python 04_alerts.py --all
  python 04_alerts.py --dry-run    (preview without sending)
============================================================
"""

import sqlite3
import pandas as pd
import numpy as np
import json
import argparse
import smtplib
import os
from email.mime.text          import MIMEText
from email.mime.multipart     import MIMEMultipart
from datetime                 import datetime
from pathlib                  import Path
import urllib.request

DB_PATH = Path("data/churn_system.db")

# ── Alert Config (override with environment variables) ─────
EMAIL_CFG = {
    "smtp_host":   os.getenv("SMTP_HOST",   "smtp.gmail.com"),
    "smtp_port":   int(os.getenv("SMTP_PORT", "587")),
    "sender":      os.getenv("ALERT_EMAIL",  "alerts@yourcompany.com"),
    "password":    os.getenv("EMAIL_PASS",   "YOUR_APP_PASSWORD"),
    "recipients":  os.getenv("ALERT_TO",     "manager@yourcompany.com").split(","),
}

TELEGRAM_CFG = {
    "token":   os.getenv("TELEGRAM_TOKEN",  "YOUR_BOT_TOKEN"),
    "chat_id": os.getenv("TELEGRAM_CHAT_ID","YOUR_CHAT_ID"),
}

SLACK_CFG = {
    "webhook_url": os.getenv("SLACK_WEBHOOK","https://hooks.slack.com/services/YOUR/WEBHOOK"),
}


# ════════════════════════════════════════════════════════════
# FETCH HIGH-RISK CUSTOMERS
# ════════════════════════════════════════════════════════════

def get_unalerted_high_risk(min_prob: float = 0.70, limit: int = 50) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(f"""
        SELECT
            p.customer_id,
            c.plan_type,
            c.contract_type,
            c.location,
            ROUND(c.monthly_charge, 2)        AS monthly_charge,
            ROUND(c.monthly_charge * 12, 2)   AS annual_value,
            c.satisfaction_score,
            c.support_tickets,
            ROUND(p.churn_probability * 100, 1) AS churn_prob_pct,
            p.risk_segment,
            p.top_features,
            p.prediction_date
        FROM churn_predictions p
        JOIN customers c ON p.customer_id = c.customer_id
        WHERE p.risk_segment = 'High'
          AND p.churn_probability >= {min_prob}
          AND p.alert_sent = 0
        ORDER BY p.churn_probability DESC
        LIMIT {limit}
    """, conn)
    conn.close()
    return df


def mark_alerted(customer_ids: list):
    conn = sqlite3.connect(DB_PATH)
    placeholders = ",".join("?" * len(customer_ids))
    conn.execute(
        f"UPDATE churn_predictions SET alert_sent=1 WHERE customer_id IN ({placeholders})",
        customer_ids
    )
    conn.commit()
    conn.close()


# ════════════════════════════════════════════════════════════
# EMAIL ALERTS
# ════════════════════════════════════════════════════════════

def build_email_html(customers: pd.DataFrame) -> str:
    rows = ""
    for _, c in customers.head(20).iterrows():
        try:
            top = json.loads(c["top_features"])
            top_feat = ", ".join(list(top.keys())[:3])
        except Exception:
            top_feat = "N/A"

        color = "#ef4444" if c["churn_prob_pct"] >= 80 else "#f59e0b"
        rows += f"""
        <tr>
          <td style="padding:8px;border-bottom:1px solid #e5e7eb">{c['customer_id']}</td>
          <td style="padding:8px;border-bottom:1px solid #e5e7eb">{c['plan_type']}</td>
          <td style="padding:8px;border-bottom:1px solid #e5e7eb">${c['annual_value']:,.0f}</td>
          <td style="padding:8px;border-bottom:1px solid #e5e7eb;color:{color};font-weight:bold">
            {c['churn_prob_pct']}%</td>
          <td style="padding:8px;border-bottom:1px solid #e5e7eb">{top_feat}</td>
        </tr>"""

    return f"""
    <html><body style="font-family:Arial,sans-serif;color:#1f2937;margin:0;padding:20px">
    <div style="max-width:800px;margin:0 auto">
      <div style="background:linear-gradient(135deg,#ef4444,#b91c1c);
                  padding:24px;border-radius:12px 12px 0 0;color:white">
        <h1 style="margin:0;font-size:1.5rem">🚨 Customer Churn Alert</h1>
        <p style="margin:8px 0 0;opacity:.9">
          {len(customers)} high-risk customers detected — {datetime.now().strftime('%B %d, %Y %H:%M')}
        </p>
      </div>
      <div style="background:#fff;padding:24px;border:1px solid #e5e7eb;border-top:none">
        <div style="display:flex;gap:24px;margin-bottom:24px">
          <div style="background:#fef2f2;padding:16px;border-radius:8px;flex:1;text-align:center">
            <div style="font-size:2rem;font-weight:700;color:#ef4444">{len(customers)}</div>
            <div style="color:#6b7280;font-size:.85rem">High-Risk Customers</div>
          </div>
          <div style="background:#fff7ed;padding:16px;border-radius:8px;flex:1;text-align:center">
            <div style="font-size:2rem;font-weight:700;color:#ea580c">
              ${customers['annual_value'].sum():,.0f}</div>
            <div style="color:#6b7280;font-size:.85rem">ARR at Risk</div>
          </div>
          <div style="background:#fefce8;padding:16px;border-radius:8px;flex:1;text-align:center">
            <div style="font-size:2rem;font-weight:700;color:#ca8a04">
              {customers['churn_prob_pct'].mean():.1f}%</div>
            <div style="color:#6b7280;font-size:.85rem">Avg Churn Probability</div>
          </div>
        </div>
        <h2 style="font-size:1rem;color:#374151;margin-bottom:12px">Top At-Risk Customers</h2>
        <table style="width:100%;border-collapse:collapse;font-size:.85rem">
          <thead><tr style="background:#f9fafb">
            <th style="padding:10px 8px;text-align:left;color:#6b7280">Customer ID</th>
            <th style="padding:10px 8px;text-align:left;color:#6b7280">Plan</th>
            <th style="padding:10px 8px;text-align:left;color:#6b7280">Annual Value</th>
            <th style="padding:10px 8px;text-align:left;color:#6b7280">Churn Risk</th>
            <th style="padding:10px 8px;text-align:left;color:#6b7280">Top Risk Factors</th>
          </tr></thead>
          <tbody>{rows}</tbody>
        </table>
        <div style="margin-top:24px;padding:16px;background:#eff6ff;
                    border-radius:8px;border-left:4px solid #3b82f6">
          <strong>Recommended Actions:</strong><br>
          1. Contact top 10 customers within 24 hours<br>
          2. Offer retention incentive (discount / upgrade)<br>
          3. Assign dedicated success manager for Enterprise accounts<br>
          4. Review and resolve any open support tickets
        </div>
      </div>
    </div>
    </body></html>
    """


def send_email_alert(customers: pd.DataFrame, dry_run: bool = False) -> bool:
    html = build_email_html(customers)
    arr_at_risk = customers["annual_value"].sum()

    msg = MIMEMultipart("alternative")
    msg["Subject"] = (f"🚨 Churn Alert: {len(customers)} High-Risk Customers | "
                      f"${arr_at_risk:,.0f} ARR at Risk")
    msg["From"]    = EMAIL_CFG["sender"]
    msg["To"]      = ", ".join(EMAIL_CFG["recipients"])
    msg.attach(MIMEText(html, "html"))

    if dry_run:
        print(f"  [DRY RUN] Email: {len(customers)} customers, ${arr_at_risk:,.0f} ARR")
        print(f"  [DRY RUN] To: {EMAIL_CFG['recipients']}")
        return True

    try:
        server = smtplib.SMTP(EMAIL_CFG["smtp_host"], EMAIL_CFG["smtp_port"])
        server.starttls()
        server.login(EMAIL_CFG["sender"], EMAIL_CFG["password"])
        server.sendmail(EMAIL_CFG["sender"], EMAIL_CFG["recipients"], msg.as_string())
        server.quit()
        print(f"  ✅  Email sent to {EMAIL_CFG['recipients']}")
        return True
    except Exception as e:
        print(f"  ❌  Email failed: {e}")
        return False


# ════════════════════════════════════════════════════════════
# TELEGRAM ALERTS
# ════════════════════════════════════════════════════════════

def send_telegram_alert(customers: pd.DataFrame, dry_run: bool = False) -> bool:
    top5 = customers.head(5)
    lines = [
        f"🚨 *CHURN ALERT — {datetime.now().strftime('%Y-%m-%d %H:%M')}*",
        f"",
        f"📊 *{len(customers)} High-Risk Customers Detected*",
        f"💰 ARR at Risk: *${customers['annual_value'].sum():,.0f}*",
        f"",
        f"*Top 5 Priority Customers:*",
    ]
    for _, c in top5.iterrows():
        lines.append(
            f"• `{c['customer_id']}` — {c['plan_type']} — "
            f"*{c['churn_prob_pct']}%* risk — ${c['annual_value']:,.0f}/yr"
        )
    lines += [
        f"",
        f"🎯 *Action Required:* Contact these customers within 24 hours",
        f"📈 View full report at: http://your-dashboard.com/high-risk",
    ]
    message = "\n".join(lines)

    if dry_run:
        print(f"  [DRY RUN] Telegram message ({len(message)} chars):")
        print(f"  {message[:200]}…")
        return True

    url  = f"https://api.telegram.org/bot{TELEGRAM_CFG['token']}/sendMessage"
    data = json.dumps({
        "chat_id":    TELEGRAM_CFG["chat_id"],
        "text":       message,
        "parse_mode": "Markdown",
    }).encode("utf-8")
    req  = urllib.request.Request(url, data=data,
                                  headers={"Content-Type":"application/json"})
    try:
        urllib.request.urlopen(req, timeout=10)
        print("  ✅  Telegram alert sent")
        return True
    except Exception as e:
        print(f"  ❌  Telegram failed: {e}")
        return False


# ════════════════════════════════════════════════════════════
# SLACK ALERTS
# ════════════════════════════════════════════════════════════

def send_slack_alert(customers: pd.DataFrame, dry_run: bool = False) -> bool:
    arr = customers["annual_value"].sum()
    payload = {
        "blocks": [
            {"type":"header","text":{"type":"plain_text",
             "text":f"🚨 Churn Alert — {len(customers)} High-Risk Customers"}},
            {"type":"section","fields":[
                {"type":"mrkdwn","text":f"*ARR at Risk:*\n${arr:,.0f}"},
                {"type":"mrkdwn","text":f"*Avg Prob:*\n{customers['churn_prob_pct'].mean():.1f}%"},
                {"type":"mrkdwn","text":f"*Date:*\n{datetime.now().strftime('%Y-%m-%d')}"},
                {"type":"mrkdwn","text":f"*Top Plan:*\n{customers['plan_type'].value_counts().idxmax()}"},
            ]},
            {"type":"divider"},
            {"type":"section","text":{"type":"mrkdwn",
             "text":"*Top 3 Priority Customers:*\n" +
             "\n".join(f"• `{c['customer_id']}` — {c['plan_type']} — "
                      f"*{c['churn_prob_pct']}%* churn risk"
                      for _, c in customers.head(3).iterrows())}},
            {"type":"actions","elements":[
                {"type":"button","text":{"type":"plain_text","text":"View Dashboard"},
                 "url":"http://your-dashboard.com/high-risk","style":"danger"},
            ]}
        ]
    }

    if dry_run:
        print(f"  [DRY RUN] Slack payload: {len(customers)} customers, ${arr:,.0f} ARR")
        return True

    data = json.dumps(payload).encode("utf-8")
    req  = urllib.request.Request(SLACK_CFG["webhook_url"], data=data,
                                  headers={"Content-Type":"application/json"})
    try:
        urllib.request.urlopen(req, timeout=10)
        print("  ✅  Slack alert sent")
        return True
    except Exception as e:
        print(f"  ❌  Slack failed: {e}")
        return False


# ════════════════════════════════════════════════════════════
# MAIN ALERTING PIPELINE
# ════════════════════════════════════════════════════════════

def run_alerts(mode: str = "all", dry_run: bool = False):
    print(f"\n{'═'*55}")
    print(f"  CHURN ALERT ENGINE  {'[DRY RUN]' if dry_run else ''}")
    print(f"{'═'*55}")

    customers = get_unalerted_high_risk()
    if customers.empty:
        print("  ✅  No new high-risk customers to alert.")
        return

    print(f"  Found {len(customers)} high-risk customers")
    print(f"  Total ARR at risk: ${customers['annual_value'].sum():,.0f}")
    print(f"  Avg churn probability: {customers['churn_prob_pct'].mean():.1f}%\n")

    sent_ok = []
    if mode in ["all","email"]:
        print("📧  Sending email alert …")
        if send_email_alert(customers, dry_run):
            sent_ok.append("email")

    if mode in ["all","telegram"]:
        print("📱  Sending Telegram alert …")
        if send_telegram_alert(customers, dry_run):
            sent_ok.append("telegram")

    if mode in ["all","slack"]:
        print("💬  Sending Slack alert …")
        if send_slack_alert(customers, dry_run):
            sent_ok.append("slack")

    if not dry_run and sent_ok:
        mark_alerted(customers["customer_id"].tolist())
        print(f"\n  ✅  Marked {len(customers)} customers as alerted in DB")

    print(f"\n  Channels sent: {sent_ok or ['none (dry run or error)']}")
    print("  Alert run complete.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Churn Alert Engine")
    parser.add_argument("--mode",    default="all",
                        choices=["all","email","telegram","slack"])
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview alerts without sending")
    args = parser.parse_args()
    run_alerts(mode=args.mode, dry_run=args.dry_run)
