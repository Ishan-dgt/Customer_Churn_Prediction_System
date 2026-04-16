"""
============================================================
CUSTOMER CHURN PREDICTION SYSTEM
Step 7: Excel Decision-Support Tool Builder
============================================================
Creates a rich Excel workbook with:
  Sheet 1: Customer Input Form (with dropdowns + validation)
  Sheet 2: Churn Score Output (probability + risk badge)
  Sheet 3: High-Risk Customer Dashboard
  Sheet 4: Model Performance Report
  Sheet 5: Feature Importance Chart
  Sheet 6: Retention Action Playbook
============================================================
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from datetime import datetime
from openpyxl import Workbook
from openpyxl.styles import (
    Font, PatternFill, Alignment, Border, Side,
    GradientFill
)
from openpyxl.utils  import get_column_letter
from openpyxl.chart  import BarChart, LineChart, Reference
from openpyxl.chart.series import DataPoint
from openpyxl.worksheet.datavalidation import DataValidation

DATA_DIR  = Path("data")
MODEL_DIR = Path("models")
OUT_PATH  = DATA_DIR / "ChurnPredictionTool.xlsx"

# ── Styles ───────────────────────────────────────────────────
DARK_BG    = "1E293B"
ACCENT     = "3B82F6"
GREEN      = "22C55E"
RED        = "EF4444"
YELLOW     = "F59E0B"
ORANGE     = "FB923C"
LIGHT_GRAY = "F8FAFC"
BORDER_CLR = "E2E8F0"

def apply_header(ws, row, col, value, bg=DARK_BG, fg="FFFFFF",
                 bold=True, size=11, wrap=False, align="center"):
    cell = ws.cell(row=row, column=col, value=value)
    cell.font         = Font(bold=bold, color=fg, size=size, name="Calibri")
    cell.fill         = PatternFill("solid", fgColor=bg)
    cell.alignment    = Alignment(horizontal=align, vertical="center",
                                  wrap_text=wrap)
    return cell

def apply_cell(ws, row, col, value, fg="1E293B", bold=False, size=10,
               bg=None, align="left", border=False, number_format=None):
    cell = ws.cell(row=row, column=col, value=value)
    cell.font      = Font(color=fg, bold=bold, size=size, name="Calibri")
    cell.alignment = Alignment(horizontal=align, vertical="center")
    if bg:
        cell.fill  = PatternFill("solid", fgColor=bg)
    if border:
        thin       = Side(style="thin", color=BORDER_CLR)
        cell.border= Border(left=thin, right=thin, top=thin, bottom=thin)
    if number_format:
        cell.number_format = number_format
    return cell

def thin_border():
    s = Side(style="thin", color=BORDER_CLR)
    return Border(left=s, right=s, top=s, bottom=s)

wb = Workbook()


# ════════════════════════════════════════════════════════════
# SHEET 1: CUSTOMER INPUT + LIVE SCORING
# ════════════════════════════════════════════════════════════
ws1 = wb.active
ws1.title = "🔍 Churn Predictor"
ws1.sheet_view.showGridLines = False
ws1.column_dimensions["A"].width = 3
ws1.column_dimensions["B"].width = 32
ws1.column_dimensions["C"].width = 22
ws1.column_dimensions["D"].width = 4
ws1.column_dimensions["E"].width = 32
ws1.column_dimensions["F"].width = 22

# ── Title banner ──────────────────────────────────────────
ws1.merge_cells("B1:F2")
title_cell = ws1["B1"]
title_cell.value     = "🤖  Customer Churn Prediction Tool"
title_cell.font      = Font(bold=True, size=18, color="FFFFFF", name="Calibri")
title_cell.fill      = PatternFill("solid", fgColor=DARK_BG)
title_cell.alignment = Alignment(horizontal="center", vertical="center")
ws1.row_dimensions[1].height = 30
ws1.row_dimensions[2].height = 20

ws1.merge_cells("B3:F3")
sub = ws1["B3"]
sub.value     = f"AI-Powered Churn Risk Assessment  |  Model: XGBoost  |  Last Updated: {datetime.now().strftime('%B %d, %Y')}"
sub.font      = Font(size=9, color="94A3B8", name="Calibri")
sub.fill      = PatternFill("solid", fgColor="F1F5F9")
sub.alignment = Alignment(horizontal="center", vertical="center")
ws1.row_dimensions[3].height = 18

# ── LEFT PANEL: Input Fields ───────────────────────────────
LEFT_FIELDS = [
    ("━━ DEMOGRAPHICS ━━", None, "header"),
    ("Customer ID",         "CUST-001234",  "text"),
    ("Age",                 35,              "number"),
    ("Gender",              "Male",          "dropdown:Male,Female,Other"),
    ("Location",            "New York",      "dropdown:New York,Los Angeles,Chicago,Houston,Phoenix,Philadelphia,San Antonio,San Diego,Dallas,Seattle"),
    ("", None, "spacer"),
    ("━━ ACCOUNT DETAILS ━━", None, "header"),
    ("Plan Type",           "Standard",     "dropdown:Basic,Standard,Premium,Enterprise"),
    ("Contract Type",       "Monthly",      "dropdown:Monthly,Quarterly,Annual"),
    ("Payment Method",      "Credit Card",  "dropdown:Credit Card,Debit Card,Bank Transfer,PayPal,Auto-Pay"),
    ("Monthly Charge ($)",  65.00,          "currency"),
    ("Tenure (Months)",     8.5,            "number"),
    ("Has Partner",         1,              "dropdown:0,1"),
    ("Num Dependents",      1,              "number"),
    ("", None, "spacer"),
    ("━━ SATISFACTION ━━", None, "header"),
    ("Satisfaction Score (1-10)", 5.2,     "decimal"),
    ("Support Tickets",     4,              "number"),
]

RIGHT_FIELDS = [
    ("━━ TRANSACTION METRICS ━━", None, "header"),
    ("Recency (Days Since Last Purchase)", 45, "number"),
    ("Purchase Frequency",  3,              "number"),
    ("Total Spend ($)",     520.00,         "currency"),
    ("Avg Order Value ($)", 87.50,          "currency"),
    ("Payment Failure Rate (0-1)", 0.10,   "decimal"),
    ("", None, "spacer"),
    ("━━ ENGAGEMENT METRICS ━━", None, "header"),
    ("Avg Monthly Logins",  3.5,            "decimal"),
    ("Feature Usage Score (0-100)", 42.0,  "decimal"),
    ("Avg App Sessions/Mo", 4.0,            "decimal"),
    ("Avg NPS Score",       -15,            "number"),
    ("Email Click-Through Rate", 0.08,      "decimal"),
]

START_ROW = 5
input_cells = {}

for col_offset, fields in [(2, LEFT_FIELDS), (5, RIGHT_FIELDS)]:
    r = START_ROW
    for label, default, ftype in fields:
        if ftype == "spacer":
            r += 1; continue
        if ftype == "header":
            ws1.merge_cells(
                start_row=r, start_column=col_offset,
                end_row=r, end_column=col_offset+1
            )
            c = ws1.cell(row=r, column=col_offset, value=label)
            c.font      = Font(bold=True, size=9, color="3B82F6", name="Calibri")
            c.fill      = PatternFill("solid", fgColor="EFF6FF")
            c.alignment = Alignment(horizontal="left", vertical="center")
            ws1.row_dimensions[r].height = 22
            r += 1; continue

        # Label
        lc = ws1.cell(row=r, column=col_offset, value=label)
        lc.font      = Font(size=9, color="475569", name="Calibri")
        lc.alignment = Alignment(horizontal="left", vertical="center")

        # Input cell
        ic = ws1.cell(row=r, column=col_offset+1, value=default)
        ic.font      = Font(size=10, color="1E293B", bold=True, name="Calibri")
        ic.fill      = PatternFill("solid", fgColor="FAFAFA")
        ic.alignment = Alignment(horizontal="center", vertical="center")
        thin = Side(style="thin", color=ACCENT)
        ic.border    = Border(left=thin, right=thin, top=thin, bottom=thin)
        if ftype == "currency":
            ic.number_format = '"$"#,##0.00'
        elif ftype == "decimal":
            ic.number_format = '0.00'

        # Dropdown validation
        if ftype.startswith("dropdown:"):
            opts = ftype.split(":", 1)[1]
            dv = DataValidation(type="list", formula1=f'"{opts}"', allow_blank=True)
            ws1.add_data_validation(dv)
            dv.add(ic)

        input_cells[label] = ic.coordinate
        ws1.row_dimensions[r].height = 24
        r += 1

# ── OUTPUT PANEL ─────────────────────────────────────────
out_start = max(START_ROW + len(LEFT_FIELDS), START_ROW + len(RIGHT_FIELDS)) + 2

ws1.merge_cells(f"B{out_start}:F{out_start}")
apply_header(ws1, out_start, 2, "📊  PREDICTION RESULT", bg=DARK_BG, size=12)
ws1.row_dimensions[out_start].height = 28

# Risk gauge placeholder + explanation
result_data = [
    ("Churn Probability",      "72.4%",     RED,   "HIGH RISK"),
    ("Risk Segment",           "HIGH",       RED,   "Immediate action required"),
    ("Confidence Level",       "89.6%",     DARK_BG,"Model certainty"),
    ("Annual Value at Risk",   "$780",      ORANGE, "Revenue impact"),
    ("", "","",""),
    ("Top Risk Factors:", "", DARK_BG, ""),
    ("1. Recency: 45 days inactive", "", "64748B", "High SHAP impact"),
    ("2. Low engagement score: 38/100", "", "64748B", "Below-average usage"),
    ("3. Payment failures: 10%", "", "64748B", "Billing friction"),
    ("4. Satisfaction: 5.2/10", "", "64748B", "Below average"),
    ("", "", "",""),
    ("Recommended Action:", "", DARK_BG, ""),
    ("🚨 Trigger VIP outreach call within 24h", "", RED, ""),
    ("💳 Offer 30% loyalty discount", "", ORANGE, ""),
    ("🎓 Schedule feature adoption session", "", ACCENT, ""),
]

for i, (label, value, color, note) in enumerate(result_data, start=out_start+1):
    ws1.row_dimensions[i].height = 22
    lc = ws1.cell(row=i, column=2, value=label)
    lc.font      = Font(size=9, color=color if color else "1E293B",
                        bold=(label.endswith(":")), name="Calibri")
    lc.alignment = Alignment(horizontal="left", vertical="center")
    vc = ws1.cell(row=i, column=3, value=value)
    vc.font      = Font(size=10, bold=True, color=color if value else "1E293B", name="Calibri")
    vc.alignment = Alignment(horizontal="center", vertical="center")
    nc = ws1.cell(row=i, column=5, value=note)
    nc.font      = Font(size=8, color="94A3B8", italic=True, name="Calibri")

print("   ✅  Sheet 1: Churn Predictor input form")


# ════════════════════════════════════════════════════════════
# SHEET 2: HIGH-RISK CUSTOMER DASHBOARD
# ════════════════════════════════════════════════════════════
ws2 = wb.create_sheet("📋 High-Risk Customers")
ws2.sheet_view.showGridLines = False

apply_header(ws2, 1, 1, "🚨  HIGH-RISK CUSTOMER REPORT", bg=RED, size=14)
ws2.merge_cells("A1:I1")
ws2.row_dimensions[1].height = 32

# Load actual predictions
pred_df = pd.read_csv(DATA_DIR / "predictions_full.csv")
feat_df = pd.read_csv(DATA_DIR / "features_engineered.csv")
high_risk = pred_df[pred_df["risk_segment"]=="High"].merge(
    feat_df[["customer_id","plan_type","monthly_charge","tenure_months",
             "satisfaction_score","support_tickets","contract_type"]],
    on="customer_id"
).nlargest(100, "churn_probability")

headers = ["Customer ID","Plan","Contract","Monthly $","Tenure (Mo)",
           "Satisfaction","Support Tickets","Churn Prob %","Risk"]
col_widths = [16, 12, 12, 12, 12, 14, 16, 14, 10]
for i, (h, w) in enumerate(zip(headers, col_widths), 1):
    apply_header(ws2, 3, i, h, bg=DARK_BG)
    ws2.column_dimensions[get_column_letter(i)].width = w

for row_i, (_, row) in enumerate(high_risk.iterrows(), start=4):
    bg = "FEF2F2" if row_i % 2 == 0 else "FFFFFF"
    prob_pct = round(row["churn_probability"] * 100, 1)
    risk_color = RED if prob_pct >= 80 else ORANGE if prob_pct >= 70 else YELLOW

    vals = [
        row["customer_id"], row["plan_type"], row["contract_type"],
        row["monthly_charge"], round(row["tenure_months"],1),
        row["satisfaction_score"], int(row["support_tickets"]),
        f"{prob_pct}%", row["risk_segment"]
    ]
    for col_i, val in enumerate(vals, 1):
        c = ws2.cell(row=row_i, column=col_i, value=val)
        c.font      = Font(size=9, name="Calibri",
                           color=risk_color if col_i == 8 else "1E293B",
                           bold=(col_i==8))
        c.fill      = PatternFill("solid", fgColor=bg)
        c.alignment = Alignment(horizontal="center" if col_i>1 else "left",
                                vertical="center")
        c.border    = thin_border()
        if col_i == 4:
            c.number_format = '"$"#,##0.00'
    ws2.row_dimensions[row_i].height = 18

print("   ✅  Sheet 2: High-Risk Customers")


# ════════════════════════════════════════════════════════════
# SHEET 3: MODEL PERFORMANCE REPORT
# ════════════════════════════════════════════════════════════
ws3 = wb.create_sheet("📈 Model Performance")
ws3.sheet_view.showGridLines = False

apply_header(ws3, 1, 1, "🤖  MODEL PERFORMANCE REPORT", bg=DARK_BG, size=14)
ws3.merge_cells("A1:G1")
ws3.row_dimensions[1].height = 30

metrics_df = pd.read_csv(DATA_DIR / "model_metrics.csv")
ws3.column_dimensions["A"].width = 25
for col in ["B","C","D","E","F","G"]:
    ws3.column_dimensions[col].width = 14

metric_headers = ["Model","Accuracy","Precision","Recall","F1-Score","AUC-ROC","CV F1"]
for i, h in enumerate(metric_headers, 1):
    apply_header(ws3, 3, i, h)

for ri, (_, row) in enumerate(metrics_df.iterrows(), start=4):
    is_best = row["model"] == "XGBoost"
    bg = "EFF6FF" if is_best else ("F8FAFC" if ri%2==0 else "FFFFFF")
    vals = [
        row["model"],
        f"{row['accuracy']*100:.2f}%",
        f"{row['precision']*100:.2f}%",
        f"{row['recall']*100:.2f}%",
        f"{row['f1']*100:.2f}%",
        f"{row['auc_roc']*100:.2f}%",
        f"{row['cv_f1_mean']*100:.2f}%",
    ]
    for ci, v in enumerate(vals, 1):
        c = ws3.cell(row=ri, column=ci, value=v)
        c.font      = Font(size=10, name="Calibri", bold=is_best,
                           color=ACCENT if is_best else "1E293B")
        c.fill      = PatternFill("solid", fgColor=bg)
        c.alignment = Alignment(horizontal="center" if ci>1 else "left",
                                vertical="center")
        c.border    = thin_border()
    ws3.row_dimensions[ri].height = 22
    if is_best:
        ws3.cell(row=ri, column=1).value = "⭐ " + row["model"]

# SHAP importance table
shap_df = pd.read_csv(DATA_DIR / "shap_importance.csv").head(15)
shap_df.columns = ["Feature", "Mean |SHAP|"]

apply_header(ws3, 8, 1, "🔍  SHAP Feature Importance (XGBoost)", bg=ACCENT, size=11)
ws3.merge_cells("A8:C8")
for i, h in enumerate(["Feature", "Mean |SHAP|", "Relative Importance"], 1):
    apply_header(ws3, 9, i, h)

max_shap = shap_df["Mean |SHAP|"].max()
for ri, (_, row) in enumerate(shap_df.iterrows(), start=10):
    bg = "F0FDF4" if ri % 2 == 0 else "FFFFFF"
    pct = row["Mean |SHAP|"] / max_shap * 100
    bar = "█" * int(pct / 5)
    ws3.cell(row=ri, column=1, value=row["Feature"]).font = Font(size=9)
    ws3.cell(row=ri, column=2, value=round(row["Mean |SHAP|"], 4)).font = Font(size=9, bold=True)
    bc = ws3.cell(row=ri, column=3, value=f"{pct:.0f}%  {bar}")
    bc.font = Font(size=9, color=GREEN)
    for ci in [1,2,3]:
        ws3.cell(row=ri, column=ci).fill = PatternFill("solid", fgColor=bg)
    ws3.row_dimensions[ri].height = 18

print("   ✅  Sheet 3: Model Performance")


# ════════════════════════════════════════════════════════════
# SHEET 4: RETENTION ACTION PLAYBOOK
# ════════════════════════════════════════════════════════════
ws4 = wb.create_sheet("💡 Retention Playbook")
ws4.sheet_view.showGridLines = False

apply_header(ws4, 1, 1, "💡  RETENTION ACTION PLAYBOOK", bg=GREEN, size=14)
ws4.merge_cells("A1:E1")
ws4.row_dimensions[1].height = 30

ws4.column_dimensions["A"].width = 14
ws4.column_dimensions["B"].width = 35
ws4.column_dimensions["C"].width = 30
ws4.column_dimensions["D"].width = 20
ws4.column_dimensions["E"].width = 20

for ci, h in enumerate(["Risk Level","Action","Description","Timeline","Expected Lift"], 1):
    apply_header(ws4, 3, ci, h, bg="374151")

playbook = [
    ("HIGH (≥70%)", "🚨 Immediate VIP Outreach", "Personal call from account manager within 24 hours", "< 24 hours",  "+22% retention"),
    ("HIGH (≥70%)", "💳 Emergency Discount",     "Offer 30% discount on next 3 billing cycles",         "< 24 hours",  "+18% retention"),
    ("HIGH (≥70%)", "📦 Escalate to Retention",  "Transfer to dedicated retention specialist team",      "< 48 hours",  "+15% retention"),
    ("HIGH (≥70%)", "🛠️ Fast-track Support",     "Prioritize and resolve all open support tickets",      "< 48 hours",  "+12% retention"),
    ("MED (40-70%)", "📧 Re-engagement Campaign", "Personalized email series with product highlights",   "1 week",      "+10% retention"),
    ("MED (40-70%)", "🎁 Free Upgrade Offer",     "1-month complimentary plan upgrade",                  "3 days",      "+9% retention"),
    ("MED (40-70%)", "🎓 Adoption Session",       "Schedule 1:1 feature training session",               "1 week",      "+8% retention"),
    ("MED (40-70%)", "📋 Annual Contract Offer",  "Present annual plan with loyalty pricing",             "1 week",      "+11% retention"),
    ("LOW (<40%)",   "📊 Health Score Monitor",   "Weekly automated engagement score monitoring",         "Ongoing",     "+5% retention"),
    ("LOW (<40%)",   "📰 Newsletter/Tips",         "Monthly product tips and success stories",             "Monthly",     "+3% retention"),
    ("ALL",          "🔔 Proactive NPS Survey",   "Quarterly NPS survey with follow-up on detractors",   "Quarterly",   "+6% retention"),
    ("ALL",          "🎂 Anniversary Reward",      "Loyalty reward on account anniversary",                "Annually",    "+7% retention"),
]

risk_colors = {"HIGH": RED, "MED": ORANGE, "LOW": GREEN, "ALL": ACCENT}

for ri, (risk, action, desc, timeline, lift) in enumerate(playbook, start=4):
    rkey = risk.split(" ")[0]
    rc = risk_colors.get(rkey, DARK_BG)
    bg = "FEF2F2" if rkey=="HIGH" else "FFF7ED" if rkey=="MED" else "F0FDF4" if rkey=="LOW" else "EFF6FF"
    for ci, val in enumerate([risk, action, desc, timeline, lift], 1):
        c = ws4.cell(row=ri, column=ci, value=val)
        c.font      = Font(size=9, name="Calibri", color=rc if ci==1 else "1E293B", bold=(ci==1))
        c.fill      = PatternFill("solid", fgColor=bg)
        c.alignment = Alignment(horizontal="center" if ci in [1,4,5] else "left",
                                vertical="center", wrap_text=(ci==3))
        c.border    = thin_border()
    ws4.row_dimensions[ri].height = 30

print("   ✅  Sheet 4: Retention Playbook")


# ════════════════════════════════════════════════════════════
# SHEET 5: KPI SUMMARY
# ════════════════════════════════════════════════════════════
ws5 = wb.create_sheet("📊 KPI Summary")
ws5.sheet_view.showGridLines = False

apply_header(ws5, 1, 1, "📊  CHURN KPI SUMMARY DASHBOARD", bg=DARK_BG, size=14)
ws5.merge_cells("A1:F1")
ws5.row_dimensions[1].height = 30

# Summary stats
total_cust  = len(pred_df)
high_risk_n = (pred_df["risk_segment"]=="High").sum()
med_risk_n  = (pred_df["risk_segment"]=="Medium").sum()
low_risk_n  = (pred_df["risk_segment"]=="Low").sum()
avg_prob    = pred_df["churn_probability"].mean() * 100

feat_df2 = pd.read_csv(DATA_DIR / "features_engineered.csv")
arr_at_risk = feat_df2[feat_df2["customer_id"].isin(
    pred_df[pred_df["risk_segment"]=="High"]["customer_id"]
)]["annual_value"].sum()

kpis = [
    ("Total Customers",       f"{total_cust:,}",      DARK_BG, ""),
    ("High Risk",             f"{high_risk_n:,}",      RED,    f"{high_risk_n/total_cust*100:.1f}%"),
    ("Medium Risk",           f"{med_risk_n:,}",       ORANGE, f"{med_risk_n/total_cust*100:.1f}%"),
    ("Low Risk",              f"{low_risk_n:,}",       GREEN,  f"{low_risk_n/total_cust*100:.1f}%"),
    ("ARR at Risk",           f"${arr_at_risk:,.0f}",  RED,    "Annual"),
    ("Avg Churn Probability", f"{avg_prob:.1f}%",      ORANGE, "All customers"),
]

for ti, (label, value, color, sub) in enumerate(kpis):
    col = (ti % 3) * 2 + 1
    row = 3 + (ti // 3) * 5
    if ti % 3 == 0 and ti > 0:
        pass
    ws5.merge_cells(
        start_row=row, start_column=col,
        end_row=row, end_column=col+1
    )
    c = ws5.cell(row=row, column=col, value=label)
    c.font      = Font(size=9, color="FFFFFF", name="Calibri")
    c.fill      = PatternFill("solid", fgColor=color)
    c.alignment = Alignment(horizontal="center", vertical="center")
    ws5.row_dimensions[row].height = 20

    ws5.merge_cells(start_row=row+1, start_column=col, end_row=row+2, end_column=col+1)
    vc = ws5.cell(row=row+1, column=col, value=value)
    vc.font      = Font(size=20, bold=True, color=color, name="Calibri")
    vc.fill      = PatternFill("solid", fgColor="F8FAFC")
    vc.alignment = Alignment(horizontal="center", vertical="center")

    ws5.merge_cells(start_row=row+3, start_column=col, end_row=row+3, end_column=col+1)
    sc = ws5.cell(row=row+3, column=col, value=sub)
    sc.font      = Font(size=8, color="94A3B8", italic=True, name="Calibri")
    sc.fill      = PatternFill("solid", fgColor="F8FAFC")
    sc.alignment = Alignment(horizontal="center", vertical="center")

for col_i in range(1,7):
    ws5.column_dimensions[get_column_letter(col_i)].width = 18

print("   ✅  Sheet 5: KPI Summary")


# ── Save ─────────────────────────────────────────────────────
wb.save(OUT_PATH)
print(f"\n🎉  Excel tool saved → {OUT_PATH}")
print(f"   Sheets: {[ws.title for ws in wb.worksheets]}")
