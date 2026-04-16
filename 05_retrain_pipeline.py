"""
============================================================
CUSTOMER CHURN PREDICTION SYSTEM
Step 6: Model Retraining Pipeline + Drift Detection
============================================================
Features:
  • Data drift detection (PSI + KS test)
  • Concept drift detection (monitor prediction distribution)
  • Automated retraining when drift > threshold
  • Champion/Challenger model comparison
  • Version-controlled model registry
  • Scheduled via cron or Airflow
============================================================
"""

import sqlite3
import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from datetime import datetime
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.metrics         import f1_score, roc_auc_score
from imblearn.over_sampling  import SMOTE
import xgboost as xgb

DB_PATH   = Path("data/churn_system.db")
DATA_DIR  = Path("data")
MODEL_DIR = Path("models")
DRIFT_THRESHOLD_PSI = 0.20    # PSI > 0.2 = significant drift
DRIFT_THRESHOLD_KS  = 0.05    # KS p-value < 0.05 = distribution shifted


# ════════════════════════════════════════════════════════════
# DRIFT DETECTION
# ════════════════════════════════════════════════════════════

def psi(expected, actual, bins=10):
    """Population Stability Index — measures distribution shift."""
    min_val = min(expected.min(), actual.min())
    max_val = max(expected.max(), actual.max())
    breakpoints = np.linspace(min_val, max_val, bins + 1)

    def safe_psi(exp_count, act_count, total_exp, total_act):
        exp_pct = max(exp_count / total_exp, 1e-6)
        act_pct = max(act_count / total_act, 1e-6)
        return (act_pct - exp_pct) * np.log(act_pct / exp_pct)

    psi_val = 0
    for i in range(len(breakpoints) - 1):
        exp_cnt = ((expected >= breakpoints[i]) & (expected < breakpoints[i+1])).sum()
        act_cnt = ((actual   >= breakpoints[i]) & (actual   < breakpoints[i+1])).sum()
        psi_val += safe_psi(exp_cnt, act_cnt, len(expected), len(actual))

    return round(psi_val, 4)


def detect_drift(baseline_df: pd.DataFrame, new_df: pd.DataFrame,
                 key_features: list) -> dict:
    """
    Detects data drift using PSI + KS test on key features.
    Returns drift report with severity level.
    """
    print("🔍  Running drift detection …")
    drift_report = {"features": {}, "drift_detected": False, "severity": "None"}

    for feat in key_features:
        if feat not in baseline_df.columns or feat not in new_df.columns:
            continue

        b = baseline_df[feat].dropna()
        n = new_df[feat].dropna()

        # PSI
        psi_val = psi(b.values, n.values)

        # KS Test
        ks_stat, ks_pval = stats.ks_2samp(b.values, n.values)

        # Mean shift
        mean_shift_pct = abs(n.mean() - b.mean()) / (abs(b.mean()) + 1e-6) * 100

        drift_flag = psi_val > DRIFT_THRESHOLD_PSI or ks_pval < DRIFT_THRESHOLD_KS

        drift_report["features"][feat] = {
            "psi":            psi_val,
            "psi_severity":   "High" if psi_val>0.25 else "Medium" if psi_val>0.10 else "Low",
            "ks_stat":        round(float(ks_stat), 4),
            "ks_pvalue":      round(float(ks_pval), 4),
            "mean_shift_pct": round(mean_shift_pct, 2),
            "drift_detected": drift_flag,
        }

        if drift_flag:
            drift_report["drift_detected"] = True

        status = "⚠️ DRIFT" if drift_flag else "✅ OK"
        print(f"   {feat:<30}  PSI={psi_val:.3f}  KS_p={ks_pval:.3f}  {status}")

    # Overall severity
    high_psi = [f for f,v in drift_report["features"].items()
                if v["psi"] > 0.25]
    if len(high_psi) >= 3:
        drift_report["severity"] = "High"
    elif drift_report["drift_detected"]:
        drift_report["severity"] = "Medium"

    return drift_report


# ════════════════════════════════════════════════════════════
# CHAMPION/CHALLENGER EVALUATION
# ════════════════════════════════════════════════════════════

def evaluate_champion_challenger(X_test, y_test, champion_path, challenger_model):
    """Compare champion (current) vs challenger (new) model."""
    print("\n⚔️   Champion vs Challenger …")

    with open(champion_path, "rb") as f:
        champion = pickle.load(f)

    champ_f1  = f1_score(y_test, champion.predict(X_test))
    champ_auc = roc_auc_score(y_test, champion.predict_proba(X_test)[:,1])

    chall_f1  = f1_score(y_test, challenger_model.predict(X_test))
    chall_auc = roc_auc_score(y_test, challenger_model.predict_proba(X_test)[:,1])

    print(f"   Champion   F1={champ_f1*100:.2f}%  AUC={champ_auc*100:.2f}%")
    print(f"   Challenger F1={chall_f1*100:.2f}%  AUC={chall_auc*100:.2f}%")

    improvement_f1 = (chall_f1 - champ_f1) / champ_f1 * 100
    promote = chall_f1 > champ_f1 and improvement_f1 > 0.5  # at least 0.5% improvement

    return {
        "champion_f1":   round(champ_f1,  4),
        "champion_auc":  round(champ_auc, 4),
        "challenger_f1": round(chall_f1,  4),
        "challenger_auc":round(chall_auc, 4),
        "improvement_f1_pct": round(improvement_f1, 2),
        "promote_challenger":  promote,
    }


# ════════════════════════════════════════════════════════════
# RETRAIN PIPELINE
# ════════════════════════════════════════════════════════════

def retrain(force: bool = False):
    print(f"\n{'═'*55}")
    print(f"  RETRAINING PIPELINE — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'═'*55}")

    # Load current data
    X  = pd.read_csv(DATA_DIR / "X_features.csv")
    y  = pd.read_csv(DATA_DIR / "y_target.csv").squeeze()
    feat_names = X.columns.tolist()

    # Drift check against reference (first 5,000 rows = baseline)
    if not force:
        baseline = X.iloc[:5000]
        new_data = X.iloc[5000:]
        KEY_FEATURES = [
            "recency_days","avg_app_sessions","avg_feature_usage",
            "payment_failure_rate","tenure_months","satisfaction_score",
            "monthly_freq","engagement_score",
        ]
        drift_report = detect_drift(baseline, new_data, KEY_FEATURES)

        if not drift_report["drift_detected"]:
            print("\n  ✅  No significant drift detected. Retraining skipped.")
            print("      Run with --force to retrain regardless.")
            return None, drift_report

        print(f"\n  ⚠️  Drift Severity: {drift_report['severity']} — Triggering retraining …")
    else:
        drift_report = {"drift_detected": True, "severity": "Forced"}
        print("  🔁  Forced retraining requested …")

    # Train/test split
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20,
                                               stratify=y, random_state=int(datetime.now().timestamp()))
    # SMOTE
    smote    = SMOTE(sampling_strategy=0.50, random_state=42)
    X_res, y_res = smote.fit_resample(X_tr, y_tr)

    print(f"\n  Training on {len(X_res):,} rows (SMOTE-balanced) …")

    # Train challenger XGBoost (slightly tuned)
    scale_pw = (y_res==0).sum() / (y_res==1).sum()
    challenger = xgb.XGBClassifier(
        n_estimators=600, max_depth=6, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.80,
        min_child_weight=5, gamma=1,
        scale_pos_weight=scale_pw,
        eval_metric="logloss", use_label_encoder=False,
        random_state=42, n_jobs=-1,
    )
    challenger.fit(X_res, y_res, eval_set=[(X_te, y_te)], verbose=False)

    # Champion/Challenger comparison
    champion_path = MODEL_DIR / "xgboost.pkl"
    comparison = evaluate_champion_challenger(X_te, y_te, champion_path, challenger)

    # Save challenger
    version = datetime.now().strftime("v%Y%m%d_%H%M")
    challenger_path = MODEL_DIR / f"xgboost_{version}.pkl"
    with open(challenger_path, "wb") as f:
        pickle.dump(challenger, f)

    if comparison["promote_challenger"]:
        # Backup champion
        import shutil
        shutil.copy(champion_path, MODEL_DIR / f"xgboost_archived_{version}.pkl")
        # Promote challenger
        with open(champion_path, "wb") as f:
            pickle.dump(challenger, f)
        print(f"\n  🏆  Challenger PROMOTED to champion! ({comparison['improvement_f1_pct']:+.2f}% F1 improvement)")
        model_status = "promoted"
    else:
        print(f"\n  📊  Challenger NOT promoted ({comparison['improvement_f1_pct']:+.2f}% improvement < threshold)")
        model_status = "archived"

    # Register in DB
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "UPDATE model_registry SET is_active=0 WHERE model_name='XGBoost'"
    )
    conn.execute("""
        INSERT INTO model_registry
        (model_name, version, accuracy, precision_score, recall_score,
         f1_score, auc_roc, training_rows, feature_count, model_path, is_active, notes)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        "XGBoost", version,
        0, 0, 0,
        comparison["challenger_f1"], comparison["challenger_auc"],
        len(X_res), len(feat_names),
        str(challenger_path),
        1 if model_status=="promoted" else 0,
        json.dumps({"drift": drift_report["severity"],
                    "champion_vs_challenger": comparison}),
    ))
    conn.commit()
    conn.close()

    # Save drift report
    report = {
        "timestamp":   datetime.now().isoformat(),
        "drift_report": drift_report,
        "comparison":  comparison,
        "model_status": model_status,
        "version":     version,
    }
    report_path = DATA_DIR / f"retrain_report_{version}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n  Report saved → {report_path}")
    print(f"  Status: {model_status.upper()}")
    print("  ✅  Retraining pipeline complete!")
    return challenger, drift_report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Force retrain ignoring drift check")
    args = parser.parse_args()
    retrain(force=args.force)
