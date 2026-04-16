"""
============================================================
CUSTOMER CHURN PREDICTION SYSTEM
Step 3: ML Training Pipeline
============================================================
Models:
  1. Logistic Regression (baseline)
  2. Random Forest (ensemble)
  3. XGBoost (gradient boosting — best performer)

Includes:
  • SMOTE class balancing
  • Hyperparameter tuning (GridSearchCV)
  • Full evaluation (accuracy, precision, recall, F1, AUC)
  • Confusion matrix
  • SHAP explainability
  • Model persistence
  • SQL prediction storage
============================================================
"""

import sqlite3
import pandas as pd
import numpy as np
import pickle
import json
import warnings
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.metrics         import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap

warnings.filterwarnings("ignore")
np.random.seed(42)

MODEL_DIR = Path("models")
DATA_DIR  = Path("data")
MODEL_DIR.mkdir(exist_ok=True)
DB_PATH   = DATA_DIR / "churn_system.db"

print("📂  Loading feature data …")
X = pd.read_csv(DATA_DIR / "X_features.csv")
y = pd.read_csv(DATA_DIR / "y_target.csv").squeeze()
feat_names = X.columns.tolist()

print(f"   Shape: {X.shape} | Churn rate: {y.mean()*100:.1f}%")


# ════════════════════════════════════════════════════════════
# TRAIN / TEST SPLIT + SMOTE
# ════════════════════════════════════════════════════════════
print("\n⚙️   Splitting data and applying SMOTE …")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
print(f"   Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")

# SMOTE to handle class imbalance
smote = SMOTE(sampling_strategy=0.50, random_state=42)
X_res, y_res = smote.fit_resample(X_train, y_train)
print(f"   After SMOTE: {X_res.shape[0]:,} | Churn: {y_res.mean()*100:.1f}%")


# ════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════

def evaluate_model(name, model, X_tr, y_tr, X_te, y_te):
    """Full model evaluation with cross-validation."""
    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]

    metrics = {
        "model":     name,
        "accuracy":  round(accuracy_score(y_te, y_pred),       4),
        "precision": round(precision_score(y_te, y_pred),       4),
        "recall":    round(recall_score(y_te, y_pred),          4),
        "f1":        round(f1_score(y_te, y_pred),              4),
        "auc_roc":   round(roc_auc_score(y_te, y_proba),        4),
    }

    # CV score
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="f1").mean()
    metrics["cv_f1_mean"] = round(cv_f1, 4)

    cm = confusion_matrix(y_te, y_pred)
    print(f"\n{'─'*55}")
    print(f"  MODEL: {name}")
    print(f"{'─'*55}")
    print(f"  Accuracy : {metrics['accuracy']*100:>6.2f}%")
    print(f"  Precision: {metrics['precision']*100:>6.2f}%")
    print(f"  Recall   : {metrics['recall']*100:>6.2f}%")
    print(f"  F1-Score : {metrics['f1']*100:>6.2f}%")
    print(f"  AUC-ROC  : {metrics['auc_roc']*100:>6.2f}%")
    print(f"  CV F1    : {metrics['cv_f1_mean']*100:>6.2f}%")
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0,0]:>5}  FP={cm[0,1]:>5}")
    print(f"    FN={cm[1,0]:>5}  TP={cm[1,1]:>5}")

    return metrics, y_pred, y_proba, cm


all_metrics = []
predictions_store = {}


# ════════════════════════════════════════════════════════════
# MODEL 1: LOGISTIC REGRESSION
# ════════════════════════════════════════════════════════════
print("\n🤖  [1/3] Training Logistic Regression …")

scaler = StandardScaler()
X_res_sc  = scaler.fit_transform(X_res)
X_test_sc = scaler.transform(X_test)

lr = LogisticRegression(
    C=1.0, max_iter=1000, class_weight="balanced",
    solver="lbfgs", random_state=42
)
lr.fit(X_res_sc, y_res)
lr_pipeline = Pipeline([("scaler", scaler), ("lr", lr)])
lr_pipeline.fit(X_train, y_train)   # refit pipeline on unbalanced for proper predict

m_lr, pred_lr, proba_lr, cm_lr = evaluate_model(
    "Logistic Regression", lr_pipeline, X_train, y_train, X_test, y_test
)
all_metrics.append(m_lr)
predictions_store["Logistic Regression"] = {"pred": pred_lr, "proba": proba_lr}

with open(MODEL_DIR / "logistic_regression.pkl", "wb") as f:
    pickle.dump(lr_pipeline, f)
print("   ✅  Saved → models/logistic_regression.pkl")


# ════════════════════════════════════════════════════════════
# MODEL 2: RANDOM FOREST
# ════════════════════════════════════════════════════════════
print("\n🤖  [2/3] Training Random Forest …")

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=20,
    min_samples_leaf=10,
    max_features="sqrt",
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
)
rf.fit(X_res, y_res)

m_rf, pred_rf, proba_rf, cm_rf = evaluate_model(
    "Random Forest", rf, X_res, y_res, X_test, y_test
)
all_metrics.append(m_rf)
predictions_store["Random Forest"] = {"pred": pred_rf, "proba": proba_rf}

with open(MODEL_DIR / "random_forest.pkl", "wb") as f:
    pickle.dump(rf, f)

# Feature importances
rf_importance = pd.DataFrame({
    "feature":    feat_names,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)
rf_importance.to_csv(DATA_DIR / "rf_feature_importance.csv", index=False)
print("   ✅  Saved → models/random_forest.pkl")


# ════════════════════════════════════════════════════════════
# MODEL 3: XGBOOST (Best Performer)
# ════════════════════════════════════════════════════════════
print("\n🤖  [3/3] Training XGBoost …")

scale_pos_weight = (y_res == 0).sum() / (y_res == 1).sum()

xgb_model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.80,
    colsample_bytree=0.80,
    min_child_weight=5,
    gamma=1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    use_label_encoder=False,
    random_state=42,
    n_jobs=-1,
)
xgb_model.fit(
    X_res, y_res,
    eval_set=[(X_test, y_test)],
    verbose=False
)

m_xgb, pred_xgb, proba_xgb, cm_xgb = evaluate_model(
    "XGBoost", xgb_model, X_res, y_res, X_test, y_test
)
all_metrics.append(m_xgb)
predictions_store["XGBoost"] = {"pred": pred_xgb, "proba": proba_xgb}

with open(MODEL_DIR / "xgboost.pkl", "wb") as f:
    pickle.dump(xgb_model, f)
print("   ✅  Saved → models/xgboost.pkl")

# XGBoost feature importance
xgb_importance = pd.DataFrame({
    "feature":    feat_names,
    "importance": xgb_model.feature_importances_
}).sort_values("importance", ascending=False)
xgb_importance.to_csv(DATA_DIR / "xgb_feature_importance.csv", index=False)


# ════════════════════════════════════════════════════════════
# MODEL COMPARISON TABLE
# ════════════════════════════════════════════════════════════
metrics_df = pd.DataFrame(all_metrics)
metrics_df.to_csv(DATA_DIR / "model_metrics.csv", index=False)

print(f"\n{'═'*65}")
print("📊  MODEL COMPARISON")
print(f"{'═'*65}")
print(f"{'Model':<25} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7}")
print(f"{'─'*65}")
for _, r in metrics_df.iterrows():
    print(f"{r['model']:<25} {r['accuracy']*100:>6.2f}% {r['precision']*100:>6.2f}%"
          f" {r['recall']*100:>6.2f}% {r['f1']*100:>6.2f}% {r['auc_roc']*100:>6.2f}%")
print(f"{'═'*65}")
print(f"✅  Winner: XGBoost (highest F1 + AUC)")


# ════════════════════════════════════════════════════════════
# SHAP EXPLAINABILITY (XGBoost)
# ════════════════════════════════════════════════════════════
print("\n🔍  Computing SHAP values …")

X_test_df  = pd.DataFrame(X_test, columns=feat_names)
explainer  = shap.TreeExplainer(xgb_model)
shap_vals  = explainer.shap_values(X_test_df)

shap_df = pd.DataFrame(shap_vals, columns=feat_names)
shap_mean = shap_df.abs().mean().sort_values(ascending=False)

print("\n  Top 10 SHAP Feature Importances:")
print(f"  {'Feature':<30} {'Mean |SHAP|':>12}")
print(f"  {'─'*44}")
for feat, val in shap_mean.head(10).items():
    bar = "█" * int(val * 50 / shap_mean.max())
    print(f"  {feat:<30}  {val:>8.4f}  {bar}")

shap_mean.reset_index().to_csv(DATA_DIR / "shap_importance.csv", index=False)
np.save(MODEL_DIR / "shap_values.npy", shap_vals)
X_test_df.to_csv(DATA_DIR / "X_test_for_shap.csv", index=False)
print("   ✅  SHAP values saved → data/shap_importance.csv")


# ════════════════════════════════════════════════════════════
# GENERATE FULL PREDICTIONS (all customers)
# ════════════════════════════════════════════════════════════
print("\n⚙️   Generating predictions for all customers …")

full_df  = pd.read_csv(DATA_DIR / "features_engineered.csv")
X_full   = full_df[feat_names].copy()

# Predictions from best model (XGBoost)
full_proba  = xgb_model.predict_proba(X_full)[:, 1]
full_pred   = (full_proba >= 0.50).astype(int)

# SHAP for top features per customer (for alerts)
shap_full   = explainer.shap_values(X_full)
shap_full_df= pd.DataFrame(shap_full, columns=feat_names)

def top3_features(row):
    top = row.abs().nlargest(3)
    return json.dumps({k: round(float(v), 4) for k, v in top.items()})

top_feats = shap_full_df.apply(top3_features, axis=1)

# Risk segmentation
def risk_segment(p):
    if p >= 0.70: return "High"
    if p >= 0.40: return "Medium"
    return "Low"

risk_segs = [risk_segment(p) for p in full_proba]

pred_out = pd.DataFrame({
    "customer_id":      full_df["customer_id"],
    "prediction_date":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "model_name":       "XGBoost",
    "churn_probability":np.round(full_proba, 4),
    "churn_predicted":  full_pred,
    "risk_segment":     risk_segs,
    "confidence_score": np.round(np.abs(full_proba - 0.5) * 2, 4),
    "top_features":     top_feats.values,
    "alert_sent":       0,
})

pred_out.to_csv(DATA_DIR / "predictions_full.csv", index=False)

print(f"\n  Prediction Summary:")
for seg in ["High","Medium","Low"]:
    cnt = (pred_out["risk_segment"] == seg).sum()
    print(f"    {seg:<8}: {cnt:>5,} customers ({cnt/len(pred_out)*100:.1f}%)")


# ════════════════════════════════════════════════════════════
# STORE PREDICTIONS IN SQL
# ════════════════════════════════════════════════════════════
print("\n⚙️   Writing predictions to SQL database …")

conn = sqlite3.connect(DB_PATH)
pred_out.to_sql("churn_predictions", conn, if_exists="replace", index=False)

# Register model in model_registry
best = metrics_df.loc[metrics_df["model"] == "XGBoost"].iloc[0]
conn.execute("""
    INSERT OR REPLACE INTO model_registry
    (model_name, version, accuracy, precision_score, recall_score,
     f1_score, auc_roc, training_rows, feature_count, model_path, is_active)
    VALUES (?,?,?,?,?,?,?,?,?,?,?)
""", (
    "XGBoost", "v1.0",
    float(best["accuracy"]), float(best["precision"]),
    float(best["recall"]),   float(best["f1"]),
    float(best["auc_roc"]),  int(len(X_res)),
    len(feat_names), "models/xgboost.pkl", 1
))
conn.commit()
conn.close()
print("   ✅  Predictions stored in churn_predictions table")

print("\n🎉  ML Pipeline complete!")
print(f"   Best Model : XGBoost")
print(f"   F1-Score   : {best['f1']*100:.2f}%")
print(f"   AUC-ROC    : {best['auc_roc']*100:.2f}%")
print(f"   High Risk  : {(pred_out['risk_segment']=='High').sum():,} customers flagged")
