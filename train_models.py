#!/usr/bin/env python3
"""
Train ML Models from Maternal Health Data
Generates real trained models based on your MotherScispace.csv dataset
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'Data', 'DataMother1257.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

print("\n" + "="*80)
print("🤖 MATERNAL HEALTH ML MODEL TRAINER")
print("="*80 + "\n")

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================
print("📊 STEP 1: Loading Data")
print("-" * 80)

try:
    df = pd.read_csv(DATA_PATH)
    print(f"✓ Loaded: {DATA_PATH}")
    print(f"  • Records: {df.shape[0]}")
    print(f"  • Features: {df.shape[1]}")
except Exception as e:
    print(f"✗ Error loading data: {e}")
    sys.exit(1)

# ============================================================================
# STEP 2: DATA PREPARATION
# ============================================================================
print("\n📋 STEP 2: Preparing Data")
print("-" * 80)

# Define features (clinical parameters)
feature_columns = [
    'age', 'bmi', 'bp_high', 'bp_low', 'gestational_week', 
    'nutrition_score', 'antenatal_visits', 'diabetes', 
    'hypertension', 'previous_loss', 'weight_gain'
]

# Target columns
risk_target = 'risk_percentage'
abortion_target = 'abortion_prediction'
mortality_target = 'maternal_mortality_prediction'

# Check if features exist
available_features = [f for f in feature_columns if f in df.columns]
print(f"✓ Available features: {len(available_features)}/{len(feature_columns)}")
print(f"  • Using: {available_features}")

# Check targets
targets_available = {
    'risk': risk_target in df.columns,
    'abortion': abortion_target in df.columns,
    'mortality': mortality_target in df.columns
}
print(f"✓ Targets available:")
for name, available in targets_available.items():
    status = "✓" if available else "✗"
    print(f"  {status} {name}: {['risk_percentage', 'abortion_prediction', 'maternal_mortality_prediction'][list(targets_available.keys()).index(name)]}")

# Handle missing values
df_clean = df[available_features + [risk_target, abortion_target, mortality_target]].dropna()
print(f"✓ Cleaned data: {len(df_clean)} records (removed {len(df) - len(df_clean)} NaN rows)")

# Prepare features and targets
X = df_clean[available_features]
y_risk = df_clean[risk_target]
y_abortion = df_clean[abortion_target]
y_mortality = df_clean[mortality_target]

print(f"\n✓ Feature matrix shape: {X.shape}")
print(f"✓ Risk target - Min: {y_risk.min():.2f}%, Max: {y_risk.max():.2f}%, Mean: {y_risk.mean():.2f}%")
print(f"✓ Abortion target - Class 0: {(y_abortion==0).sum()}, Class 1: {(y_abortion==1).sum()}")
print(f"✓ Mortality target - Class 0: {(y_mortality==0).sum()}, Class 1: {(y_mortality==1).sum()}")

# ============================================================================
# STEP 3: TRAIN TEST SPLIT
# ============================================================================
print("\n🔀 STEP 3: Splitting Data")
print("-" * 80)

X_train, X_test, y_risk_train, y_risk_test, y_abort_train, y_abort_test, y_mort_train, y_mort_test = \
    train_test_split(
        X, y_risk, y_abortion, y_mortality,
        test_size=0.2,
        random_state=42,
        stratify=y_abortion
    )

print(f"✓ Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"✓ Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")

# ============================================================================
# STEP 4: FEATURE SCALING
# ============================================================================
print("\n⚙️  STEP 4: Feature Scaling")
print("-" * 80)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✓ StandardScaler fitted and applied")
print(f"  • Mean (scaled training): {X_train_scaled.mean(axis=0).mean():.6f}")
print(f"  • Std (scaled training): {X_train_scaled.std(axis=0).mean():.6f}")

# Save scaler
scaler_path = os.path.join(MODELS_DIR, 'feature_scaler.joblib')
joblib.dump(scaler, scaler_path)
print(f"✓ Scaler saved: {scaler_path}")

# ============================================================================
# STEP 5: TRAIN MODELS
# ============================================================================
print("\n🚀 STEP 5: Training Models")
print("-" * 80)

# Model 1: Risk Percentage (Regression)
print("\n  1️⃣  Training Risk Regression Model...")
risk_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
risk_model.fit(X_train_scaled, y_risk_train)

# Predictions and metrics
y_risk_pred_train = risk_model.predict(X_train_scaled)
y_risk_pred_test = risk_model.predict(X_test_scaled)

risk_train_r2 = risk_model.score(X_train_scaled, y_risk_train)
risk_test_r2 = risk_model.score(X_test_scaled, y_risk_test)
risk_mae = np.mean(np.abs(y_risk_pred_test - y_risk_test))
risk_rmse = np.sqrt(np.mean((y_risk_pred_test - y_risk_test)**2))

print(f"    ✓ R² Score (Train): {risk_train_r2:.4f}")
print(f"    ✓ R² Score (Test): {risk_test_r2:.4f}")
print(f"    ✓ MAE (Test): {risk_mae:.2f}%")
print(f"    ✓ RMSE (Test): {risk_rmse:.2f}%")

# Model 2: Abortion Risk (Classification)
print("\n  2️⃣  Training Abortion Risk Classification Model...")
abortion_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)
abortion_model.fit(X_train_scaled, y_abort_train)

# Predictions and metrics
y_abort_pred_train = abortion_model.predict(X_train_scaled)
y_abort_pred_test = abortion_model.predict(X_test_scaled)
y_abort_proba_test = abortion_model.predict_proba(X_test_scaled)[:, 1]

abort_train_acc = accuracy_score(y_abort_train, y_abort_pred_train)
abort_test_acc = accuracy_score(y_abort_test, y_abort_pred_test)
abort_auc = roc_auc_score(y_abort_test, y_abort_proba_test)

print(f"    ✓ Accuracy (Train): {abort_train_acc:.4f} ({abort_train_acc*100:.2f}%)")
print(f"    ✓ Accuracy (Test): {abort_test_acc:.4f} ({abort_test_acc*100:.2f}%)")
print(f"    ✓ AUC-ROC Score: {abort_auc:.4f}")

# Model 3: Mortality Risk (Classification)
print("\n  3️⃣  Training Mortality Risk Classification Model...")
mortality_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)
mortality_model.fit(X_train_scaled, y_mort_train)

# Predictions and metrics
y_mort_pred_train = mortality_model.predict(X_train_scaled)
y_mort_pred_test = mortality_model.predict(X_test_scaled)
y_mort_proba_test = mortality_model.predict_proba(X_test_scaled)[:, 1]

mort_train_acc = accuracy_score(y_mort_train, y_mort_pred_train)
mort_test_acc = accuracy_score(y_mort_test, y_mort_pred_test)
mort_auc = roc_auc_score(y_mort_test, y_mort_proba_test)

print(f"    ✓ Accuracy (Train): {mort_train_acc:.4f} ({mort_train_acc*100:.2f}%)")
print(f"    ✓ Accuracy (Test): {mort_test_acc:.4f} ({mort_test_acc*100:.2f}%)")
print(f"    ✓ AUC-ROC Score: {mort_auc:.4f}")

# ============================================================================
# STEP 6: FEATURE IMPORTANCE
# ============================================================================
print("\n📊 STEP 6: Feature Importance Analysis")
print("-" * 80)

# Get feature importance from all models
risk_importance = pd.DataFrame({
    'feature': available_features,
    'importance': risk_model.feature_importances_
}).sort_values('importance', ascending=False)

abortion_importance = pd.DataFrame({
    'feature': available_features,
    'importance': abortion_model.feature_importances_
}).sort_values('importance', ascending=False)

mortality_importance = pd.DataFrame({
    'feature': available_features,
    'importance': mortality_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n  Risk Model - Top Features:")
for idx, row in risk_importance.head(5).iterrows():
    print(f"    {row['feature']:20s} → {row['importance']:.4f}")

print("\n  Abortion Model - Top Features:")
for idx, row in abortion_importance.head(5).iterrows():
    print(f"    {row['feature']:20s} → {row['importance']:.4f}")

print("\n  Mortality Model - Top Features:")
for idx, row in mortality_importance.head(5).iterrows():
    print(f"    {row['feature']:20s} → {row['importance']:.4f}")

# ============================================================================
# STEP 7: SAVE MODELS
# ============================================================================
print("\n💾 STEP 7: Saving Models")
print("-" * 80)

# Save individual models
risk_model_path = os.path.join(MODELS_DIR, 'risk_model.joblib')
abortion_model_path = os.path.join(MODELS_DIR, 'abortion_model.joblib')
mortality_model_path = os.path.join(MODELS_DIR, 'mortality_model.joblib')
features_path = os.path.join(MODELS_DIR, 'feature_columns.joblib')

joblib.dump(risk_model, risk_model_path)
joblib.dump(abortion_model, abortion_model_path)
joblib.dump(mortality_model, mortality_model_path)
joblib.dump(available_features, features_path)

print(f"✓ Risk Model: {risk_model_path}")
print(f"✓ Abortion Model: {abortion_model_path}")
print(f"✓ Mortality Model: {mortality_model_path}")
print(f"✓ Feature Columns: {features_path}")
print(f"✓ Feature Scaler: {scaler_path}")

# ============================================================================
# STEP 8: GENERATE REPORT
# ============================================================================
print("\n📄 STEP 8: Generating Report")
print("-" * 80)

report = f"""
MATERNAL HEALTH PREDICTION SYSTEM - MODEL TRAINING REPORT
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

================================================================================
DATA SUMMARY
================================================================================
Total Records: {len(df)}
Training Records: {len(X_train)} ({len(X_train)/len(df)*100:.1f}%)
Test Records: {len(X_test)} ({len(X_test)/len(df)*100:.1f}%)

Features Used: {len(available_features)}
{', '.join(available_features)}

================================================================================
MODEL 1: RISK ASSESSMENT (REGRESSION)
================================================================================
Target: Risk Percentage (0-100%)
Algorithm: Random Forest Regressor (100 trees, max_depth=15)

Training Performance:
  • R² Score: {risk_train_r2:.4f}
  • Mean Absolute Error: N/A (training)

Test Performance:
  • R² Score: {risk_test_r2:.4f}
  • Mean Absolute Error: {risk_mae:.2f}%
  • Root Mean Square Error: {risk_rmse:.2f}%

Top 5 Important Features:
{risk_importance.head(5).to_string(index=False)}

================================================================================
MODEL 2: ABORTION RISK PREDICTION (CLASSIFICATION)
================================================================================
Target: Abortion Risk (0=No Risk, 1=At Risk)
Algorithm: Random Forest Classifier (100 trees, max_depth=15, balanced)

Training Performance:
  • Accuracy: {abort_train_acc:.4f} ({abort_train_acc*100:.2f}%)

Test Performance:
  • Accuracy: {abort_test_acc:.4f} ({abort_test_acc*100:.2f}%)
  • AUC-ROC Score: {abort_auc:.4f}

Classification Report:
{classification_report(y_abort_test, y_abort_pred_test)}

Top 5 Important Features:
{abortion_importance.head(5).to_string(index=False)}

================================================================================
MODEL 3: MATERNAL MORTALITY RISK PREDICTION (CLASSIFICATION)
================================================================================
Target: Mortality Risk (0=No Risk, 1=At Risk)
Algorithm: Random Forest Classifier (100 trees, max_depth=15, balanced)

Training Performance:
  • Accuracy: {mort_train_acc:.4f} ({mort_train_acc*100:.2f}%)

Test Performance:
  • Accuracy: {mort_test_acc:.4f} ({mort_test_acc*100:.2f}%)
  • AUC-ROC Score: {mort_auc:.4f}

Classification Report:
{classification_report(y_mort_test, y_mort_pred_test)}

Top 5 Important Features:
{mortality_importance.head(5).to_string(index=False)}

================================================================================
SAVED ARTIFACTS
================================================================================
Models Directory: {MODELS_DIR}
  ✓ risk_model.joblib
  ✓ abortion_model.joblib
  ✓ mortality_model.joblib
  ✓ feature_scaler.joblib
  ✓ feature_columns.joblib

================================================================================
NEXT STEPS
================================================================================
1. Restart the Flask app - it will now use your trained models
2. Test predictions with your data
3. Monitor model performance in production
4. Retrain monthly with new data for continuous improvement

================================================================================
"""

report_path = os.path.join(MODELS_DIR, 'training_report.txt')
with open(report_path, 'w') as f:
    f.write(report)

print(report)
print(f"\n✓ Report saved: {report_path}")

# ============================================================================
# COMPLETION
# ============================================================================
print("\n" + "="*80)
print("✅ MODEL TRAINING COMPLETE!")
print("="*80)

print("\n🎯 Summary:")
print(f"  • Risk Model Accuracy: {risk_test_r2:.2%}")
print(f"  • Abortion Model Accuracy: {abort_test_acc:.2%}")
print(f"  • Mortality Model Accuracy: {mort_test_acc:.2%}")

print("\n📂 Models saved in:")
print(f"  {MODELS_DIR}")

print("\n🚀 Next: Restart your Flask server to use the new models!")
print("   The app will automatically load these trained models.")

print("\n" + "="*80 + "\n")
