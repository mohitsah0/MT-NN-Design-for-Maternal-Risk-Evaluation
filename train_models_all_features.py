#!/usr/bin/env python3
"""
Train backend models using all relevant collected features.

Excluded columns:
- Administrative/date/identity fields: phc name, lmp, id, Sno, mid,
  name, photo, husband name, address, mobile, upload_file, upload_image
- Targets/derived targets: risk_percentage, abortion_prediction,
  maternal_mortality_prediction, risk_category
- Outcome-like leakage fields: aborted, mother_alive_dead

Outputs are saved to:
- models/*.joblib for the Flask backend
- Output_Analysis/all_relevant_* for PPT/reporting
"""

from __future__ import annotations

import os
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "DataMother1257.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "Output_Analysis"
MODELS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET_COLUMNS = [
    "risk_percentage",
    "abortion_prediction",
    "maternal_mortality_prediction",
]

EXCLUDE_COLUMNS = {
    "phc name",
    "lmp",
    "id",
    "Sno",
    "mid",
    "name",
    "photo",
    "husband name",
    "address",
    "mobile",
    "upload_file",
    "upload_image",
    "risk_percentage",
    "abortion_prediction",
    "maternal_mortality_prediction",
    "risk_category",
    "aborted",
    "mother_alive_dead",
}


def load_and_prepare_features() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, dict]:
    df = pd.read_csv(DATA_PATH)
    missing_targets = [col for col in TARGET_COLUMNS if col not in df.columns]
    if missing_targets:
        raise ValueError(f"Missing required target columns: {missing_targets}")

    feature_df = df[[col for col in df.columns if col not in EXCLUDE_COLUMNS]].copy()
    metadata = {
        "records": len(df),
        "raw_columns": len(df.columns),
        "excluded_columns": sorted([col for col in EXCLUDE_COLUMNS if col in df.columns]),
        "encoded_columns": {},
        "numeric_columns": [],
    }

    # Add leakage-safe engineered features from collected measurements.
    if {"bp high", "bp low"}.issubset(feature_df.columns):
        feature_df["cv_risk_index"] = (
            (feature_df["bp high"] >= 140).astype(int) * 3
            + (feature_df["bp low"] >= 90).astype(int) * 2
        )

    if "age" in feature_df.columns:
        feature_df["age_group_numeric"] = pd.cut(
            feature_df["age"],
            bins=[0, 20, 30, 35, 40, 100],
            labels=[1, 2, 3, 4, 5],
        ).astype(float)

    numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = feature_df.select_dtypes(include=["object", "category"]).columns.tolist()
    metadata["numeric_columns"] = numeric_cols

    for col in numeric_cols:
        feature_df[col] = feature_df[col].fillna(feature_df[col].median())

    label_encoders = {}
    for col in categorical_cols:
        feature_df[col] = feature_df[col].fillna("missing").astype(str)
        encoder = LabelEncoder()
        feature_df[col] = encoder.fit_transform(feature_df[col])
        label_encoders[col] = encoder
        metadata["encoded_columns"][col] = list(encoder.classes_)

    # Fill any remaining values after encoding/engineering.
    feature_defaults = feature_df.median(numeric_only=True).to_dict()
    feature_df = feature_df.fillna(feature_defaults).fillna(0)

    y_risk = df["risk_percentage"]
    y_abortion = df["abortion_prediction"].astype(int)
    y_mortality = df["maternal_mortality_prediction"].astype(int)

    joblib.dump(label_encoders, MODELS_DIR / "label_encoders.joblib")
    joblib.dump(feature_defaults, MODELS_DIR / "feature_defaults.joblib")

    feature_df.to_csv(OUTPUT_DIR / "all_relevant_training_features.csv", index=False)
    pd.Series(feature_df.columns, name="feature").to_csv(
        OUTPUT_DIR / "all_relevant_feature_columns.csv", index=False
    )

    return feature_df, y_risk, y_abortion, y_mortality, metadata


def classification_metrics(y_true, y_pred, y_proba) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_feature_importance(feature_names, models: dict) -> None:
    rows = []
    for model_name, model in models.items():
        if hasattr(model, "feature_importances_"):
            for feature, importance in zip(feature_names, model.feature_importances_):
                rows.append(
                    {
                        "model": model_name,
                        "feature": feature,
                        "importance": importance,
                    }
                )
    importance_df = pd.DataFrame(rows)
    importance_df.to_csv(OUTPUT_DIR / "all_relevant_feature_importance.csv", index=False)

    top_df = (
        importance_df.groupby("feature", as_index=False)["importance"]
        .mean()
        .sort_values("importance", ascending=False)
        .head(20)
    )
    top_df.to_csv(OUTPUT_DIR / "all_relevant_top_features.csv", index=False)


def write_report(metadata: dict, metrics: dict, feature_names: list[str]) -> None:
    top_features = pd.read_csv(OUTPUT_DIR / "all_relevant_top_features.csv")
    top_feature_lines = "\n".join(
        f"  - {row.feature}: {row.importance:.4f}" for row in top_features.itertuples()
    )

    report = f"""
ALL-RELEVANT-FEATURE MODEL TRAINING REPORT
{'=' * 70}

DATASET
  Records: {metadata['records']}
  Raw columns: {metadata['raw_columns']}
  Training features used: {len(feature_names)}

REMOVED COLUMNS
  {', '.join(metadata['excluded_columns'])}

WHY REMOVED
  phc name, lmp, and identity/upload fields are administrative or personal identifiers.
  Target and outcome-like columns are removed to avoid data leakage.

REGRESSION RESULT: RISK PERCENTAGE
  Best model: Random Forest Regressor
  R2: {metrics['risk']['r2']:.4f}
  MAE: {metrics['risk']['mae']:.2f}
  RMSE: {metrics['risk']['rmse']:.2f}

CLASSIFICATION RESULT: ABORTION RISK
  Accuracy: {metrics['abortion']['accuracy']:.4f}
  Precision: {metrics['abortion']['precision']:.4f}
  Recall/Sensitivity: {metrics['abortion']['recall_sensitivity']:.4f}
  Specificity: {metrics['abortion']['specificity']:.4f}
  F1: {metrics['abortion']['f1']:.4f}
  F2: {metrics['abortion']['f2']:.4f}
  ROC-AUC: {metrics['abortion']['roc_auc']:.4f}
  Confusion Matrix: TN={metrics['abortion']['tn']}, FP={metrics['abortion']['fp']}, FN={metrics['abortion']['fn']}, TP={metrics['abortion']['tp']}

CLASSIFICATION RESULT: MATERNAL MORTALITY RISK
  Accuracy: {metrics['mortality']['accuracy']:.4f}
  Precision: {metrics['mortality']['precision']:.4f}
  Recall/Sensitivity: {metrics['mortality']['recall_sensitivity']:.4f}
  Specificity: {metrics['mortality']['specificity']:.4f}
  F1: {metrics['mortality']['f1']:.4f}
  F2: {metrics['mortality']['f2']:.4f}
  ROC-AUC: {metrics['mortality']['roc_auc']:.4f}
  Confusion Matrix: TN={metrics['mortality']['tn']}, FP={metrics['mortality']['fp']}, FN={metrics['mortality']['fn']}, TP={metrics['mortality']['tp']}

TOP FEATURES ACROSS RANDOM FOREST MODELS
{top_feature_lines}

SAVED BACKEND ARTIFACTS
  models/risk_model.joblib
  models/abortion_model.joblib
  models/mortality_model.joblib
  models/feature_scaler.joblib
  models/feature_columns.joblib
  models/feature_defaults.joblib
  models/label_encoders.joblib
{'=' * 70}
"""
    (MODELS_DIR / "training_report.txt").write_text(report, encoding="utf-8")
    (OUTPUT_DIR / "all_relevant_training_report.txt").write_text(report, encoding="utf-8")


def main() -> None:
    print("=" * 80)
    print("ALL-RELEVANT-FEATURE BACKEND MODEL TRAINING")
    print("=" * 80)
    print(f"Dataset: {DATA_PATH}")

    X, y_risk, y_abortion, y_mortality, metadata = load_and_prepare_features()
    feature_names = X.columns.tolist()

    split = train_test_split(
        X,
        y_risk,
        y_abortion,
        y_mortality,
        test_size=0.2,
        random_state=42,
        stratify=y_mortality,
    )
    X_train, X_test, y_risk_train, y_risk_test, y_abort_train, y_abort_test, y_mort_train, y_mort_test = split

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    risk_model = RandomForestRegressor(
        n_estimators=300,
        max_depth=18,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    abortion_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=18,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    mortality_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=18,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    print(f"Training feature matrix: {X.shape[0]} records x {X.shape[1]} features")
    print("Training risk model...")
    risk_model.fit(X_train_scaled, y_risk_train)
    print("Training abortion model...")
    abortion_model.fit(X_train_scaled, y_abort_train)
    print("Training mortality model...")
    mortality_model.fit(X_train_scaled, y_mort_train)

    risk_pred = risk_model.predict(X_test_scaled)
    abortion_pred = abortion_model.predict(X_test_scaled)
    abortion_proba = abortion_model.predict_proba(X_test_scaled)[:, 1]
    mortality_pred = mortality_model.predict(X_test_scaled)
    mortality_proba = mortality_model.predict_proba(X_test_scaled)[:, 1]

    metrics = {
        "risk": {
            "r2": r2_score(y_risk_test, risk_pred),
            "mae": mean_absolute_error(y_risk_test, risk_pred),
            "rmse": mean_squared_error(y_risk_test, risk_pred, squared=False),
        },
        "abortion": classification_metrics(y_abort_test, abortion_pred, abortion_proba),
        "mortality": classification_metrics(y_mort_test, mortality_pred, mortality_proba),
    }

    joblib.dump(risk_model, MODELS_DIR / "risk_model.joblib")
    joblib.dump(abortion_model, MODELS_DIR / "abortion_model.joblib")
    joblib.dump(mortality_model, MODELS_DIR / "mortality_model.joblib")
    joblib.dump(scaler, MODELS_DIR / "feature_scaler.joblib")
    joblib.dump(feature_names, MODELS_DIR / "feature_columns.joblib")

    save_feature_importance(
        feature_names,
        {
            "Risk Random Forest": risk_model,
            "Abortion Random Forest": abortion_model,
            "Mortality Random Forest": mortality_model,
        },
    )
    write_report(metadata, metrics, feature_names)

    print("\nTraining complete.")
    print(f"Features used: {len(feature_names)}")
    print(f"Risk R2: {metrics['risk']['r2']:.4f}, MAE: {metrics['risk']['mae']:.2f}, RMSE: {metrics['risk']['rmse']:.2f}")
    print(f"Abortion accuracy: {metrics['abortion']['accuracy']:.4f}, F1: {metrics['abortion']['f1']:.4f}, F2: {metrics['abortion']['f2']:.4f}, ROC-AUC: {metrics['abortion']['roc_auc']:.4f}")
    print(f"Mortality accuracy: {metrics['mortality']['accuracy']:.4f}, F1: {metrics['mortality']['f1']:.4f}, F2: {metrics['mortality']['f2']:.4f}, ROC-AUC: {metrics['mortality']['roc_auc']:.4f}")
    print(f"Saved report: {MODELS_DIR / 'training_report.txt'}")


if __name__ == "__main__":
    main()
