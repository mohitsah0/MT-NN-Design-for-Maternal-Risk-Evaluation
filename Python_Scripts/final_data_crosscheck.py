#!/usr/bin/env python3
"""Create a final data/output validation report for PPT and deployment review."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Data" / "DataMother1257.csv"
OUTPUT_DIR = ROOT / "Output_Analysis"
PPT_DIR = OUTPUT_DIR / "PPT_Publication_Figures"
REPORT_PATH = OUTPUT_DIR / "FINAL_DATA_CROSSCHECK.md"

REQUIRED_COLUMNS = [
    "age",
    "bmi",
    "bp high",
    "bp low",
    "risk_percentage",
    "abortion_prediction",
    "maternal_mortality_prediction",
]

FORBIDDEN_INPUT_COLUMNS = [
    "risk_category",
    "risk_percentage",
    "abortion_prediction",
    "maternal_mortality_prediction",
    "aborted",
    "mother_alive_dead",
    "Sno",
    "mid",
    "name",
    "photo",
    "husband name",
    "address",
    "mobile",
    "upload_file",
    "upload_image",
    "phc name",
    "lmp",
    "id",
]

CORE_OUTPUTS = [
    "01_comprehensive_eda.png",
    "02_model_performance.png",
    "03_prediction_analysis.png",
    "04_multimodal_analysis.png",
    "05_breakthrough_analysis.png",
    "processed_features.csv",
    "risk_percentage.csv",
    "abortion_prediction.csv",
    "maternal_mortality_prediction.csv",
    "prediction_summary.csv",
    "preprocessing_report.txt",
    "FINAL_SYSTEM_REPORT.txt",
    "all_relevant_training_features.csv",
    "all_relevant_feature_columns.csv",
    "all_relevant_feature_importance.csv",
    "all_relevant_top_features.csv",
    "all_relevant_top_features.png",
    "all_relevant_training_report.txt",
    "five_model_regression_metrics.csv",
    "five_model_classification_metrics.csv",
    "review_five_model_regression_metrics.csv",
    "review_five_model_classification_metrics.csv",
    "review_five_model_threshold_metrics.csv",
]

REVIEW_READY_OUTPUTS = [
    "review_01_five_model_risk_regression.png",
    "review_02_five_model_f1_f2_scores.png",
    "review_03_five_model_auc_pr_auc.png",
    "review_04_roc_pr_curves_all_models.png",
    "review_05_decision_threshold_f1_f2.png",
    "review_06_confusion_matrices_best_f2.png",
    "REVIEW_READY_FIGURE_CAPTIONS.md",
]

PPT_OUTPUTS = [
    "ppt_01_pairwise_feature_scatterplot.png",
    "ppt_02_boxplots_outlier_detection.png",
    "ppt_03_risk_distribution_by_age_group.png",
    "ppt_04_confusion_matrix_heatmaps.png",
    "ppt_05_precision_recall_curves.png",
    "ppt_06_composite_risk_score_pyramid.png",
    "ppt_07_feature_importance_heatmap.png",
    "ppt_08_cross_validation_boxplots.png",
    "ppt_09_mlp_learning_curve.png",
    "ppt_10_pca_2d_3d_projection.png",
    "PPT_SLIDE_GUIDE.md",
]

BACKEND_OUTPUTS = [
    "app.py",
    "requirements.txt",
    "UI_Folder/index.html",
    "UI_Folder/style.css",
    "UI_Folder/script.js",
    "models/risk_model.joblib",
    "models/abortion_model.joblib",
    "models/mortality_model.joblib",
    "models/feature_scaler.joblib",
    "models/feature_columns.joblib",
    "models/feature_defaults.joblib",
    "models/label_encoders.joblib",
    "models/training_report.txt",
]


def status(path: Path) -> str:
    return "OK" if path.exists() else "MISSING"


def file_table(paths: list[str], base: Path) -> list[str]:
    rows = []
    for rel in paths:
        path = base / rel
        size = f"{path.stat().st_size / 1024:.1f} KB" if path.exists() else "-"
        rows.append(f"| `{rel}` | {status(path)} | {size} |")
    return rows


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    missing_required = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include="object").columns.tolist()

    processed_path = OUTPUT_DIR / "processed_features.csv"
    processed_shape = "Not generated"
    processed_forbidden = []
    if processed_path.exists():
        processed = pd.read_csv(processed_path)
        processed_shape = f"{processed.shape[0]} rows x {processed.shape[1]} features"
        processed_forbidden = [
            col for col in FORBIDDEN_INPUT_COLUMNS if col in processed.columns
        ]

    all_relevant_columns_path = OUTPUT_DIR / "all_relevant_feature_columns.csv"
    all_relevant_forbidden = []
    if all_relevant_columns_path.exists():
        all_relevant_columns = pd.read_csv(all_relevant_columns_path).iloc[:, 0].astype(str).tolist()
        all_relevant_forbidden = [
            col for col in FORBIDDEN_INPUT_COLUMNS if col in all_relevant_columns
        ]

    target_rows = []
    for target in ["risk_percentage", "abortion_prediction", "maternal_mortality_prediction"]:
        if target in df.columns:
            series = df[target]
            if target == "risk_percentage":
                target_rows.append(
                    f"| `{target}` | regression | mean={series.mean():.2f}, min={series.min():.2f}, max={series.max():.2f} |"
                )
            else:
                counts = series.value_counts().sort_index().to_dict()
                target_rows.append(f"| `{target}` | classification | {counts} |")

    lines = [
        "# Final Data And Output Cross-Check",
        "",
        f"Project root: `{ROOT}`",
        f"Dataset: `{DATA_PATH}`",
        "",
        "## Dataset Summary",
        "",
        f"- Records: {df.shape[0]}",
        f"- Columns: {df.shape[1]}",
        f"- Numeric columns: {len(numeric_cols)}",
        f"- Categorical columns: {len(categorical_cols)}",
        f"- Missing values: {int(df.isna().sum().sum())}",
        f"- Processed feature matrix: {processed_shape}",
        f"- Required column status: {'OK' if not missing_required else 'Missing ' + ', '.join(missing_required)}",
        "",
        "## Leakage / Identifier Feature Audit",
        "",
        "| Feature Set | Status | Forbidden Columns Found |",
        "|---|---|---|",
        f"| `processed_features.csv` | {'OK' if not processed_forbidden else 'CHECK'} | {', '.join(processed_forbidden) if processed_forbidden else 'None'} |",
        f"| `all_relevant_feature_columns.csv` | {'OK' if not all_relevant_forbidden else 'CHECK'} | {', '.join(all_relevant_forbidden) if all_relevant_forbidden else 'None'} |",
        "",
        "## Target Variables",
        "",
        "| Target | Type | Summary |",
        "|---|---|---|",
        *target_rows,
        "",
        "## Core Pipeline Outputs",
        "",
        "| File | Status | Size |",
        "|---|---|---:|",
        *file_table(CORE_OUTPUTS, OUTPUT_DIR),
        "",
        "## PPT Publication Outputs",
        "",
        "| File | Status | Size |",
        "|---|---|---:|",
        *file_table(PPT_OUTPUTS, PPT_DIR),
        "",
        "## Review-Ready Model Figures",
        "",
        "| File | Status | Size |",
        "|---|---|---:|",
        *file_table(REVIEW_READY_OUTPUTS, OUTPUT_DIR / "Review_Ready_Figures"),
        "",
        "## Backend/UI/Model Outputs",
        "",
        "| File | Status | Size |",
        "|---|---|---:|",
        *file_table(BACKEND_OUTPUTS, ROOT),
        "",
        "## Final Notes",
        "",
        "- Use `Output_Analysis/PPT_Publication_Figures/PPT_SLIDE_GUIDE.md` for slide text, tables, and speaker notes.",
        "- Backend Flask app uses model artifacts in `models/`.",
        "- Analysis models for the PPT workflow are saved in `Output_Analysis/`.",
        "- If the CSV changes, rerun the full pipeline before updating PPT slides.",
        "",
    ]

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved final cross-check report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
