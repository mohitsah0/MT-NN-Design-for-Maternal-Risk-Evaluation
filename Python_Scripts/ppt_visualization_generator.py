#!/usr/bin/env python3
"""
Publication-quality PPT figure generator for the high-risk pregnancy project.

Run from the project root:
    python Python_Scripts/ppt_visualization_generator.py

Outputs:
    Output_Analysis/PPT_Publication_Figures/*.png
    Output_Analysis/PPT_Publication_Figures/PPT_SLIDE_GUIDE.md
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "Output_Analysis"
FIGURE_DIR = OUTPUT_ROOT / "PPT_Publication_Figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
MPL_CACHE = FIGURE_DIR / ".matplotlib_cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Polygon
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, learning_curve, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


TEAL = "#0B6E69"
DEEP_TEAL = "#004F4A"
CORAL = "#EF6F61"
BLUE = "#2F80ED"
GRAY = "#6B7280"
SOFT_GRAY = "#F3F6F8"
LIGHT_TEAL = "#D7F0EE"
GOLD = "#F2B84B"
PURPLE = "#7C6FF6"
PALETTE = {
    "Low Risk": TEAL,
    "High Risk": CORAL,
    "Abortion": CORAL,
    "Mortality": TEAL,
    "ANN": PURPLE,
    "Random Forest": TEAL,
    "Gradient Boosting": GOLD,
}

LEAKAGE_COLUMNS = {
    "aborted",
    "mother_alive_dead",
    "age_risk",
    "risk_percentage",
    "abortion_prediction",
    "maternal_mortality_prediction",
    "risk_category",
}


def configure_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.size": 13,
            "axes.titlesize": 17,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "axes.edgecolor": "#D5DADF",
            "axes.linewidth": 0.8,
            "grid.color": "#E5E7EB",
            "grid.linewidth": 0.8,
        }
    )


def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D5DADF")
    ax.spines["bottom"].set_color("#D5DADF")


def save_figure(fig: plt.Figure, filename: str) -> Path:
    path = FIGURE_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def safe_series(df: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    normalized = {col.lower().replace("_", " ").strip(): col for col in df.columns}
    for name in candidates:
        key = name.lower().replace("_", " ").strip()
        if key in normalized:
            return df[normalized[key]]
    return None


def compact_name(name: str) -> str:
    return name.replace("_", " ").title()


def risk_strata(values: pd.Series) -> pd.Series:
    return pd.cut(
        values,
        bins=[-np.inf, 40, 60, 80, np.inf],
        labels=["Low", "Moderate", "High", "Very High"],
        right=False,
    )


@dataclass
class SlideSection:
    title: str
    filename: str
    table: str
    bullets: list[str]
    script: str
    code_call: str


@dataclass
class Context:
    root: Path
    output_root: Path
    figure_dir: Path
    raw: pd.DataFrame
    X: pd.DataFrame
    y_risk: pd.Series
    y_abortion: pd.Series
    y_mortality: pd.Series
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_risk_train: pd.Series
    y_risk_test: pd.Series
    y_abort_train: pd.Series
    y_abort_test: pd.Series
    y_mort_train: pd.Series
    y_mort_test: pd.Series
    risk_model: object | None = None
    abortion_model: object | None = None
    mortality_model: object | None = None
    regression_metrics: dict[str, float] = field(default_factory=dict)
    abortion_metrics: dict[str, float] = field(default_factory=dict)
    mortality_metrics: dict[str, float] = field(default_factory=dict)
    slides: list[SlideSection] = field(default_factory=list)


def load_project_data(root: Path = PROJECT_ROOT) -> Context:
    raw_path = root / "Data" / "DataMother1257.csv"
    out_dir = root / "Output_Analysis"
    processed_path = out_dir / "processed_features.csv"

    raw = pd.read_csv(raw_path)

    if processed_path.exists():
        X = pd.read_csv(processed_path)
    else:
        exclude = {
            "risk_percentage",
            "abortion_prediction",
            "maternal_mortality_prediction",
            "risk_category",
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
            "aborted",
            "mother_alive_dead",
        }
        feature_cols = [
            col
            for col in raw.columns
            if col not in exclude and pd.api.types.is_numeric_dtype(raw[col])
        ]
        X = raw[feature_cols].fillna(raw[feature_cols].median(numeric_only=True))
        X = pd.DataFrame(StandardScaler().fit_transform(X), columns=feature_cols)

    leakage_found = [col for col in X.columns if col in LEAKAGE_COLUMNS]
    if leakage_found:
        print(f"Dropping likely leakage columns from model inputs: {', '.join(leakage_found)}")
        X = X.drop(columns=leakage_found)

    y_risk = pd.read_csv(out_dir / "risk_percentage.csv").iloc[:, 0] if (out_dir / "risk_percentage.csv").exists() else raw["risk_percentage"]
    y_abortion = pd.read_csv(out_dir / "abortion_prediction.csv").iloc[:, 0] if (out_dir / "abortion_prediction.csv").exists() else raw["abortion_prediction"]
    y_mortality = pd.read_csv(out_dir / "maternal_mortality_prediction.csv").iloc[:, 0] if (out_dir / "maternal_mortality_prediction.csv").exists() else raw["maternal_mortality_prediction"]

    split = train_test_split(
        X,
        y_risk,
        y_abortion,
        y_mortality,
        test_size=0.2,
        random_state=42,
        stratify=y_mortality,
    )

    ctx = Context(
        root=root,
        output_root=out_dir,
        figure_dir=FIGURE_DIR,
        raw=raw,
        X=X,
        y_risk=y_risk,
        y_abortion=y_abortion.astype(int),
        y_mortality=y_mortality.astype(int),
        X_train=split[0],
        X_test=split[1],
        y_risk_train=split[2],
        y_risk_test=split[3],
        y_abort_train=split[4].astype(int),
        y_abort_test=split[5].astype(int),
        y_mort_train=split[6].astype(int),
        y_mort_test=split[7].astype(int),
    )
    load_models_and_metrics(ctx)
    return ctx


def load_models_and_metrics(ctx: Context) -> None:
    model_paths = {
        "risk_model": ctx.output_root / "Risk_Regression_best_model.pkl",
        "abortion_model": ctx.output_root / "Abortion_Classification_best_model.pkl",
        "mortality_model": ctx.output_root / "Mortality_Classification_best_model.pkl",
    }

    for attr, path in model_paths.items():
        if path.exists():
            try:
                model = joblib.load(path)
                expected_features = getattr(model, "n_features_in_", None)
                if expected_features is not None and expected_features != ctx.X.shape[1]:
                    print(
                        f"Discarding {path.name}; model expects {expected_features} features "
                        f"but current leakage-safe matrix has {ctx.X.shape[1]}."
                    )
                    model = None
                setattr(ctx, attr, model)
            except Exception as exc:
                print(f"Could not load {path.name}; training fallback model instead. Reason: {exc}")
                setattr(ctx, attr, None)

    if ctx.risk_model is None:
        ctx.risk_model = RandomForestRegressor(n_estimators=160, max_depth=14, random_state=42, n_jobs=-1)
        ctx.risk_model.fit(ctx.X_train, ctx.y_risk_train)

    if ctx.abortion_model is None:
        ctx.abortion_model = RandomForestClassifier(
            n_estimators=160,
            max_depth=14,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        )
        ctx.abortion_model.fit(ctx.X_train, ctx.y_abort_train)

    if ctx.mortality_model is None:
        ctx.mortality_model = GradientBoostingClassifier(n_estimators=140, learning_rate=0.05, random_state=42)
        ctx.mortality_model.fit(ctx.X_train, ctx.y_mort_train)

    if ctx.risk_model is not None:
        pred = np.clip(ctx.risk_model.predict(ctx.X_test), 0, 150)
        ctx.regression_metrics = {
            "R2": r2_score(ctx.y_risk_test, pred),
            "MAE": mean_absolute_error(ctx.y_risk_test, pred),
            "RMSE": mean_squared_error(ctx.y_risk_test, pred, squared=False),
        }

    if ctx.abortion_model is not None:
        pred = ctx.abortion_model.predict(ctx.X_test)
        proba = ctx.abortion_model.predict_proba(ctx.X_test)[:, 1]
        ctx.abortion_metrics = classification_metric_dict(ctx.y_abort_test, pred, proba)

    if ctx.mortality_model is not None:
        pred = ctx.mortality_model.predict(ctx.X_test)
        proba = ctx.mortality_model.predict_proba(ctx.X_test)[:, 1]
        ctx.mortality_metrics = classification_metric_dict(ctx.y_mort_test, pred, proba)


def classification_metric_dict(y_true: pd.Series, y_pred: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    return {
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "Average Precision": average_precision_score(y_true, proba),
    }


def add_slide(ctx: Context, section: SlideSection) -> None:
    ctx.slides.append(section)


def plot_pairplot(ctx: Context) -> None:
    selected = [c for c in ["age", "bmi", "bp high", "bp low", "nutrition_score"] if c in ctx.raw.columns]
    df_plot = ctx.raw[selected].copy()
    df_plot["Risk Group"] = np.where(ctx.y_risk >= 80, "High Risk", "Low Risk")

    grid = sns.pairplot(
        df_plot,
        hue="Risk Group",
        diag_kind="hist",
        palette={"Low Risk": TEAL, "High Risk": CORAL},
        corner=True,
        plot_kws={"s": 42, "alpha": 0.72, "edgecolor": "white", "linewidth": 0.35},
        diag_kws={"alpha": 0.75},
        height=2.9,
    )
    grid.fig.suptitle("Pairwise Clinical Feature Relationships by Risk Group", y=1.02, fontsize=17, fontweight="bold")
    path = FIGURE_DIR / "ppt_01_pairwise_feature_scatterplot.png"
    grid.fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(grid.fig)
    print(f"Saved: {path}")

    high_count = int((ctx.y_risk >= 80).sum())
    low_count = int((ctx.y_risk < 80).sum())
    table = f"""
| Variable | Included |
|---|---|
| Features shown | {", ".join(compact_name(c) for c in selected)} |
| High-risk records | {high_count} |
| Lower-risk records | {low_count} |
| Risk threshold used | Risk percentage >= 80 |
""".strip()
    add_slide(
        ctx,
        SlideSection(
            "Pairwise Feature Scatterplot / Pairplot",
            "ppt_01_pairwise_feature_scatterplot.png",
            table,
            [
                "Shows how key clinical measurements relate to each other.",
                "Color separates high-risk and lower-risk pregnancy profiles.",
                "Clusters or separation suggest useful patterns for model learning.",
                "Outlying points help flag unusual clinical combinations.",
            ],
            "This chart gives a quick visual map of the maternal health data before modeling. Each dot represents a patient record, and color shows whether the case falls into a high-risk group. If high-risk points concentrate in certain regions, those measurements are carrying useful clinical signal. This helps explain why multiple features together are more informative than a single measurement.",
            "plot_pairplot(ctx)",
        ),
    )


def plot_boxplots(ctx: Context) -> None:
    features = [c for c in ["age", "bmi", "bp high", "bp low"] if c in ctx.raw.columns]
    long = ctx.raw[features].melt(var_name="Feature", value_name="Value")
    long["Feature"] = long["Feature"].map(compact_name)

    fig, ax = plt.subplots(figsize=(14, 10))
    sns.boxplot(data=long, x="Feature", y="Value", color=LIGHT_TEAL, linewidth=1.2, fliersize=4, ax=ax)
    sns.stripplot(data=long, x="Feature", y="Value", color=CORAL, alpha=0.22, size=3, jitter=0.23, ax=ax)
    ax.set_title("Outlier Detection Across Core Clinical Features", fontweight="bold")
    ax.set_xlabel("Clinical Feature")
    ax.set_ylabel("Observed Value")
    clean_axes(ax)
    save_figure(fig, "ppt_02_boxplots_outlier_detection.png")

    rows = []
    for col in features:
        q1, q3 = ctx.raw[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers = int(((ctx.raw[col] < q1 - 1.5 * iqr) | (ctx.raw[col] > q3 + 1.5 * iqr)).sum())
        rows.append(f"| {compact_name(col)} | {ctx.raw[col].median():.1f} | {q1:.1f}-{q3:.1f} | {outliers} |")
    table = "\n".join(["| Feature | Median | IQR | Outlier Count |", "|---|---:|---:|---:|", *rows])
    add_slide(
        ctx,
        SlideSection(
            "Boxplots for Outlier Detection",
            "ppt_02_boxplots_outlier_detection.png",
            table,
            [
                "Summarizes central tendency and spread for age, BMI, and blood pressure.",
                "Dots outside the boxplot range highlight potentially extreme clinical values.",
                "Outlier review protects the model from learning from data-entry errors.",
                "True clinical extremes may represent patients needing urgent review.",
            ],
            "Here we are checking whether important clinical measurements contain extreme values. Some extremes may be real, such as very high blood pressure, while others may be recording errors. This step matters because outliers can influence model behavior and also reveal clinically important high-risk cases. For remote care, these values can help prioritize follow-up and referral.",
            "plot_boxplots(ctx)",
        ),
    )


def plot_risk_distribution_by_age(ctx: Context) -> None:
    df_plot = pd.DataFrame({"Age": ctx.raw["age"], "Risk Percentage": ctx.y_risk})
    bins = [0, 20, 30, 35, 40, 60]
    labels = ["<20", "20-29", "30-34", "35-39", "40+"]
    df_plot["Age Group"] = pd.cut(df_plot["Age"], bins=bins, labels=labels, right=False)

    fig, ax = plt.subplots(figsize=(14, 10))
    sns.histplot(
        data=df_plot,
        x="Risk Percentage",
        hue="Age Group",
        bins=30,
        multiple="layer",
        alpha=0.52,
        palette=[TEAL, BLUE, GOLD, CORAL, PURPLE],
        ax=ax,
    )
    metric_text = "Risk model: "
    if ctx.regression_metrics:
        metric_text += f"R2={ctx.regression_metrics['R2']:.2f}, MAE={ctx.regression_metrics['MAE']:.1f}, RMSE={ctx.regression_metrics['RMSE']:.1f}"
    else:
        metric_text += "metrics unavailable"
    ax.text(0.02, 0.96, metric_text, transform=ax.transAxes, va="top", bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "#D5DADF"})
    ax.set_title("Risk Percentage Distribution Across Maternal Age Groups", fontweight="bold")
    ax.set_xlabel("Pregnancy Risk Percentage")
    ax.set_ylabel("Number of Records")
    clean_axes(ax)
    save_figure(fig, "ppt_03_risk_distribution_by_age_group.png")

    stats = df_plot.groupby("Age Group", observed=True)["Risk Percentage"].agg(["count", "mean", "median"]).reset_index()
    rows = [f"| {row['Age Group']} | {int(row['count'])} | {row['mean']:.1f}% | {row['median']:.1f}% |" for _, row in stats.iterrows()]
    table = "\n".join(["| Age Group | Records | Mean Risk | Median Risk |", "|---|---:|---:|---:|", *rows])
    add_slide(
        ctx,
        SlideSection(
            "Risk Distribution Histogram by Age Group",
            "ppt_03_risk_distribution_by_age_group.png",
            table,
            [
                "Shows how predicted/observed risk is distributed across maternal age bands.",
                "Older and younger age groups can be compared against the main reproductive-age group.",
                "The metric box summarizes regression performance for risk percentage prediction.",
                "Useful for planning age-targeted antenatal monitoring.",
            ],
            "This slide connects risk scores to maternal age, which is easy for clinical audiences to interpret. We can see whether certain age bands carry a heavier risk burden. The regression metrics in the plot summarize how well the model estimates risk percentage. This supports age-sensitive screening and targeted intervention planning.",
            "plot_risk_distribution_by_age(ctx)",
        ),
    )


def plot_confusion_matrices(ctx: Context) -> None:
    tasks = [
        ("Abortion Risk", ctx.y_abort_test, ctx.abortion_model, ctx.abortion_metrics, CORAL),
        ("Maternal Mortality Risk", ctx.y_mort_test, ctx.mortality_model, ctx.mortality_metrics, TEAL),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    rows = []
    for ax, (name, y_true, model, metrics, color) in zip(axes, tasks):
        y_pred = model.predict(ctx.X_test)
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap=sns.light_palette(color, as_cmap=True), cbar=False, square=True, ax=ax, annot_kws={"size": 18, "weight": "bold"})
        ax.set_title(f"{name}\nF1={metrics.get('F1', 0):.2f}, ROC-AUC={metrics.get('ROC-AUC', 0):.2f}", fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        ax.set_xticklabels(["Low Risk", "High Risk"])
        ax.set_yticklabels(["Low Risk", "High Risk"], rotation=0)
        tn, fp, fn, tp = cm.ravel()
        rows.append(f"| {name} | {tp} | {tn} | {fp} | {fn} | {metrics.get('F1', 0):.2f} | {metrics.get('ROC-AUC', 0):.2f} |")
    fig.suptitle("Confusion Matrix Heatmaps for Classification Tasks", fontsize=18, fontweight="bold")
    save_figure(fig, "ppt_04_confusion_matrix_heatmaps.png")

    table = "\n".join(["| Task | TP | TN | FP | FN | F1 | ROC-AUC |", "|---|---:|---:|---:|---:|---:|---:|", *rows])
    add_slide(
        ctx,
        SlideSection(
            "Confusion Matrix Heatmaps",
            "ppt_04_confusion_matrix_heatmaps.png",
            table,
            [
                "Separates correct predictions from missed and false alarm cases.",
                "False negatives are clinically important because high-risk cases may be missed.",
                "False positives may increase unnecessary referrals but are safer than missed risk.",
                "Useful for explaining model behavior to clinical teams.",
            ],
            "The confusion matrix tells us what the model got right and where it made mistakes. In maternal health, the most concerning error is a false negative, because that means a truly high-risk pregnancy was not flagged. False positives are also important because they can increase workload, but they are usually less dangerous than missed high-risk cases. This chart makes the trade-off visible for decision makers.",
            "plot_confusion_matrices(ctx)",
        ),
    )


def plot_precision_recall_curves(ctx: Context) -> None:
    tasks = [
        ("Abortion Risk", ctx.y_abort_test, ctx.abortion_model, CORAL),
        ("Maternal Mortality Risk", ctx.y_mort_test, ctx.mortality_model, TEAL),
    ]
    fig, ax = plt.subplots(figsize=(14, 10))
    rows = []
    for name, y_true, model, color in tasks:
        proba = model.predict_proba(ctx.X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_true, proba)
        ap = average_precision_score(y_true, proba)
        ax.plot(recall, precision, color=color, linewidth=3, label=f"{name} AP={ap:.2f}")
        rows.append(f"| {name} | {ap:.2f} | {precision_score(y_true, model.predict(ctx.X_test), zero_division=0):.2f} | {recall_score(y_true, model.predict(ctx.X_test), zero_division=0):.2f} |")
    ax.set_title("Precision-Recall Curves for High-Risk Classification", fontweight="bold")
    ax.set_xlabel("Recall / Sensitivity")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", frameon=True)
    clean_axes(ax)
    save_figure(fig, "ppt_05_precision_recall_curves.png")

    table = "\n".join(["| Task | Average Precision | Precision | Recall |", "|---|---:|---:|---:|", *rows])
    add_slide(
        ctx,
        SlideSection(
            "Precision-Recall Curve",
            "ppt_05_precision_recall_curves.png",
            table,
            [
                "Focuses on high-risk detection performance.",
                "Recall shows how many true high-risk cases are found.",
                "Precision shows how many flagged cases are truly high risk.",
                "Especially useful when high-risk cases are fewer than low-risk cases.",
            ],
            "Precision-recall curves are useful because clinical screening is not just about overall accuracy. We want to know whether the model can find high-risk pregnancies without creating too many unnecessary alerts. A curve near the upper-right region is stronger. This helps select thresholds depending on whether the priority is safety, workload, or both.",
            "plot_precision_recall_curves(ctx)",
        ),
    )


def plot_risk_pyramid(ctx: Context) -> None:
    strata = risk_strata(ctx.y_risk)
    counts = strata.value_counts().reindex(["Very High", "High", "Moderate", "Low"]).fillna(0).astype(int)
    colors = [CORAL, GOLD, BLUE, TEAL]

    fig, ax = plt.subplots(figsize=(14, 10))
    max_count = max(counts.max(), 1)
    for i, (label, count, color) in enumerate(zip(counts.index, counts.values, colors)):
        width = count / max_count
        y = len(counts) - i
        polygon = Polygon([[-width, y - 0.35], [width, y - 0.35], [width * 0.72, y + 0.35], [-width * 0.72, y + 0.35]], color=color, alpha=0.82)
        ax.add_patch(polygon)
        ax.text(0, y, f"{label}\n{count} patients ({count / len(ctx.y_risk) * 100:.1f}%)", ha="center", va="center", fontsize=15, fontweight="bold", color="white" if label in ["Very High", "Low"] else "#17202A")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(0.5, len(counts) + 1)
    ax.axis("off")
    ax.set_title("Composite Risk Score Pyramid", fontsize=18, fontweight="bold")
    save_figure(fig, "ppt_06_composite_risk_score_pyramid.png")

    rows = [f"| {label} | {count} | {count / len(ctx.y_risk) * 100:.1f}% |" for label, count in counts.items()]
    table = "\n".join(["| Risk Stratum | Records | Share |", "|---|---:|---:|", *rows])
    add_slide(
        ctx,
        SlideSection(
            "Composite Risk Score Pyramid",
            "ppt_06_composite_risk_score_pyramid.png",
            table,
            [
                "Stratifies patients into practical triage categories.",
                "Very-high and high-risk groups can be prioritized for referral or closer monitoring.",
                "Shows the workload expected at each intervention level.",
                "Makes risk distribution easy for non-technical audiences.",
            ],
            "The pyramid converts numeric risk into clinical action groups. Instead of asking a health worker to interpret every percentage, the chart groups patients into low, moderate, high, and very high risk. This makes it easier to plan follow-up, referrals, transport, and specialist review. It is one of the most useful figures for public health decision making.",
            "plot_risk_pyramid(ctx)",
        ),
    )


def train_importance_models(ctx: Context) -> tuple[pd.DataFrame, dict[str, object]]:
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=120, max_depth=12, random_state=42, class_weight="balanced"),
        "ANN": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=42, early_stopping=True),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, learning_rate=0.05, random_state=42),
    }
    importance = {}
    for name, model in models.items():
        model.fit(ctx.X_train, ctx.y_abort_train)
        if hasattr(model, "feature_importances_"):
            values = model.feature_importances_
        else:
            result = permutation_importance(model, ctx.X_test, ctx.y_abort_test, n_repeats=8, random_state=42, scoring="f1")
            values = np.maximum(result.importances_mean, 0)
        importance[name] = values

    imp_df = pd.DataFrame(importance, index=ctx.X.columns)
    top_features = imp_df.mean(axis=1).sort_values(ascending=False).head(12).index
    return imp_df.loc[top_features], models


def plot_feature_importance_heatmap(ctx: Context) -> dict[str, object]:
    imp_df, models = train_importance_models(ctx)
    normalized = imp_df.div(imp_df.max(axis=0).replace(0, np.nan), axis=1).fillna(0)

    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(normalized, cmap="YlGnBu", linewidths=0.7, linecolor="white", annot=True, fmt=".2f", cbar_kws={"label": "Normalized Importance"}, ax=ax)
    ax.set_title("Feature Importance Heatmap Across Candidate Models", fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Top Predictive Features")
    save_figure(fig, "ppt_07_feature_importance_heatmap.png")

    top = normalized.mean(axis=1).sort_values(ascending=False).head(6)
    rows = [f"| {compact_name(feature)} | {value:.2f} |" for feature, value in top.items()]
    table = "\n".join(["| Feature | Mean Normalized Importance |", "|---|---:|", *rows])
    add_slide(
        ctx,
        SlideSection(
            "Feature Importance Heatmap",
            "ppt_07_feature_importance_heatmap.png",
            table,
            [
                "Compares which features matter across Random Forest, ANN, and Gradient Boosting.",
                "Darker cells indicate stronger model contribution.",
                "Consistent high-importance features are more reliable for explanation.",
                "Supports clinical interpretation and feature prioritization.",
            ],
            "This heatmap helps explain what the models are paying attention to. If a feature is important across multiple algorithms, it is a stronger and more stable signal. This is useful for clinical discussion because it connects model output back to measurable patient characteristics. It also helps decide which variables must be captured carefully in remote health records.",
            "plot_feature_importance_heatmap(ctx)",
        ),
    )
    return models


def plot_cross_validation_boxplots(ctx: Context) -> None:
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, class_weight="balanced"),
        "ANN": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=350, random_state=42, early_stopping=True),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, random_state=42),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    records = []
    for name, model in models.items():
        scores = cross_val_score(model, ctx.X, ctx.y_abortion, cv=cv, scoring="f1", n_jobs=1)
        for fold, score in enumerate(scores, 1):
            records.append({"Model": name, "Fold": fold, "F1 Score": score})
    score_df = pd.DataFrame(records)

    fig, ax = plt.subplots(figsize=(14, 10))
    sns.boxplot(data=score_df, x="Model", y="F1 Score", palette=PALETTE, width=0.55, ax=ax)
    sns.stripplot(data=score_df, x="Model", y="F1 Score", color=DEEP_TEAL, size=7, alpha=0.65, jitter=0.15, ax=ax)
    ax.set_title("Cross-Validation Performance Variability Across Folds", fontweight="bold")
    ax.set_xlabel("Candidate Model")
    ax.set_ylabel("F1 Score Across 5 Folds")
    ax.set_ylim(0, 1.05)
    clean_axes(ax)
    save_figure(fig, "ppt_08_cross_validation_boxplots.png")

    summary = score_df.groupby("Model")["F1 Score"].agg(["mean", "std", "min", "max"]).reset_index()
    rows = [f"| {row['Model']} | {row['mean']:.2f} | {row['std']:.2f} | {row['min']:.2f}-{row['max']:.2f} |" for _, row in summary.iterrows()]
    table = "\n".join(["| Model | Mean F1 | Std Dev | Range |", "|---|---:|---:|---:|", *rows])
    add_slide(
        ctx,
        SlideSection(
            "Cross-Validation Boxplots",
            "ppt_08_cross_validation_boxplots.png",
            table,
            [
                "Shows whether model performance is stable across different data folds.",
                "Small spread means the model behaves consistently.",
                "Large spread suggests sensitivity to the selected training sample.",
                "Important for judging reliability before field deployment.",
            ],
            "Cross-validation gives us a more realistic view of model stability. Instead of relying on one train-test split, the model is tested across multiple folds of the dataset. A narrow box suggests the model is consistent, while a wide box suggests variability. For clinical deployment, stable performance is just as important as high performance.",
            "plot_cross_validation_boxplots(ctx)",
        ),
    )


def plot_learning_curve(ctx: Context) -> None:
    model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=350, random_state=42, early_stopping=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_sizes, train_scores, val_scores = learning_curve(
        model,
        ctx.X,
        ctx.y_abortion,
        cv=cv,
        scoring="f1",
        train_sizes=np.linspace(0.2, 1.0, 5),
        n_jobs=1,
    )
    train_mean = train_scores.mean(axis=1)
    val_mean = val_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(14, 10))
    ax.plot(train_sizes, train_mean, color=TEAL, linewidth=3, marker="o", label="Training F1")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, color=TEAL, alpha=0.16)
    ax.plot(train_sizes, val_mean, color=CORAL, linewidth=3, marker="o", label="Validation F1")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, color=CORAL, alpha=0.16)
    ax.set_title("MLP Learning Curve: Training vs Validation Performance", fontweight="bold")
    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1.05)
    ax.legend()
    clean_axes(ax)
    save_figure(fig, "ppt_09_mlp_learning_curve.png")

    rows = [f"| {int(size)} | {tr:.2f} | {va:.2f} |" for size, tr, va in zip(train_sizes, train_mean, val_mean)]
    table = "\n".join(["| Training Records | Training F1 | Validation F1 |", "|---:|---:|---:|", *rows])
    add_slide(
        ctx,
        SlideSection(
            "Learning Curve",
            "ppt_09_mlp_learning_curve.png",
            table,
            [
                "Shows how MLP performance changes as more training records are used.",
                "Gap between training and validation indicates overfitting risk.",
                "Rising validation performance suggests more data may improve the model.",
                "Useful for deciding whether additional field data collection is worthwhile.",
            ],
            "The learning curve tells us whether the MLP is learning general patterns or simply memorizing the training data. If training performance is high but validation is low, the model may be overfitting. If both curves improve as data increases, collecting more records could improve real-world performance. This is directly relevant for planning future data collection in remote areas.",
            "plot_learning_curve(ctx)",
        ),
    )


def plot_pca_projection(ctx: Context) -> None:
    pca = PCA(n_components=3, random_state=42)
    X_pca = pca.fit_transform(ctx.X)
    explained = pca.explained_variance_ratio_

    fig = plt.figure(figsize=(16, 10))
    ax1 = fig.add_subplot(1, 2, 1)
    scatter = ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=ctx.y_risk, cmap="RdYlGn_r", s=55, alpha=0.72, edgecolors="white", linewidths=0.35)
    ax1.set_title("2D PCA Projection Colored by Risk", fontweight="bold")
    ax1.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% variance)")
    ax1.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% variance)")
    clean_axes(ax1)
    cbar = fig.colorbar(scatter, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Risk Percentage")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    p = ax2.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=ctx.y_risk, cmap="RdYlGn_r", s=42, alpha=0.72)
    ax2.set_title("3D PCA Feature Space", fontweight="bold")
    ax2.set_xlabel(f"PC1 ({explained[0] * 100:.1f}%)")
    ax2.set_ylabel(f"PC2 ({explained[1] * 100:.1f}%)")
    ax2.set_zlabel(f"PC3 ({explained[2] * 100:.1f}%)")
    fig.colorbar(p, ax=ax2, fraction=0.046, pad=0.08, label="Risk Percentage")
    fig.suptitle("PCA Projection of Patient Feature Space", fontsize=18, fontweight="bold")
    save_figure(fig, "ppt_10_pca_2d_3d_projection.png")

    table = f"""
| Component | Explained Variance |
|---|---:|
| PC1 | {explained[0] * 100:.1f}% |
| PC2 | {explained[1] * 100:.1f}% |
| PC3 | {explained[2] * 100:.1f}% |
| Total PC1-PC3 | {explained[:3].sum() * 100:.1f}% |
""".strip()
    add_slide(
        ctx,
        SlideSection(
            "PCA 2D/3D Projection",
            "ppt_10_pca_2d_3d_projection.png",
            table,
            [
                "Reduces many clinical features into two or three visual dimensions.",
                "Each point represents one pregnancy record.",
                "Color shows risk percentage, making risk patterns visible.",
                "Useful for explaining complex feature space to non-technical audiences.",
            ],
            "PCA helps us visualize a dataset that originally has many clinical variables. Each dot is one patient record, and the color indicates risk level. If high-risk cases group together, it suggests the feature patterns are meaningful. This is not the final prediction model; it is an interpretation tool that makes high-dimensional clinical data easier to understand.",
            "plot_pca_projection(ctx)",
        ),
    )


def write_markdown_guide(ctx: Context) -> None:
    guide_path = FIGURE_DIR / "PPT_SLIDE_GUIDE.md"
    lines = [
        "# PPT Visualization Slide Guide",
        "",
        "Generated by `Python_Scripts/ppt_visualization_generator.py`.",
        "",
        "## How To Re-run",
        "",
        "```bash",
        "cd \"/Volumes/ExternalAI/Prediction_System_New\"",
        "source \"/Volumes/ExternalAI/miniforge3./bin/activate\" ai311",
        "python Python_Scripts/ppt_visualization_generator.py",
        "```",
        "",
        "## Common Python Setup",
        "",
        "Each chart is implemented as an individual function in `ppt_visualization_generator.py`.",
        "",
        "```python",
        "from pathlib import Path",
        "from Python_Scripts.ppt_visualization_generator import load_project_data",
        "ctx = load_project_data(Path('.'))",
        "```",
        "",
    ]

    for idx, slide in enumerate(ctx.slides, 1):
        lines.extend(
            [
                f"## {idx}. {slide.title}",
                "",
                f"**Image:** `{slide.filename}`",
                "",
                "### Code Block",
                "",
                "```python",
                "from pathlib import Path",
                f"from Python_Scripts.ppt_visualization_generator import load_project_data, {slide.code_call.split('(')[0]}",
                "ctx = load_project_data(Path('.'))",
                slide.code_call,
                "```",
                "",
                "### Slide Table",
                "",
                slide.table,
                "",
                "### Bullet Points",
                "",
            ]
        )
        lines.extend([f"- {bullet}" for bullet in slide.bullets])
        lines.extend(["", "### Presenter Script", "", slide.script, ""])

    guide_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {guide_path}")


def run_all() -> None:
    configure_style()
    ctx = load_project_data(PROJECT_ROOT)
    plot_pairplot(ctx)
    plot_boxplots(ctx)
    plot_risk_distribution_by_age(ctx)
    plot_confusion_matrices(ctx)
    plot_precision_recall_curves(ctx)
    plot_risk_pyramid(ctx)
    plot_feature_importance_heatmap(ctx)
    plot_cross_validation_boxplots(ctx)
    plot_learning_curve(ctx)
    plot_pca_projection(ctx)
    write_markdown_guide(ctx)


if __name__ == "__main__":
    run_all()
