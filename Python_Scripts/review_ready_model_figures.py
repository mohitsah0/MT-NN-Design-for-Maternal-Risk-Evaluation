#!/usr/bin/env python3
"""Generate reviewer-ready five-model comparison figures for PPT/manuscript.

Outputs are saved to:
  Output_Analysis/Review_Ready_Figures/

The script uses the cleaned feature matrix from Part 1, so leakage/identity
columns removed during preprocessing are not used as model inputs.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

warnings.filterwarnings("ignore")


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "Output_Analysis"
FIGURE_DIR = OUTPUT_DIR / "Review_Ready_Figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TEAL = "#0B6E69"
DEEP_TEAL = "#004F4A"
CORAL = "#EF6F61"
GOLD = "#F2B84B"
BLUE = "#2F80ED"
PURPLE = "#7C6FF6"
GRAY = "#6B7280"
SOFT_GRAY = "#F3F6F8"

MODEL_COLORS = {
    "Neural Network / MLP": PURPLE,
    "Random Forest": TEAL,
    "Gradient Boosting": GOLD,
    "SVR/SVM": BLUE,
    "Linear/Logistic Regression": CORAL,
}


def configure_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.size": 13,
            "axes.titlesize": 17,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
            "axes.edgecolor": "#D5DADF",
            "axes.linewidth": 0.8,
            "grid.color": "#E5E7EB",
        }
    )


def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D5DADF")
    ax.spines["bottom"].set_color("#D5DADF")


def add_caption(fig: plt.Figure, caption: str) -> None:
    fig.text(
        0.01,
        0.01,
        f"Caption: {caption}",
        ha="left",
        va="bottom",
        fontsize=11,
        color="#374151",
        wrap=True,
    )


def save(fig: plt.Figure, filename: str, caption: str) -> None:
    add_caption(fig, caption)
    fig.tight_layout(rect=[0, 0.055, 1, 1])
    path = FIGURE_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {path}")


def load_data():
    X = pd.read_csv(OUTPUT_DIR / "processed_features.csv")
    y_risk = pd.read_csv(OUTPUT_DIR / "risk_percentage.csv").iloc[:, 0]
    y_abortion = pd.read_csv(OUTPUT_DIR / "abortion_prediction.csv").iloc[:, 0].astype(int)
    y_mortality = pd.read_csv(OUTPUT_DIR / "maternal_mortality_prediction.csv").iloc[:, 0].astype(int)

    split = train_test_split(
        X,
        y_risk,
        y_abortion,
        y_mortality,
        test_size=0.2,
        random_state=42,
        stratify=y_mortality,
    )
    (
        X_train,
        X_test,
        y_risk_train,
        y_risk_test,
        y_abort_train,
        y_abort_test,
        y_mort_train,
        y_mort_test,
    ) = split

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return (
        X,
        X_train_scaled,
        X_test_scaled,
        y_risk_train,
        y_risk_test,
        y_abort_train,
        y_abort_test,
        y_mort_train,
        y_mort_test,
    )


def regression_models():
    return {
        "Neural Network / MLP": MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            max_iter=500,
            learning_rate_init=0.001,
            random_state=42,
            early_stopping=True,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=220,
            max_depth=16,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=220,
            learning_rate=0.05,
            random_state=42,
        ),
        "SVR/SVM": SVR(kernel="rbf", C=100, gamma="scale"),
        "Linear/Logistic Regression": Ridge(alpha=1.0),
    }


def classification_models():
    return {
        "Neural Network / MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            max_iter=500,
            learning_rate_init=0.001,
            random_state=42,
            early_stopping=True,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=220,
            max_depth=16,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=220,
            learning_rate=0.05,
            random_state=42,
        ),
        "SVR/SVM": SVC(kernel="rbf", probability=True, C=10, random_state=42),
        "Linear/Logistic Regression": LogisticRegression(
            max_iter=1200,
            class_weight="balanced",
            random_state=42,
        ),
    }


def best_threshold(y_true, probabilities, beta: float = 2.0):
    rows = []
    for threshold in np.linspace(0.05, 0.95, 181):
        y_pred = (probabilities >= threshold).astype(int)
        rows.append(
            {
                "threshold": threshold,
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "f2": fbeta_score(y_true, y_pred, beta=beta, zero_division=0),
                "predicted_positive": int(y_pred.sum()),
            }
        )
    frame = pd.DataFrame(rows)
    return frame, frame.loc[frame["f2"].idxmax()].to_dict()


def evaluate_regression(X_train, X_test, y_train, y_test):
    rows = []
    fitted = {}
    for name, model in regression_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append(
            {
                "model": name,
                "r2": r2_score(y_test, pred),
                "mae": mean_absolute_error(y_test, pred),
                "rmse": mean_squared_error(y_test, pred, squared=False),
            }
        )
        fitted[name] = model
    return pd.DataFrame(rows), fitted


def evaluate_classification(X_train, X_test, y_train, y_test, task_name):
    metric_rows = []
    threshold_rows = []
    fitted = {}

    for name, model in classification_models().items():
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]
        default_pred = (probabilities >= 0.5).astype(int)
        cm = confusion_matrix(y_test, default_pred)
        tn, fp, fn, tp = cm.ravel()
        threshold_frame, best = best_threshold(y_test, probabilities, beta=2.0)
        threshold_frame["task"] = task_name
        threshold_frame["model"] = name
        threshold_rows.append(threshold_frame)

        metric_rows.append(
            {
                "task": task_name,
                "model": name,
                "accuracy": accuracy_score(y_test, default_pred),
                "precision": precision_score(y_test, default_pred, zero_division=0),
                "recall_sensitivity": recall_score(y_test, default_pred, zero_division=0),
                "f1": f1_score(y_test, default_pred, zero_division=0),
                "f2": fbeta_score(y_test, default_pred, beta=2, zero_division=0),
                "roc_auc": roc_auc_score(y_test, probabilities),
                "pr_auc": average_precision_score(y_test, probabilities),
                "best_f2_threshold": best["threshold"],
                "best_f2": best["f2"],
                "best_f2_precision": best["precision"],
                "best_f2_recall": best["recall"],
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "predicted_positive": int(default_pred.sum()),
            }
        )
        fitted[name] = {
            "model": model,
            "probabilities": probabilities,
            "predictions": default_pred,
            "confusion_matrix": cm,
        }

    return pd.DataFrame(metric_rows), pd.concat(threshold_rows, ignore_index=True), fitted


def plot_regression_metrics(regression_df: pd.DataFrame) -> None:
    df = regression_df.sort_values("r2", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    colors = [MODEL_COLORS[m] for m in df["model"]]

    sns.barplot(data=df, x="r2", y="model", palette=colors, ax=axes[0])
    axes[0].set_title("Risk Regression: R2")
    axes[0].set_xlabel("R2 score")
    axes[0].set_ylabel("")
    axes[0].set_xlim(0, 1)

    sns.barplot(data=df.sort_values("mae"), x="mae", y="model", palette=colors, ax=axes[1])
    axes[1].set_title("Risk Regression: MAE")
    axes[1].set_xlabel("Mean absolute error")
    axes[1].set_ylabel("")

    sns.barplot(data=df.sort_values("rmse"), x="rmse", y="model", palette=colors, ax=axes[2])
    axes[2].set_title("Risk Regression: RMSE")
    axes[2].set_xlabel("Root mean squared error")
    axes[2].set_ylabel("")

    for ax in axes:
        clean_axes(ax)
    save(
        fig,
        "review_01_five_model_risk_regression.png",
        "Five baseline model families were compared for continuous maternal risk prediction. Higher R2 and lower MAE/RMSE indicate better agreement with the reference risk score.",
    )


def plot_f1_f2_bars(metrics_df: pd.DataFrame) -> None:
    long = metrics_df.melt(
        id_vars=["task", "model"],
        value_vars=["f1", "f2"],
        var_name="metric",
        value_name="score",
    )
    long["metric"] = long["metric"].str.upper()
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), sharex=True)
    for ax, task in zip(axes, ["Abortion", "Mortality"]):
        data = long[long["task"] == task].sort_values("score", ascending=False)
        sns.barplot(data=data, x="score", y="model", hue="metric", ax=ax, palette=[TEAL, CORAL])
        ax.set_title(f"{task} Classification: F1 and F2")
        ax.set_xlabel("Score")
        ax.set_ylabel("")
        ax.set_xlim(0, 1)
        ax.legend(title="")
        clean_axes(ax)
    save(
        fig,
        "review_02_five_model_f1_f2_scores.png",
        "F1 balances precision and recall equally, while F2 gives more weight to sensitivity. F2 is useful in maternal screening because missing a true high-risk case is clinically costly.",
    )


def plot_auc_pr(metrics_df: pd.DataFrame) -> None:
    long = metrics_df.melt(
        id_vars=["task", "model"],
        value_vars=["roc_auc", "pr_auc"],
        var_name="metric",
        value_name="score",
    )
    long["metric"] = long["metric"].map({"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"})
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), sharex=True)
    for ax, task in zip(axes, ["Abortion", "Mortality"]):
        data = long[long["task"] == task].sort_values("score", ascending=False)
        sns.barplot(data=data, x="score", y="model", hue="metric", ax=ax, palette=[BLUE, GOLD])
        ax.set_title(f"{task} Classification: ROC-AUC and PR-AUC")
        ax.set_xlabel("Area under curve")
        ax.set_ylabel("")
        ax.set_xlim(0, 1)
        ax.legend(title="")
        clean_axes(ax)
    save(
        fig,
        "review_03_five_model_auc_pr_auc.png",
        "ROC-AUC measures ranking ability across thresholds. PR-AUC is more informative when positive high-risk cases are less frequent than low-risk cases.",
    )


def plot_curves(y_abort_test, y_mort_test, abortion_fitted, mortality_fitted) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    tasks = [
        ("Abortion", y_abort_test, abortion_fitted),
        ("Mortality", y_mort_test, mortality_fitted),
    ]

    for row, (task, y_true, fitted) in enumerate(tasks):
        for name, result in fitted.items():
            probabilities = result["probabilities"]
            fpr, tpr, _ = roc_curve(y_true, probabilities)
            precision, recall, _ = precision_recall_curve(y_true, probabilities)
            color = MODEL_COLORS[name]
            axes[row, 0].plot(
                fpr,
                tpr,
                color=color,
                linewidth=2,
                label=f"{name} AUC={roc_auc_score(y_true, probabilities):.2f}",
            )
            axes[row, 1].plot(
                recall,
                precision,
                color=color,
                linewidth=2,
                label=f"{name} AP={average_precision_score(y_true, probabilities):.2f}",
            )
        axes[row, 0].plot([0, 1], [0, 1], color=GRAY, linestyle="--")
        axes[row, 0].set_title(f"{task}: ROC Curves")
        axes[row, 0].set_xlabel("False positive rate")
        axes[row, 0].set_ylabel("True positive rate")
        axes[row, 0].legend(fontsize=8)
        axes[row, 1].set_title(f"{task}: Precision-Recall Curves")
        axes[row, 1].set_xlabel("Recall")
        axes[row, 1].set_ylabel("Precision")
        axes[row, 1].legend(fontsize=8)
        clean_axes(axes[row, 0])
        clean_axes(axes[row, 1])

    save(
        fig,
        "review_04_roc_pr_curves_all_models.png",
        "ROC and precision-recall curves show model discrimination across thresholds for both classification tasks. Precision-recall curves are emphasized for imbalanced clinical outcomes.",
    )


def plot_threshold(metrics_df: pd.DataFrame, threshold_df: pd.DataFrame) -> None:
    best_by_task = (
        metrics_df.sort_values("best_f2", ascending=False)
        .groupby("task", as_index=False)
        .head(1)
    )
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=True)

    for ax, task in zip(axes, ["Abortion", "Mortality"]):
        best_model = best_by_task[best_by_task["task"] == task]["model"].iloc[0]
        data = threshold_df[(threshold_df["task"] == task) & (threshold_df["model"] == best_model)]
        ax.plot(data["threshold"], data["f1"], color=TEAL, linewidth=3, label="F1")
        ax.plot(data["threshold"], data["f2"], color=CORAL, linewidth=3, label="F2")
        best_row = data.loc[data["f2"].idxmax()]
        ax.axvline(best_row["threshold"], color=GRAY, linestyle="--", linewidth=2)
        ax.scatter([best_row["threshold"]], [best_row["f2"]], color=CORAL, s=90, zorder=5)
        ax.set_title(f"{task}: Threshold Analysis ({best_model})")
        ax.set_xlabel("Probability threshold")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)
        ax.legend()
        clean_axes(ax)

    save(
        fig,
        "review_05_decision_threshold_f1_f2.png",
        "Decision-threshold analysis identifies the threshold that maximizes F2. Lower thresholds increase sensitivity, which is often preferred for field screening and early referral.",
    )


def plot_confusion_matrices(metrics_df: pd.DataFrame, abortion_fitted, mortality_fitted) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, task, fitted in [
        (axes[0], "Abortion", abortion_fitted),
        (axes[1], "Mortality", mortality_fitted),
    ]:
        best = (
            metrics_df[metrics_df["task"] == task]
            .sort_values("f2", ascending=False)
            .iloc[0]
        )
        model_name = best["model"]
        cm = fitted[model_name]["confusion_matrix"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues" if task == "Abortion" else "YlOrRd",
            cbar=False,
            ax=ax,
            xticklabels=["Low", "High"],
            yticklabels=["Low", "High"],
        )
        ax.set_title(f"{task}: Best F2 Model ({model_name})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    save(
        fig,
        "review_06_confusion_matrices_best_f2.png",
        "Confusion matrices summarize true positives, true negatives, false positives, and false negatives for the best F2 model in each classification task.",
    )


def write_caption_files(regression_df: pd.DataFrame, metrics_df: pd.DataFrame) -> None:
    regression_df.to_csv(OUTPUT_DIR / "review_five_model_regression_metrics.csv", index=False)
    metrics_df.to_csv(OUTPUT_DIR / "review_five_model_classification_metrics.csv", index=False)

    best_reg = regression_df.sort_values("r2", ascending=False).iloc[0]
    best_abort = metrics_df[metrics_df["task"] == "Abortion"].sort_values("f2", ascending=False).iloc[0]
    best_mort = metrics_df[metrics_df["task"] == "Mortality"].sort_values("f2", ascending=False).iloc[0]

    text = f"""# Review-Ready Figure Captions And Key Results

## Best Five-Model Results

| Task | Best Model | Key Metric | Value |
|---|---|---|---:|
| Risk regression | {best_reg['model']} | R2 | {best_reg['r2']:.3f} |
| Abortion classification | {best_abort['model']} | F2 | {best_abort['f2']:.3f} |
| Mortality classification | {best_mort['model']} | F2 | {best_mort['f2']:.3f} |

## PPT Figure Files

| File | Caption |
|---|---|
| `review_01_five_model_risk_regression.png` | Comparison of all five model families for continuous maternal risk prediction using R2, MAE, and RMSE. |
| `review_02_five_model_f1_f2_scores.png` | F1 and F2 comparison for abortion and mortality classification. F2 emphasizes sensitivity for high-risk screening. |
| `review_03_five_model_auc_pr_auc.png` | ROC-AUC and PR-AUC comparison for both classification tasks. |
| `review_04_roc_pr_curves_all_models.png` | ROC and precision-recall curves for all five model families. |
| `review_05_decision_threshold_f1_f2.png` | Threshold analysis showing how F1 and F2 change across probability thresholds. |
| `review_06_confusion_matrices_best_f2.png` | Confusion matrices for the best F2 model for each classification task. |
"""
    (FIGURE_DIR / "REVIEW_READY_FIGURE_CAPTIONS.md").write_text(text, encoding="utf-8")


def main() -> None:
    configure_style()
    (
        _X,
        X_train,
        X_test,
        y_risk_train,
        y_risk_test,
        y_abort_train,
        y_abort_test,
        y_mort_train,
        y_mort_test,
    ) = load_data()

    regression_df, regression_fitted = evaluate_regression(
        X_train, X_test, y_risk_train, y_risk_test
    )
    abortion_df, abortion_thresholds, abortion_fitted = evaluate_classification(
        X_train, X_test, y_abort_train, y_abort_test, "Abortion"
    )
    mortality_df, mortality_thresholds, mortality_fitted = evaluate_classification(
        X_train, X_test, y_mort_train, y_mort_test, "Mortality"
    )

    metrics_df = pd.concat([abortion_df, mortality_df], ignore_index=True)
    threshold_df = pd.concat([abortion_thresholds, mortality_thresholds], ignore_index=True)

    threshold_df.to_csv(OUTPUT_DIR / "review_five_model_threshold_metrics.csv", index=False)
    joblib.dump(
        {
            "regression": regression_fitted,
            "abortion": abortion_fitted,
            "mortality": mortality_fitted,
        },
        OUTPUT_DIR / "review_five_model_fitted_models.joblib",
    )

    plot_regression_metrics(regression_df)
    plot_f1_f2_bars(metrics_df)
    plot_auc_pr(metrics_df)
    plot_curves(y_abort_test, y_mort_test, abortion_fitted, mortality_fitted)
    plot_threshold(metrics_df, threshold_df)
    plot_confusion_matrices(metrics_df, abortion_fitted, mortality_fitted)
    write_caption_files(regression_df, metrics_df)
    print(f"Review-ready figures saved to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
