"""Phase 2 Pipeline: Exploratory Data Analysis & Business Hypothesis Validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    BASE_NUMERIC_FEATURES,
    DATA_PATH,
    EDA_PLOTS_DIR,
    EXPECTED_YEAR,
    PHASE2_SUMMARY_PATH,
    TARGET_COLUMN,
)

SEGMENT_COLUMNS = [
    "Geography",
    "NumOfProducts",
    "IsActiveMember",
    "Gender",
    "IsZeroBalance",
]
DIST_FEATURES = ["Age", "Balance", "CreditScore", "EstimatedSalary"]


def load_eda_dataframe(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load dataset and attach temporary IsZeroBalance helper column for EDA."""
    df = pd.read_csv(data_path)
    df["IsZeroBalance"] = (df["Balance"] == 0).astype(int)
    return df


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute complete dataset audit, segment churn rates, distributions, and correlations."""
    null_counts = {col: int(cnt) for col, cnt in df.drop(columns=["IsZeroBalance"]).isna().sum().items()}
    unique_years = sorted(int(y) for y in df["Year"].unique())

    segmented_churn: dict[str, list[dict[str, Any]]] = {}
    for col in SEGMENT_COLUMNS:
        grouped = (
            df.groupby(col, dropna=False)[TARGET_COLUMN]
            .agg(customers="count", churned="sum", churn_rate="mean")
            .reset_index()
        )
        records: list[dict[str, Any]] = []
        for _, row in grouped.iterrows():
            val = row[col]
            key = int(val) if isinstance(val, (np.integer, int)) else str(val)
            records.append(
                {
                    "segment": key,
                    "customers": int(row["customers"]),
                    "churned": int(row["churned"]),
                    "churn_rate_pct": round(float(row["churn_rate"]) * 100.0, 2),
                }
            )
        segmented_churn[col] = records

    cohort_distributions: dict[str, dict[str, dict[str, float]]] = {}
    for feat in DIST_FEATURES:
        cohort_distributions[feat] = {}
        for label_val, label_name in [(0, "retained"), (1, "churned")]:
            series = df.loc[df[TARGET_COLUMN] == label_val, feat]
            cohort_distributions[feat][label_name] = {
                "mean": round(float(series.mean()), 2),
                "median": round(float(series.median()), 2),
                "std": round(float(series.std()), 2),
                "min": round(float(series.min()), 2),
                "max": round(float(series.max()), 2),
            }

    corr_cols = BASE_NUMERIC_FEATURES + [TARGET_COLUMN]
    pearson_corr = df[corr_cols].corr(method="pearson")
    spearman_corr = df[corr_cols].corr(method="spearman")

    p_mat = pearson_corr.loc[BASE_NUMERIC_FEATURES, BASE_NUMERIC_FEATURES].abs().to_numpy(copy=True)
    s_mat = spearman_corr.loc[BASE_NUMERIC_FEATURES, BASE_NUMERIC_FEATURES].abs().to_numpy(copy=True)
    np.fill_diagonal(p_mat, 0.0)
    np.fill_diagonal(s_mat, 0.0)
    pred_pearson = pd.DataFrame(p_mat, index=BASE_NUMERIC_FEATURES, columns=BASE_NUMERIC_FEATURES)
    pred_spearman = pd.DataFrame(s_mat, index=BASE_NUMERIC_FEATURES, columns=BASE_NUMERIC_FEATURES)

    p_pair = pred_pearson.stack().idxmax()
    s_pair = pred_spearman.stack().idxmax()

    return {
        "audit": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1] - 1),
            "total_nulls": int(sum(null_counts.values())),
            "unique_years": unique_years,
            "is_year_constant_2025": unique_years == [EXPECTED_YEAR],
            "overall_churn_rate_pct": round(float(df[TARGET_COLUMN].mean()) * 100.0, 2),
            "retained_count": int((df[TARGET_COLUMN] == 0).sum()),
            "churned_count": int((df[TARGET_COLUMN] == 1).sum()),
        },
        "segmented_churn": segmented_churn,
        "cohort_distributions": cohort_distributions,
        "multicollinearity": {
            "max_predictor_pearson_abs": {
                "pair": list(p_pair),
                "value": round(float(pred_pearson.loc[p_pair]), 4),
            },
            "max_predictor_spearman_abs": {
                "pair": list(s_pair),
                "value": round(float(pred_spearman.loc[s_pair]), 4),
            },
            "target_pearson": {
                col: round(float(pearson_corr.loc[col, TARGET_COLUMN]), 4)
                for col in BASE_NUMERIC_FEATURES
            },
            "target_spearman": {
                col: round(float(spearman_corr.loc[col, TARGET_COLUMN]), 4)
                for col in BASE_NUMERIC_FEATURES
            },
        },
    }


def generate_eda_plots(df: pd.DataFrame, output_dir: Path = EDA_PLOTS_DIR) -> list[str]:
    """Generate and save high-resolution Phase 2 EDA visualizations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_paths: list[str] = []

    baseline_pct = float(df[TARGET_COLUMN].mean()) * 100.0
    label_maps = {
        "IsActiveMember": {0: "Inactive (0)", 1: "Active (1)"},
        "IsZeroBalance": {0: "Funded (>0)", 1: "Zero Balance (0)"},
    }

    # 1. Segmented churn rates across all 5 business dimensions
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=200)
    axes_flat = axes.flatten()
    for idx, col in enumerate(SEGMENT_COLUMNS):
        ax = axes_flat[idx]
        grouped = (
            df.groupby(col)[TARGET_COLUMN]
            .agg(customers="count", churn_rate="mean")
            .reset_index()
        )
        grouped["label"] = grouped[col].map(label_maps.get(col, {})) if col in label_maps else grouped[col].astype(str)
        grouped["churn_pct"] = grouped["churn_rate"] * 100.0

        bars = ax.bar(grouped["label"], grouped["churn_pct"], color="#1f4e79", alpha=0.88, edgecolor="#0f2c47")
        ax.axhline(baseline_pct, color="#c0392b", linestyle="--", linewidth=1.3, label=f"Baseline ({baseline_pct:.2f}%)")
        ax.set_title(f"Churn Rate by {col}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Churn Rate (%)")
        ax.set_ylim(0, max(grouped["churn_pct"].max() * 1.22, 35))
        ax.legend(loc="upper right", fontsize=8)

        for bar, (_, row) in zip(bars, grouped.iterrows()):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.2,
                f"{row['churn_pct']:.1f}%\n(n={int(row['customers'])})",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    axes_flat[-1].axis("off")
    fig.suptitle("European Bank Churn Rates by Key Business Segments", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p1 = output_dir / "01_segmented_churn_rates.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. Violin + box distribution plots (Retained vs. Churned)
    plot_df = df.copy()
    plot_df["Cohort"] = plot_df[TARGET_COLUMN].map({0: "Retained (0)", 1: "Churned (1)"})
    palette = {"Retained (0)": "#2e86ab", "Churned (1)": "#d95f02"}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=200)
    for ax, feat in zip(axes.flatten(), DIST_FEATURES):
        sns.violinplot(
            data=plot_df,
            x="Cohort",
            y=feat,
            hue="Cohort",
            palette=palette,
            inner=None,
            alpha=0.35,
            legend=False,
            ax=ax,
        )
        sns.boxplot(
            data=plot_df,
            x="Cohort",
            y=feat,
            width=0.22,
            showcaps=True,
            boxprops={"facecolor": "white", "zorder": 3},
            whiskerprops={"linewidth": 1.3},
            medianprops={"color": "#111111", "linewidth": 1.6},
            fliersize=2,
            ax=ax,
        )
        ax.set_title(f"{feat} Distribution: Retained vs. Churned", fontsize=11, fontweight="bold")
        ax.set_xlabel("")
    fig.suptitle("Continuous Feature Distributions by Churn Cohort (Violin + Box)", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p2 = output_dir / "02_distributions_violin_box.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p2))

    # 3. KDE overlays (Retained vs. Churned)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=200)
    for ax, feat in zip(axes.flatten(), DIST_FEATURES):
        sns.kdeplot(
            data=plot_df,
            x=feat,
            hue="Cohort",
            palette=palette,
            fill=True,
            common_norm=False,
            alpha=0.32,
            linewidth=2,
            ax=ax,
        )
        ax.set_title(f"{feat} Density Overlay (Retained vs. Churned)", fontsize=11, fontweight="bold")
    fig.suptitle("KDE Density Comparisons Across Churn Cohorts", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p3 = output_dir / "03_distributions_kde.png"
    fig.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p3))

    # 4. Pearson & Spearman correlation heatmaps
    corr_cols = BASE_NUMERIC_FEATURES + [TARGET_COLUMN]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5), dpi=200)
    for ax, method in zip(axes, ["pearson", "spearman"]):
        corr = df[corr_cols].corr(method=method)
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8},
            ax=ax,
        )
        ax.set_title(f"{method.capitalize()} Correlation Matrix", fontsize=12, fontweight="bold")
    fig.suptitle("Multicollinearity Check: Pearson vs. Spearman Correlations", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p4 = output_dir / "04_correlation_heatmaps.png"
    fig.savefig(p4, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p4))

    return saved_paths


def run_phase2_eda() -> dict[str, Any]:
    """Execute full Phase 2 EDA pipeline, save plots and JSON summary."""
    df = load_eda_dataframe()
    summary = compute_eda_summary(df)
    plots = generate_eda_plots(df)
    summary["generated_plots"] = plots
    PHASE2_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    PHASE2_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_phase2_eda()
    print(json.dumps(result, indent=2))
