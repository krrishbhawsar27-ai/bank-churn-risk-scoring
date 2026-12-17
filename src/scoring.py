"""Phase 5 Pipeline: Batch Risk Scoring, Tier Stratification & Retention Rules."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DATA_PATH,
    MODEL_PATH,
    OUTPUTS_DIR,
    PHASE5_SUMMARY_PATH,
    RISK_SCORES_PATH,
    RISK_THRESHOLDS,
    TARGET_COLUMN,
)
from src.train import extract_tree_shap_values

RETENTION_PLAYBOOK: dict[str, dict[str, str]] = {
    "Low Risk": {
        "priority": "Standard Monitoring",
        "action": (
            "Maintain automated digital newsletters and standard loyalty accrual; "
            "avoid unnecessary discount spend."
        ),
    },
    "Medium Risk": {
        "priority": "Proactive Digital Nudge",
        "action": (
            "Trigger personalized in-app product tips, cash-back activation prompts, "
            "or check-in reminders for inactive users."
        ),
    },
    "High Risk": {
        "priority": "Immediate Intervention",
        "action": (
            "Assign to Relationship Manager outbound queue; offer fee waivers, "
            "product restructuring (if 3+ products), or rate bonuses."
        ),
    },
}


def load_scoring_pipeline(model_path: Path = MODEL_PATH) -> Any:
    """Load the serialized scikit-learn churn prediction pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained pipeline not found at {model_path}. Run `python -m src.train` first."
        )
    return joblib.load(model_path)


def assign_risk_tier(probability: float) -> str:
    """Map calibrated churn probability to Low Risk, Medium Risk, or High Risk."""
    if probability < RISK_THRESHOLDS["low_max"]:
        return "Low Risk"
    if probability < RISK_THRESHOLDS["high_min"]:
        return "Medium Risk"
    return "High Risk"


def _format_driver_label(feature_name: str, raw_row: pd.Series, eng_row: pd.Series) -> str:
    """Convert transformed feature names into business-readable driver descriptions."""
    if feature_name == "Age":
        return f"Age ({int(raw_row['Age'])} yrs)"
    if feature_name == "NumOfProducts":
        return f"NumOfProducts ({int(raw_row['NumOfProducts'])})"
    if feature_name == "IsActiveMember":
        status = "Active" if int(raw_row["IsActiveMember"]) == 1 else "Inactive"
        return f"IsActiveMember ({status})"
    if feature_name == "HasCrCard":
        status = "Yes" if int(raw_row["HasCrCard"]) == 1 else "No"
        return f"HasCrCard ({status})"
    if feature_name == "Geography_Germany":
        return f"Geography ({raw_row['Geography']})"
    if feature_name == "Geography_Spain":
        return f"Geography ({raw_row['Geography']})"
    if feature_name == "Gender_Male":
        return f"Gender ({raw_row['Gender']})"
    if feature_name == "Balance":
        return f"Balance ({float(raw_row['Balance']):,.2f})"
    if feature_name == "EstimatedSalary":
        return f"EstimatedSalary ({float(raw_row['EstimatedSalary']):,.2f})"
    if feature_name == "CreditScore":
        return f"CreditScore ({int(raw_row['CreditScore'])})"
    if feature_name == "Tenure":
        return f"Tenure ({int(raw_row['Tenure'])} yrs)"
    if feature_name == "IsZeroBalance":
        return f"IsZeroBalance ({int(eng_row['IsZeroBalance'])})"
    if feature_name == "EngagementScore":
        return f"EngagementScore ({int(eng_row['EngagementScore'])}/2)"
    if feature_name in eng_row.index:
        return f"{feature_name} ({float(eng_row[feature_name]):.2f})"
    return feature_name


def compute_shap_contributions(pipeline: Any, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return engineered raw features and per-row SHAP contribution matrix."""
    feat_eng = pipeline.named_steps["feature_engineer"]
    preproc = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    df_engineered = feat_eng.transform(df)
    X_transformed = preproc.transform(df_engineered)
    shap_values = extract_tree_shap_values(classifier, X_transformed)
    shap_df = pd.DataFrame(shap_values, columns=X_transformed.columns, index=df.index)
    return df_engineered, shap_df


def get_top_risk_factors(
    raw_df: pd.DataFrame, eng_df: pd.DataFrame, shap_df: pd.DataFrame
) -> list[str]:
    """Identify each customer's primary risk-increasing SHAP driver."""
    feature_names = list(shap_df.columns)
    shap_matrix = shap_df.to_numpy()
    top_factors: list[str] = []

    for pos in range(len(raw_df)):
        row_shap = shap_matrix[pos]
        max_pos_idx = int(np.argmax(row_shap))
        # Prefer the strongest risk-increasing factor; fall back to highest magnitude driver
        chosen_idx = max_pos_idx if row_shap[max_pos_idx] > 0 else int(np.argmax(np.abs(row_shap)))
        feat_name = feature_names[chosen_idx]
        label = _format_driver_label(feat_name, raw_df.iloc[pos], eng_df.iloc[pos])
        top_factors.append(label)

    return top_factors


def explain_single_customer(
    customer_df: pd.DataFrame, pipeline: Any | None = None, top_k: int = 6
) -> dict[str, Any]:
    """Score a single customer DataFrame and return probability, tier, action, and top SHAP drivers."""
    if pipeline is None:
        pipeline = load_scoring_pipeline()

    warnings.filterwarnings("ignore", category=UserWarning)
    prob = float(pipeline.predict_proba(customer_df)[:, 1][0])
    tier = assign_risk_tier(prob)
    playbook = RETENTION_PLAYBOOK[tier]

    eng_df, shap_df = compute_shap_contributions(pipeline, customer_df)
    raw_row = customer_df.iloc[0]
    eng_row = eng_df.iloc[0]
    shap_row = shap_df.iloc[0]

    drivers = []
    for feat, val in shap_row.items():
        drivers.append(
            {
                "feature": feat,
                "label": _format_driver_label(feat, raw_row, eng_row),
                "shap_value": round(float(val), 4),
                "direction": "Increases Churn Risk" if val >= 0 else "Reduces Churn Risk",
            }
        )
    drivers_sorted = sorted(drivers, key=lambda d: abs(d["shap_value"]), reverse=True)[:top_k]

    top_risk_factor = get_top_risk_factors(customer_df, eng_df, shap_df)[0]
    return {
        "churn_probability": round(prob, 4),
        "risk_tier": tier,
        "operational_priority": playbook["priority"],
        "recommended_action": playbook["action"],
        "top_risk_factor": top_risk_factor,
        "top_drivers": drivers_sorted,
    }


def score_accounts(
    df: pd.DataFrame, pipeline: Any | None = None, sort_desc: bool = True
) -> pd.DataFrame:
    """Score a customer DataFrame and attach Risk_Tier, Operational_Priority, Top_Risk_Factor, and Recommended_Action."""
    if pipeline is None:
        pipeline = load_scoring_pipeline()

    warnings.filterwarnings("ignore", category=UserWarning)
    probs = pipeline.predict_proba(df)[:, 1]
    eng_df, shap_df = compute_shap_contributions(pipeline, df)
    top_factors = get_top_risk_factors(df, eng_df, shap_df)

    tiers = [assign_risk_tier(float(p)) for p in probs]
    priorities = [RETENTION_PLAYBOOK[t]["priority"] for t in tiers]
    actions = [RETENTION_PLAYBOOK[t]["action"] for t in tiers]

    scored = df.copy()
    scored["Churn_Probability"] = np.round(probs, 4)
    scored["Risk_Tier"] = tiers
    scored["Operational_Priority"] = priorities
    scored["Top_Risk_Factor"] = top_factors
    scored["Recommended_Action"] = actions

    if sort_desc:
        scored = scored.sort_values(by="Churn_Probability", ascending=False).reset_index(drop=True)
    return scored


def run_phase5_scoring(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    output_csv_path: Path = RISK_SCORES_PATH,
    summary_json_path: Path = PHASE5_SUMMARY_PATH,
) -> dict[str, Any]:
    """Score all accounts in European_Bank.csv and export the complete retention ledger."""
    df = pd.read_csv(data_path)
    pipeline = load_scoring_pipeline(model_path)
    scored_df = score_accounts(df, pipeline=pipeline, sort_desc=True)

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(output_csv_path, index=False)

    tier_order = ["Low Risk", "Medium Risk", "High Risk"]
    tier_breakdown: list[dict[str, Any]] = []
    for tier in tier_order:
        subset = scored_df[scored_df["Risk_Tier"] == tier]
        entry: dict[str, Any] = {
            "risk_tier": tier,
            "operational_priority": RETENTION_PLAYBOOK[tier]["priority"],
            "account_count": int(len(subset)),
            "portfolio_share_pct": round(float(len(subset) / len(scored_df)) * 100.0, 2),
            "avg_predicted_prob": round(float(subset["Churn_Probability"].mean()), 4) if len(subset) > 0 else 0.0,
        }
        if TARGET_COLUMN in subset.columns and len(subset) > 0:
            entry["actual_churn_count"] = int(subset[TARGET_COLUMN].sum())
            entry["actual_churn_rate_pct"] = round(float(subset[TARGET_COLUMN].mean()) * 100.0, 2)
        tier_breakdown.append(entry)

    top_factor_counts = (
        scored_df.loc[scored_df["Risk_Tier"] == "High Risk", "Top_Risk_Factor"]
        .str.split(" \\(")
        .str[0]
        .value_counts()
        .head(8)
        .to_dict()
    )

    summary = {
        "phase": "Phase 5 - Risk Scoring Framework & Retention Rules",
        "status": "PASSED",
        "total_accounts_scored": int(len(scored_df)),
        "mean_churn_probability": round(float(scored_df["Churn_Probability"].mean()), 4),
        "tier_breakdown": tier_breakdown,
        "high_risk_top_factor_distribution": {str(k): int(v) for k, v in top_factor_counts.items()},
        "output_csv": str(output_csv_path),
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_phase5_scoring()
    print(json.dumps(result, indent=2))
