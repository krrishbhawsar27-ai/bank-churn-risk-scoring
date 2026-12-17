"""Phase 6 Pipeline: Interactive Bank Customer Churn & Risk Scoring Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    DATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RISK_SCORES_PATH,
    SHAP_SUMMARY_PATH,
    TARGET_COLUMN,
)
from src.features import REQUIRED_INPUT_FEATURES
from src.scoring import (
    explain_single_customer,
    load_scoring_pipeline,
    score_accounts,
)

st.set_page_config(
    page_title="Bank Customer Churn & Risk Scoring",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

TIER_COLORS = {
    "Low Risk": "#1f9d55",
    "Medium Risk": "#e67e22",
    "High Risk": "#c0392b",
}


@st.cache_resource
def get_pipeline() -> Any:
    """Load and cache the calibrated churn pipeline."""
    return load_scoring_pipeline(MODEL_PATH)


@st.cache_data
def get_portfolio_data() -> pd.DataFrame:
    """Load the source European_Bank dataset."""
    return pd.read_csv(DATA_PATH)


@st.cache_data
def get_model_metrics() -> dict[str, Any]:
    """Load Phase 4 benchmark metrics JSON."""
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def get_scored_ledger() -> pd.DataFrame:
    """Load precomputed Phase 5 risk-scoring ledger."""
    if RISK_SCORES_PATH.exists():
        return pd.read_csv(RISK_SCORES_PATH)
    return score_accounts(get_portfolio_data(), pipeline=get_pipeline(), sort_desc=True)


def render_risk_badge(tier: str, probability: float) -> None:
    """Render a color-coded HTML risk badge for Tab 2."""
    color = TIER_COLORS.get(tier, "#34495e")
    st.markdown(
        f"""
        <div style="padding: 1rem 1.25rem; border-radius: 0.6rem; border-left: 6px solid {color}; background-color: rgba(128,128,128,0.08);">
            <div style="font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; opacity: 0.8;">Assigned Risk Tier</div>
            <div style="font-size: 1.65rem; font-weight: 700; color: {color}; margin: 0.15rem 0;">{tier}</div>
            <div style="font-size: 0.95rem;">Calibrated Exit Probability: <strong>{probability:.2%}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tab1_overview(
    raw_df: pd.DataFrame, metrics: dict[str, Any], ledger_df: pd.DataFrame
) -> None:
    """Tab 1: Executive Portfolio Overview."""
    total_customers = len(raw_df)
    baseline_churn_pct = float(raw_df[TARGET_COLUMN].mean()) * 100.0
    high_risk_count = int((ledger_df["Risk_Tier"] == "High Risk").sum())
    medium_risk_count = int((ledger_df["Risk_Tier"] == "Medium Risk").sum())
    final_metrics = metrics["final_model_test_metrics"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Customers", f"{total_customers:,}")
    k2.metric("Baseline Churn Rate", f"{baseline_churn_pct:.2f}%")
    k3.metric(
        "High-Risk Accounts (>= 65%)",
        f"{high_risk_count:,}",
        delta=f"{high_risk_count / total_customers:.1%} of portfolio",
        delta_color="inverse",
    )
    k4.metric(
        f"Champion ({metrics['winning_base_model']} + {metrics['winning_calibration_method'].title()})",
        f"ROC-AUC {final_metrics['roc_auc']:.4f}",
        delta=f"PR-AUC {final_metrics['pr_auc']:.4f}",
    )

    st.divider()

    # Model comparison benchmark chart + table
    st.subheader("Model Benchmark Comparison (Held-Out 2,000-Customer Test Set)")
    rows: list[dict[str, Any]] = []
    for model_name, res in metrics["candidate_models"].items():
        t_opt = res["test_optimal_f1"]
        rows.append(
            {
                "Model": model_name,
                "ROC-AUC": t_opt["roc_auc"],
                "PR-AUC": t_opt["pr_auc"],
                "F1-Score": t_opt["f1_score"],
                "Precision": t_opt["precision"],
                "Recall": t_opt["recall"],
                "Brier Score": t_opt["brier_score"],
            }
        )
    rows.append(
        {
            "Model": f"{metrics['winning_base_model']} ({metrics['winning_calibration_method'].title()} Calibrated)",
            "ROC-AUC": final_metrics["roc_auc"],
            "PR-AUC": final_metrics["pr_auc"],
            "F1-Score": final_metrics["f1_score"],
            "Precision": final_metrics["precision"],
            "Recall": final_metrics["recall"],
            "Brier Score": final_metrics["brier_score"],
        }
    )
    bench_df = pd.DataFrame(rows)

    col_chart, col_table = st.columns([1.25, 1.0])
    with col_chart:
        melted = bench_df.melt(
            id_vars="Model",
            value_vars=["ROC-AUC", "PR-AUC", "F1-Score"],
            var_name="Metric",
            value_name="Score",
        )
        fig_bench = px.bar(
            melted,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            text_auto=".3f",
            title="Test-Set Discrimination & F1 Across Candidate Pipelines",
        )
        fig_bench.update_layout(yaxis_range=[0, 1.0], legend_title_text="")
        st.plotly_chart(fig_bench, width="stretch")
    with col_table:
        st.dataframe(bench_df, width="stretch", hide_index=True)

    st.divider()

    # Portfolio segment charts: Geography, Product Count, Age
    st.subheader("Portfolio Churn Drivers (Geography, Age & Product Count)")
    c1, c2 = st.columns(2)

    with c1:
        geo_df = (
            raw_df.groupby("Geography", as_index=False)[TARGET_COLUMN]
            .agg(Customers="count", Churned="sum", Churn_Rate="mean")
        )
        geo_df["Churn Rate (%)"] = (geo_df["Churn_Rate"] * 100.0).round(2)
        fig_geo = px.bar(
            geo_df,
            x="Geography",
            y="Churn Rate (%)",
            color="Churn Rate (%)",
            color_continuous_scale="OrRd",
            text="Churn Rate (%)",
            hover_data=["Customers", "Churned"],
            title="Churn Rate by Geography",
        )
        fig_geo.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_geo.add_hline(y=baseline_churn_pct, line_dash="dash", line_color="#555")
        fig_geo.update_layout(yaxis_range=[0, max(geo_df["Churn Rate (%)"]) * 1.22], coloraxis_showscale=False)
        st.plotly_chart(fig_geo, width="stretch")

    with c2:
        prod_df = (
            raw_df.groupby("NumOfProducts", as_index=False)[TARGET_COLUMN]
            .agg(Customers="count", Churned="sum", Churn_Rate="mean")
        )
        prod_df["NumOfProducts"] = prod_df["NumOfProducts"].astype(str) + " Product(s)"
        prod_df["Churn Rate (%)"] = (prod_df["Churn_Rate"] * 100.0).round(2)
        fig_prod = px.bar(
            prod_df,
            x="NumOfProducts",
            y="Churn Rate (%)",
            color="Churn Rate (%)",
            color_continuous_scale="Reds",
            text="Churn Rate (%)",
            hover_data=["Customers", "Churned"],
            title="Churn Rate by Product Count (Non-Linear Attrition)",
        )
        fig_prod.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_prod.update_layout(yaxis_range=[0, 115], coloraxis_showscale=False)
        st.plotly_chart(fig_prod, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        age_plot_df = raw_df.copy()
        age_plot_df["Status"] = age_plot_df[TARGET_COLUMN].map({0: "Retained", 1: "Churned"})
        fig_age = px.histogram(
            age_plot_df,
            x="Age",
            color="Status",
            nbins=30,
            barmode="overlay",
            opacity=0.65,
            color_discrete_map={"Retained": "#2e86ab", "Churned": "#c0392b"},
            title="Customer Age Distribution: Retained vs. Churned",
        )
        st.plotly_chart(fig_age, width="stretch")

    with c4:
        tier_df = (
            ledger_df.groupby("Risk_Tier", as_index=False)
            .agg(
                Accounts=("CustomerId", "count"),
                Avg_Prob=("Churn_Probability", "mean"),
                Actual_Churn=("Exited", "mean"),
            )
        )
        tier_order = ["Low Risk", "Medium Risk", "High Risk"]
        tier_df["Risk_Tier"] = pd.Categorical(tier_df["Risk_Tier"], categories=tier_order, ordered=True)
        tier_df = tier_df.sort_values("Risk_Tier")
        tier_df["Realized Churn (%)"] = (tier_df["Actual_Churn"] * 100.0).round(2)
        fig_tier = px.bar(
            tier_df,
            x="Risk_Tier",
            y="Accounts",
            color="Risk_Tier",
            color_discrete_map=TIER_COLORS,
            text="Accounts",
            hover_data=["Avg_Prob", "Realized Churn (%)"],
            title=f"Risk Tier Stratification (Medium: {medium_risk_count:,} | High: {high_risk_count:,})",
        )
        fig_tier.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_tier.update_layout(yaxis_range=[0, max(tier_df["Accounts"]) * 1.18], showlegend=False)
        st.plotly_chart(fig_tier, width="stretch")

    if SHAP_SUMMARY_PATH.exists():
        with st.expander("View Global SHAP Feature Importance Plot (outputs/shap_summary.png)"):
            st.image(str(SHAP_SUMMARY_PATH), caption="Global SHAP Summary across Held-Out Test Set", width=760)


def render_tab2_simulator(pipeline: Any) -> None:
    """Tab 2: Single Customer Risk Simulator with real-time SHAP explanation."""
    st.subheader("Single Customer Risk Simulator")
    st.caption(
        "Adjust the 10 customer profile attributes below to compute real-time calibrated churn probability, "
        "risk tier assignment, retention playbook action, and SHAP feature drivers."
    )

    col_inputs, col_result = st.columns([1.05, 1.15])

    with col_inputs:
        c_a, c_b = st.columns(2)
        with c_a:
            geography = st.selectbox("Geography", options=["France", "Germany", "Spain"], index=1)
            gender = st.selectbox("Gender", options=["Female", "Male"], index=0)
            age = st.slider("Age (Years)", min_value=18, max_value=92, value=48, step=1)
            credit_score = st.slider("Credit Score", min_value=350, max_value=850, value=640, step=5)
            tenure = st.slider("Tenure (Years with Bank)", min_value=0, max_value=10, value=3, step=1)

        with c_b:
            num_products = st.selectbox("Number of Products", options=[1, 2, 3, 4], index=2)
            balance = st.number_input(
                "Account Balance (€)",
                min_value=0.0,
                max_value=300000.0,
                value=125000.0,
                step=1000.0,
            )
            estimated_salary = st.number_input(
                "Estimated Annual Salary (€)",
                min_value=0.0,
                max_value=250000.0,
                value=95000.0,
                step=1000.0,
            )
            has_cr_card = st.selectbox(
                "Has Credit Card?",
                options=[1, 0],
                format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
                index=0,
            )
            is_active = st.selectbox(
                "Is Active Member?",
                options=[1, 0],
                format_func=lambda v: "Active (1)" if v == 1 else "Inactive (0)",
                index=1,
            )

    input_payload = pd.DataFrame(
        [
            {
                "Geography": geography,
                "Gender": gender,
                "CreditScore": int(credit_score),
                "Age": int(age),
                "Tenure": int(tenure),
                "Balance": float(balance),
                "NumOfProducts": int(num_products),
                "HasCrCard": int(has_cr_card),
                "IsActiveMember": int(is_active),
                "EstimatedSalary": float(estimated_salary),
            }
        ]
    )

    result = explain_single_customer(input_payload, pipeline=pipeline, top_k=6)

    with col_result:
        render_risk_badge(result["risk_tier"], result["churn_probability"])

        m1, m2 = st.columns(2)
        m1.metric("Operational Priority", result["operational_priority"])
        m2.metric("Primary Risk Factor", result["top_risk_factor"])

        st.info(f"**Recommended Retention Action:** {result['recommended_action']}")

        drivers_df = pd.DataFrame(result["top_drivers"]).sort_values("shap_value", ascending=True)
        fig_shap = go.Figure(
            go.Bar(
                x=drivers_df["shap_value"],
                y=drivers_df["label"],
                orientation="h",
                marker_color=[
                    "#c0392b" if val > 0 else "#1f9d55" for val in drivers_df["shap_value"]
                ],
                text=[f"{val:+.3f}" for val in drivers_df["shap_value"]],
                textposition="outside",
            )
        )
        fig_shap.update_layout(
            title="Top Feature Drivers (SHAP Impact on Exit Risk)",
            xaxis_title="SHAP Contribution (+ increases risk, - reduces risk)",
            yaxis_title="",
            height=330,
            margin=dict(l=10, r=35, t=45, b=20),
        )
        st.plotly_chart(fig_shap, width="stretch")


def render_tab3_batch(pipeline: Any, portfolio_df: pd.DataFrame) -> None:
    """Tab 3: Batch CSV Scoring Engine."""
    st.subheader("Batch CSV Scoring Engine")
    st.caption(
        "Upload any customer CSV containing the required 10 schema fields (with or without Year, CustomerId, "
        "Surname, or Exited) to generate bulk calibrated risk scores and download the retention report."
    )

    col_up, col_tpl = st.columns([2.0, 1.0])
    with col_up:
        uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])
    with col_tpl:
        sample_csv_bytes = portfolio_df.head(50).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Sample Input CSV (50 rows)",
            data=sample_csv_bytes,
            file_name="sample_bank_customers.csv",
            mime="text/csv",
        )
        use_sample_batch = st.checkbox("Preview with 200-account portfolio sample", value=False)

    batch_df: pd.DataFrame | None = None
    source_label = ""
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        source_label = f"Uploaded file `{uploaded_file.name}`"
    elif use_sample_batch:
        batch_df = portfolio_df.head(200).copy()
        source_label = "Portfolio sample (200 accounts)"

    if batch_df is None:
        st.info("Upload a CSV file above or check **Preview with 200-account portfolio sample** to run batch scoring.")
        return

    missing_cols = [col for col in REQUIRED_INPUT_FEATURES if col not in batch_df.columns]
    if missing_cols:
        st.error(f"Uploaded CSV is missing required columns: {missing_cols}")
        return

    with st.spinner("Scoring accounts and computing per-customer SHAP risk drivers..."):
        scored_batch = score_accounts(batch_df, pipeline=pipeline, sort_desc=True)

    st.success(f"Scored **{len(scored_batch):,}** rows from {source_label}.")

    high_cnt = int((scored_batch["Risk_Tier"] == "High Risk").sum())
    med_cnt = int((scored_batch["Risk_Tier"] == "Medium Risk").sum())
    low_cnt = int((scored_batch["Risk_Tier"] == "Low Risk").sum())

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Rows Scored", f"{len(scored_batch):,}")
    b2.metric("High Risk (>= 0.65)", f"{high_cnt:,}")
    b3.metric("Medium Risk (0.30–0.65)", f"{med_cnt:,}")
    b4.metric("Low Risk (< 0.30)", f"{low_cnt:,}")

    tier_filter = st.multiselect(
        "Filter by Risk Tier",
        options=["High Risk", "Medium Risk", "Low Risk"],
        default=["High Risk", "Medium Risk", "Low Risk"],
    )
    high_only = st.checkbox("Show High Risk accounts only", value=False)
    active_tiers = ["High Risk"] if high_only else tier_filter

    filtered_df = scored_batch[scored_batch["Risk_Tier"].isin(active_tiers)].copy()
    st.dataframe(filtered_df, width="stretch", hide_index=True)

    st.download_button(
        label="Download Scored CSV Report",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="customer_risk_scores_scored.csv",
        mime="text/csv",
        type="primary",
    )


def main() -> None:
    """Entrypoint for the Streamlit application."""
    st.title("European Bank — Customer Churn Prediction & Risk Scoring")

    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        st.error("Model artifacts are missing. Run `python run_all.py` or `python -m src.train` first.")
        st.stop()

    pipeline = get_pipeline()
    raw_df = get_portfolio_data()
    metrics = get_model_metrics()
    ledger_df = get_scored_ledger()

    with st.sidebar:
        st.header("System Pipeline Status")
        st.write(f"**Champion Model:** `{metrics['winning_base_model']}`")
        st.write(f"**Calibration:** `{metrics['winning_calibration_method'].title()}`")
        st.write(f"**Test ROC-AUC:** `{metrics['final_model_test_metrics']['roc_auc']:.4f}`")
        st.write(f"**Test PR-AUC:** `{metrics['final_model_test_metrics']['pr_auc']:.4f}`")
        st.divider()
        st.subheader("Risk Tier Thresholds")
        st.write("- **Low Risk:** `P(Churn) < 0.30`")
        st.write("- **Medium Risk:** `0.30 <= P(Churn) < 0.65`")
        st.write("- **High Risk:** `P(Churn) >= 0.65`")

    tab1, tab2, tab3 = st.tabs(
        [
            "📊 Executive Portfolio Overview",
            "🎛️ Single Customer Risk Simulator",
            "📁 Batch CSV Scoring Engine",
        ]
    )

    with tab1:
        render_tab1_overview(raw_df, metrics, ledger_df)
    with tab2:
        render_tab2_simulator(pipeline)
    with tab3:
        render_tab3_batch(pipeline, raw_df)


if __name__ == "__main__":
    main()
