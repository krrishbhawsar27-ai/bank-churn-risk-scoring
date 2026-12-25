"""Phase 6 Pipeline: Retail Bank Customer Churn Prediction & Risk Scoring Dashboard."""

from __future__ import annotations

import json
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
    RISK_THRESHOLDS,
    SHAP_SUMMARY_PATH,
    TARGET_COLUMN,
)
from src.features import REQUIRED_INPUT_FEATURES
from src.scoring import (
    RETENTION_PLAYBOOK,
    explain_single_customer,
    load_scoring_pipeline,
    score_accounts,
)

st.set_page_config(
    page_title="Bank Customer Churn & Risk Scoring",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#F8F9FB",
        "surface": "#FFFFFF",
        "surface_alt": "#F3F4F6",
        "sidebar": "#FFFFFF",
        "text": "#111827",
        "text_body": "#374151",
        "text_muted": "#6B7280",
        "border": "#E5E7EB",
        "divider": "#F3F4F6",
        "grid": "#ECEFF3",
        "accent": "#1B365D",
        "steel": "#4A6B8A",
        "bar_muted": "#94A3B8",
        "low": "#15803D",
        "medium": "#B45309",
        "high": "#B91C1C",
        "gauge_low": "#ECFDF5",
        "gauge_med": "#FFFBEB",
        "gauge_high": "#FEF2F2",
        "axis_tick": "#6B7280",
    },
    "dark": {
        "bg": "#0E131A",
        "surface": "#151C26",
        "surface_alt": "#1C2532",
        "sidebar": "#121821",
        "text": "#F3F4F6",
        "text_body": "#D1D5DB",
        "text_muted": "#9CA3AF",
        "border": "#263140",
        "divider": "#1F2937",
        "grid": "#232D3B",
        "accent": "#60A5FA",
        "steel": "#5B8EC9",
        "bar_muted": "#64748B",
        "low": "#34D399",
        "medium": "#FBBF24",
        "high": "#F87171",
        "gauge_low": "#112A22",
        "gauge_med": "#2C2210",
        "gauge_high": "#2E1518",
        "axis_tick": "#9CA3AF",
    },
}

PRESET_PROFILES: dict[str, dict[str, Any]] = {
    "high": {
        "sim_geography": "Germany",
        "sim_gender": "Female",
        "sim_age": 48,
        "sim_credit_score": 640,
        "sim_tenure": 3,
        "sim_num_products": 3,
        "sim_balance": 125000.0,
        "sim_estimated_salary": 95000.0,
        "sim_has_cr_card": 1,
        "sim_is_active": 0,
    },
    "medium": {
        "sim_geography": "Germany",
        "sim_gender": "Male",
        "sim_age": 43,
        "sim_credit_score": 650,
        "sim_tenure": 4,
        "sim_num_products": 1,
        "sim_balance": 110000.0,
        "sim_estimated_salary": 100000.0,
        "sim_has_cr_card": 1,
        "sim_is_active": 0,
    },
    "low": {
        "sim_geography": "France",
        "sim_gender": "Male",
        "sim_age": 34,
        "sim_credit_score": 710,
        "sim_tenure": 6,
        "sim_num_products": 2,
        "sim_balance": 0.0,
        "sim_estimated_salary": 95000.0,
        "sim_has_cr_card": 1,
        "sim_is_active": 1,
    },
}


def get_palette(dark_mode: bool) -> dict[str, str]:
    """Return active Light or Dark institutional palette."""
    return PALETTES["dark" if dark_mode else "light"]


def get_tier_colors(palette: dict[str, str]) -> dict[str, str]:
    """Return theme-adjusted risk tier semantic colors."""
    return {
        "Low Risk": palette["low"],
        "Medium Risk": palette["medium"],
        "High Risk": palette["high"],
    }


def classify_tier(probability: float, low_max: float, high_min: float) -> str:
    """Assign risk tier against customizable probability cutoffs."""
    if probability < low_max:
        return "Low Risk"
    if probability < high_min:
        return "Medium Risk"
    return "High Risk"


def inject_styles(dark_mode: bool) -> dict[str, str]:
    """Apply restrained, flat institutional styling in Light or Dark mode."""
    p = get_palette(dark_mode)
    color_scheme = "dark" if dark_mode else "light"
    st.markdown(
        f"""
        <style>
        :root {{
            color-scheme: {color_scheme};
        }}
        footer {{visibility: hidden;}}
        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: {p["bg"]};
            color: {p["text"]};
        }}
        header[data-testid="stHeader"] {{
            background-color: {p["bg"]};
            border-bottom: 1px solid {p["divider"]};
        }}
        header[data-testid="stHeader"] svg,
        header[data-testid="stHeader"] button {{
            color: {p["text_body"]};
        }}
        .block-container {{
            padding-top: 4.35rem;
            padding-bottom: 2.75rem;
            max-width: 1360px;
        }}
        .stMarkdown, .stMarkdown p, .stMarkdown li, h1, h2, h3, h4,
        [data-testid="stSubheader"], label, [data-testid="stWidgetLabel"] p {{
            color: {p["text"]};
        }}
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
            color: {p["text_muted"]};
        }}
        /* Clean editorial header */
        .page-title {{
            font-size: 1.75rem;
            font-weight: 700;
            color: {p["text"]};
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.3;
        }}
        .page-subtitle {{
            font-size: 0.92rem;
            color: {p["text_muted"]};
            margin: 0.3rem 0 1.15rem 0;
            padding-bottom: 0.9rem;
            border-bottom: 1px solid {p["border"]};
        }}
        /* Flat KPI metrics */
        [data-testid="stMetric"] {{
            background: {p["surface"]};
            border: 1px solid {p["border"]};
            border-radius: 8px;
            padding: 0.85rem 1rem;
        }}
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {{
            font-size: 0.78rem;
            font-weight: 500;
            color: {p["text_muted"]};
        }}
        [data-testid="stMetricValue"] {{
            font-size: 1.5rem;
            font-weight: 700;
            color: {p["text"]};
            font-variant-numeric: tabular-nums;
        }}
        /* Quiet bordered panels */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: {p["surface"]};
            border: 1px solid {p["border"]} !important;
            border-radius: 8px !important;
        }}
        /* Underline tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 1.5rem;
            border-bottom: 1px solid {p["border"]};
            padding-bottom: 0;
            margin-bottom: 0.65rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            padding: 0.5rem 0.1rem 0.65rem 0.1rem;
            font-size: 0.92rem;
            font-weight: 500;
            color: {p["text_muted"]};
        }}
        .stTabs [aria-selected="true"] {{
            color: {p["accent"]} !important;
            font-weight: 600;
        }}
        .stTabs [data-baseweb="tab-highlight"] {{
            background-color: {p["accent"]} !important;
            height: 2px !important;
        }}
        /* Flat tier cards */
        .tier-summary {{
            background: {p["surface"]};
            border: 1px solid {p["border"]};
            border-radius: 8px;
            padding: 0.9rem 1.05rem;
            height: 100%;
        }}
        .tier-name {{
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.25rem;
        }}
        .tier-count {{
            font-size: 1.3rem;
            font-weight: 700;
            color: {p["text"]};
            font-variant-numeric: tabular-nums;
        }}
        .tier-meta {{
            font-size: 0.81rem;
            color: {p["text_muted"]};
            margin: 0.2rem 0 0.45rem 0;
        }}
        .tier-action {{
            font-size: 0.83rem;
            color: {p["text_body"]};
            line-height: 1.45;
        }}
        /* Ratio strip */
        .ratio-row {{
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 0.5rem;
            margin-top: 0.65rem;
        }}
        .ratio-item {{
            background: {p["surface"]};
            border: 1px solid {p["border"]};
            border-radius: 6px;
            padding: 0.5rem 0.55rem;
            text-align: center;
        }}
        .ratio-k {{
            font-size: 0.68rem;
            color: {p["text_muted"]};
            font-weight: 500;
        }}
        .ratio-v {{
            font-size: 0.95rem;
            color: {p["text"]};
            font-weight: 600;
            margin-top: 0.1rem;
            font-variant-numeric: tabular-nums;
        }}
        /* Risk badge */
        .risk-box {{
            background: {p["surface_alt"]};
            border: 1px solid {p["border"]};
            border-radius: 8px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.7rem;
        }}
        .whatif-box {{
            background: {p["surface_alt"]};
            border: 1px solid {p["border"]};
            border-radius: 6px;
            padding: 0.7rem 0.9rem;
            margin-top: 0.6rem;
            font-size: 0.85rem;
            color: {p["text_body"]};
        }}
        /* Sidebar styling */
        section[data-testid="stSidebar"], [data-testid="stSidebarContent"] {{
            background-color: {p["sidebar"]};
            border-right: 1px solid {p["border"]};
            color: {p["text"]};
        }}
        section[data-testid="stSidebar"] .stMarkdown p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span {{
            color: {p["text"]};
        }}
        .sidebar-heading {{
            font-size: 1rem;
            font-weight: 700;
            color: {p["text"]};
            margin: 0.25rem 0 0.1rem 0;
        }}
        .sidebar-sub {{
            font-size: 0.78rem;
            color: {p["text_muted"]};
            margin-bottom: 0.85rem;
        }}
        .sidebar-section-label {{
            font-size: 0.72rem;
            font-weight: 600;
            color: {p["text_muted"]};
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin: 0.1rem 0 0.35rem 0;
        }}
        .kv-row {{
            display: flex;
            justify-content: space-between;
            font-size: 0.84rem;
            padding: 0.28rem 0;
            border-bottom: 1px solid {p["divider"]};
            color: {p["text_body"]};
        }}
        .kv-val {{
            font-weight: 600;
            color: {p["text"]};
            font-variant-numeric: tabular-nums;
        }}
        /* Consistent input and widget surfaces across Light and Dark toggle */
        [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div {{
            background-color: {p["surface_alt"]} !important;
            border-color: {p["border"]} !important;
            color: {p["text"]} !important;
        }}
        input, textarea {{
            color: {p["text"]} !important;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {p["surface_alt"]} !important;
            border-color: {p["border"]} !important;
            color: {p["text_body"]} !important;
        }}
        [data-testid="stExpander"] {{
            background-color: {p["surface"]};
            border: 1px solid {p["border"]} !important;
            border-radius: 8px;
        }}
        .stButton > button[kind="secondary"], .stDownloadButton > button[kind="secondary"] {{
            background-color: {p["surface_alt"]};
            color: {p["text"]};
            border: 1px solid {p["border"]};
        }}
        .stButton > button[kind="secondary"]:hover, .stDownloadButton > button[kind="secondary"]:hover {{
            border-color: {p["accent"]};
            color: {p["accent"]};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return p


def style_chart(fig: go.Figure, palette: dict[str, str], height: int = 330) -> go.Figure:
    """Apply clean, understated editorial chart formatting matching Light/Dark mode."""
    fig.update_layout(
        height=height,
        paper_bgcolor=palette["surface"],
        plot_bgcolor=palette["surface"],
        font=dict(family="Segoe UI, Inter, sans-serif", color=palette["text_body"], size=12),
        title=dict(font=dict(size=13.5, color=palette["text"]), x=0.0, pad=dict(b=10)),
        margin=dict(l=14, r=14, t=46, b=24),
        xaxis=dict(
            gridcolor="rgba(0,0,0,0)",
            linecolor=palette["border"],
            zerolinecolor=palette["border"],
            tickfont=dict(color=palette["axis_tick"]),
            title_font=dict(color=palette["text_body"]),
        ),
        yaxis=dict(
            gridcolor=palette["grid"],
            linecolor="rgba(0,0,0,0)",
            zerolinecolor=palette["border"],
            tickfont=dict(color=palette["axis_tick"]),
            title_font=dict(color=palette["text_body"]),
        ),
        legend=dict(font=dict(color=palette["text_body"])),
    )
    return fig


def init_app_state() -> None:
    """Initialize simulator defaults and filter state once."""
    for key, val in PRESET_PROFILES["high"].items():
        if key not in st.session_state:
            st.session_state[key] = val

    if "dark_mode" not in st.session_state:
        default_dark = False
        try:
            if getattr(st.context, "theme", None) and getattr(st.context.theme, "type", None) == "dark":
                default_dark = True
        except Exception:
            default_dark = False
        st.session_state["dark_mode"] = default_dark

    if "flt_geo" not in st.session_state:
        st.session_state["flt_geo"] = ["France", "Germany", "Spain"]
    if "flt_prod" not in st.session_state:
        st.session_state["flt_prod"] = [1, 2, 3, 4]
    if "flt_active" not in st.session_state:
        st.session_state["flt_active"] = "All"
    if "flt_age" not in st.session_state:
        st.session_state["flt_age"] = (18, 92)
    if "thr_low" not in st.session_state:
        st.session_state["thr_low"] = float(RISK_THRESHOLDS["low_max"])
    if "thr_high" not in st.session_state:
        st.session_state["thr_high"] = float(RISK_THRESHOLDS["high_min"])


def apply_preset(preset_key: str) -> None:
    """Load an example customer profile into Tab 2 controls."""
    for key, val in PRESET_PROFILES[preset_key].items():
        st.session_state[key] = val


def reset_portfolio_filters() -> None:
    """Reset sidebar portfolio filters back to full 10,000-account defaults."""
    st.session_state["flt_geo"] = ["France", "Germany", "Spain"]
    st.session_state["flt_prod"] = [1, 2, 3, 4]
    st.session_state["flt_active"] = "All"
    st.session_state["flt_age"] = (18, 92)


def reset_thresholds() -> None:
    """Restore Phase 5 default tier thresholds."""
    st.session_state["thr_low"] = float(RISK_THRESHOLDS["low_max"])
    st.session_state["thr_high"] = float(RISK_THRESHOLDS["high_min"])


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


def render_risk_badge(tier: str, probability: float, palette: dict[str, str]) -> None:
    """Render a minimal flat risk classification card."""
    tier_colors = get_tier_colors(palette)
    color = tier_colors.get(tier, palette["accent"])
    st.markdown(
        f"""
        <div class="risk-box" style="border-left: 4px solid {color};">
            <div style="font-size:0.72rem;font-weight:600;text-transform:uppercase;letter-spacing:0.06em;color:{palette['text_muted']};">Risk Classification</div>
            <div style="font-size:1.45rem;font-weight:700;color:{color};margin:0.12rem 0;">{tier}</div>
            <div style="font-size:0.88rem;color:{palette['text_body']};">Calibrated exit probability: <strong style="color:{palette['text']};">{probability:.2%}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_risk_gauge(probability: float, tier: str, palette: dict[str, str], low_max: float, high_min: float) -> go.Figure:
    """Create a restrained semi-circular exit probability gauge."""
    pct = probability * 100.0
    accent = get_tier_colors(palette).get(tier, palette["accent"])
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 30, "color": palette["text"]}},
            title={"text": "Exit Probability", "font": {"size": 12.5, "color": palette["text_muted"]}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": palette["axis_tick"]},
                "bar": {"color": accent, "thickness": 0.24},
                "bgcolor": palette["surface"],
                "borderwidth": 1,
                "bordercolor": palette["border"],
                "steps": [
                    {"range": [0, low_max * 100.0], "color": palette["gauge_low"]},
                    {"range": [low_max * 100.0, high_min * 100.0], "color": palette["gauge_med"]},
                    {"range": [high_min * 100.0, 100], "color": palette["gauge_high"]},
                ],
            },
        )
    )
    fig.update_layout(height=210, margin=dict(l=18, r=18, t=36, b=8), paper_bgcolor=palette["surface"])
    return fig


def filter_portfolio_frames(
    raw_df: pd.DataFrame,
    ledger_df: pd.DataFrame,
    geos: list[str],
    products: list[int],
    active_opt: str,
    age_range: tuple[int, int],
    low_max: float,
    high_min: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter raw and ledger frames and re-tier probabilities using active thresholds."""

    def _mask(df: pd.DataFrame) -> pd.Series:
        m = (
            df["Geography"].isin(geos)
            & df["NumOfProducts"].isin(products)
            & df["Age"].between(age_range[0], age_range[1])
        )
        if active_opt == "Active":
            m = m & (df["IsActiveMember"] == 1)
        elif active_opt == "Inactive":
            m = m & (df["IsActiveMember"] == 0)
        return m

    raw_f = raw_df[_mask(raw_df)].copy()
    ledger_f = ledger_df[_mask(ledger_df)].copy()
    if not ledger_f.empty:
        ledger_f["Risk_Tier"] = [classify_tier(float(p), low_max, high_min) for p in ledger_f["Churn_Probability"]]
        ledger_f["Operational_Priority"] = [RETENTION_PLAYBOOK[t]["priority"] for t in ledger_f["Risk_Tier"]]
        ledger_f["Recommended_Action"] = [RETENTION_PLAYBOOK[t]["action"] for t in ledger_f["Risk_Tier"]]
    return raw_f, ledger_f


def render_tab1_overview(
    raw_df: pd.DataFrame,
    raw_total: int,
    metrics: dict[str, Any],
    ledger_df: pd.DataFrame,
    palette: dict[str, str],
    low_max: float,
    high_min: float,
) -> None:
    """Tab 1: Portfolio Overview."""
    if raw_df.empty or ledger_df.empty:
        st.warning("No accounts match the active sidebar portfolio filters. Adjust Geography, Products, or Age range.")
        return

    tier_colors = get_tier_colors(palette)
    total_customers = len(raw_df)
    total_churners = int(raw_df[TARGET_COLUMN].sum())
    baseline_pct = float(raw_df[TARGET_COLUMN].mean()) * 100.0
    high_df = ledger_df[ledger_df["Risk_Tier"] == "High Risk"]
    high_count = len(high_df)
    high_churners = int(high_df["Exited"].sum()) if "Exited" in high_df.columns else 0
    high_hit_pct = (high_churners / high_count * 100.0) if high_count else 0.0
    capture_pct = (high_churners / total_churners * 100.0) if total_churners else 0.0
    lift = (high_hit_pct / baseline_pct) if baseline_pct else 1.0
    final_m = metrics["final_model_test_metrics"]

    if total_customers < raw_total:
        st.info(
            f"Filtered view: showing **{total_customers:,}** of **{raw_total:,}** accounts "
            f"({total_customers / raw_total:.1%} of portfolio)."
        )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accounts in Scope", f"{total_customers:,}", f"{total_churners:,} historical exits", delta_color="off")
    k2.metric("Segment Churn Rate", f"{baseline_pct:.2f}%", f"Avg predicted {ledger_df['Churn_Probability'].mean() * 100:.2f}%", delta_color="off")
    k3.metric(
        "High-Risk Accounts",
        f"{high_count:,}",
        f"{high_count / total_customers:.1%} of scope ({high_hit_pct:.1f}% churn)",
        delta_color="inverse",
    )
    k4.metric(
        "Test ROC-AUC",
        f"{final_m['roc_auc']:.4f}",
        f"PR-AUC {final_m['pr_auc']:.4f} | Brier {final_m['brier_score']:.4f}",
        delta_color="off",
    )

    st.caption(
        f"The {high_count:,} High-Risk accounts ({high_count / total_customers:.2%} of scope) "
        f"contain {high_churners:,} of {total_churners:,} total exits ({capture_pct:.1f}%), a {lift:.1f}x lift "
        f"over the {baseline_pct:.2f}% segment baseline."
    )

    # Tier breakdown strip
    st.subheader("Risk Tier Summary & Retention Playbook")
    t_cols = st.columns(3)
    bands = {
        "Low Risk": f"P < {low_max:.2f}",
        "Medium Risk": f"{low_max:.2f} ≤ P < {high_min:.2f}",
        "High Risk": f"P ≥ {high_min:.2f}",
    }
    for col, tier in zip(t_cols, ["Low Risk", "Medium Risk", "High Risk"]):
        sub = ledger_df[ledger_df["Risk_Tier"] == tier]
        cnt = len(sub)
        share = cnt / total_customers * 100.0
        actual_rate = float(sub["Exited"].mean()) * 100.0 if ("Exited" in sub.columns and cnt) else 0.0
        color = tier_colors[tier]
        with col:
            st.markdown(
                f"""
                <div class="tier-summary" style="border-top: 3px solid {color};">
                    <div class="tier-name" style="color: {color};">{tier} &middot; {bands[tier]}</div>
                    <div class="tier-count">{cnt:,} <span style="font-size:0.86rem;font-weight:500;color:{palette['text_muted']};">({share:.1f}%)</span></div>
                    <div class="tier-meta">{RETENTION_PLAYBOOK[tier]['priority']} &middot; Realized churn {actual_rate:.2f}%</div>
                    <div class="tier-action">{RETENTION_PLAYBOOK[tier]['action']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    # Retention ROI Simulator
    st.subheader("Retention Campaign ROI Estimator")
    with st.container(border=True):
        r1, r2, r3, r4 = st.columns(4)
        target_cohort = r1.selectbox(
            "Target Cohort",
            options=["High Risk only", "High + Medium Risk"],
            key="roi_cohort",
        )
        avg_ltv = r2.number_input(
            "Avg Annual Value (€)",
            min_value=100,
            max_value=25000,
            value=1200,
            step=100,
            key="roi_ltv",
        )
        offer_cost = r3.number_input(
            "Intervention Cost (€)",
            min_value=0,
            max_value=2000,
            value=75,
            step=15,
            key="roi_cost",
        )
        save_rate_pct = r4.slider(
            "Expected Save Rate (%)",
            min_value=5,
            max_value=75,
            value=35,
            step=5,
            key="roi_save",
        )

        target_tiers = ["High Risk"] if target_cohort == "High Risk only" else ["High Risk", "Medium Risk"]
        cohort_df = ledger_df[ledger_df["Risk_Tier"].isin(target_tiers)]
        cohort_n = len(cohort_df)
        expected_churners = float(cohort_df["Churn_Probability"].sum()) if cohort_n else 0.0
        projected_saved = expected_churners * (save_rate_pct / 100.0)
        gross_saved_value = projected_saved * avg_ltv
        total_spend = cohort_n * offer_cost
        net_benefit = gross_saved_value - total_spend
        roi_pct = (net_benefit / total_spend * 100.0) if total_spend > 0 else 0.0

        m_roi1, m_roi2, m_roi3, m_roi4 = st.columns(4)
        m_roi1.metric("Targeted Accounts", f"{cohort_n:,}", f"{expected_churners:,.0f} expected exits", delta_color="off")
        m_roi2.metric("Projected Accounts Saved", f"{projected_saved:,.0f}", f"At {save_rate_pct}% campaign save rate", delta_color="off")
        m_roi3.metric("Campaign Spend", f"€{total_spend:,.0f}", f"€{offer_cost:,} per targeted account", delta_color="off")
        m_roi4.metric(
            "Net Retention Value",
            f"€{net_benefit:,.0f}",
            f"ROI {roi_pct:,.0f}% | Gross €{gross_saved_value:,.0f}",
            delta_color="normal" if net_benefit >= 0 else "inverse",
        )

    st.write("")

    # Model benchmark comparison (stacked cleanly so all 7 columns are readable with zero clipping)
    st.subheader("Model Benchmark (2,000-Account Test Set)")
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
            "Model": f"{metrics['winning_base_model']} ({metrics['winning_calibration_method'].title()} Cal.)",
            "ROC-AUC": final_m["roc_auc"],
            "PR-AUC": final_m["pr_auc"],
            "F1-Score": final_m["f1_score"],
            "Precision": final_m["precision"],
            "Recall": final_m["recall"],
            "Brier Score": final_m["brier_score"],
        }
    )
    bench_df = pd.DataFrame(rows)

    with st.container(border=True):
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
            color_discrete_map={
                "ROC-AUC": palette["accent"],
                "PR-AUC": palette["steel"],
                "F1-Score": palette["bar_muted"],
            },
            title="Test Discrimination & F1 Comparison",
        )
        fig_bench.update_traces(textposition="outside", textfont_size=11)
        fig_bench.update_layout(yaxis_range=[0, 1.08], legend=dict(orientation="h", y=1.12, x=0.0, title_text=""))
        st.plotly_chart(style_chart(fig_bench, palette, height=340), width="stretch")

        st.dataframe(
            bench_df,
            width="stretch",
            hide_index=True,
            column_config={
                "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
                "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                "F1-Score": st.column_config.NumberColumn(format="%.4f"),
                "Precision": st.column_config.NumberColumn(format="%.4f"),
                "Recall": st.column_config.NumberColumn(format="%.4f"),
                "Brier Score": st.column_config.NumberColumn(format="%.4f"),
            },
        )
        st.caption(
            "Lower Brier Score reflects stronger probability calibration. "
            f"Isotonic calibration reduced XGBoost test Brier error from 0.1350 to {final_m['brier_score']:.4f}."
        )

    # Portfolio segment charts
    st.subheader("Key Portfolio Segments & Global Drivers")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            geo_df = raw_df.groupby("Geography", as_index=False)[TARGET_COLUMN].agg(
                Customers="count", Churned="sum", Churn_Rate="mean"
            )
            geo_df["Churn Rate (%)"] = (geo_df["Churn_Rate"] * 100.0).round(2)
            fig_geo = px.bar(
                geo_df,
                x="Geography",
                y="Churn Rate (%)",
                text="Churn Rate (%)",
                hover_data=["Customers", "Churned"],
                title="Churn Rate by Geography",
            )
            fig_geo.update_traces(
                marker_color=[palette["steel"] if g != "Germany" else palette["high"] for g in geo_df["Geography"]],
                texttemplate="%{text:.2f}%",
                textposition="outside",
            )
            fig_geo.add_hline(
                y=baseline_pct,
                line_dash="dash",
                line_color=palette["text_muted"],
                annotation_text=f"Scope Baseline {baseline_pct:.2f}%",
                annotation_position="top right",
            )
            fig_geo.update_layout(yaxis_range=[0, max(geo_df["Churn Rate (%)"].max(), baseline_pct, 10) * 1.25])
            st.plotly_chart(style_chart(fig_geo, palette, height=310), width="stretch")

    with c2:
        with st.container(border=True):
            prod_df = raw_df.groupby("NumOfProducts", as_index=False)[TARGET_COLUMN].agg(
                Customers="count", Churned="sum", Churn_Rate="mean"
            )
            prod_df["Label"] = prod_df["NumOfProducts"].astype(str) + " product(s)"
            prod_df["Churn Rate (%)"] = (prod_df["Churn_Rate"] * 100.0).round(2)
            prod_color_map = {
                1: palette["medium"],
                2: palette["low"],
                3: palette["high"],
                4: palette["high"],
            }
            fig_prod = px.bar(
                prod_df,
                x="Label",
                y="Churn Rate (%)",
                text="Churn Rate (%)",
                hover_data=["Customers", "Churned"],
                title="Churn Rate by Product Count",
            )
            fig_prod.update_traces(
                marker_color=[prod_color_map.get(int(n), palette["accent"]) for n in prod_df["NumOfProducts"]],
                texttemplate="%{text:.1f}%",
                textposition="outside",
            )
            fig_prod.update_layout(xaxis_title="", yaxis_range=[0, 118])
            st.plotly_chart(style_chart(fig_prod, palette, height=310), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            age_df = raw_df.copy()
            age_df["Status"] = age_df[TARGET_COLUMN].map({0: "Retained", 1: "Churned"})
            fig_age = px.histogram(
                age_df,
                x="Age",
                color="Status",
                nbins=30,
                barmode="overlay",
                opacity=0.65,
                color_discrete_map={"Retained": palette["steel"], "Churned": palette["high"]},
                title="Age Distribution: Retained vs. Churned",
            )
            fig_age.update_layout(legend=dict(orientation="h", y=1.1, x=0.0, title_text=""))
            st.plotly_chart(style_chart(fig_age, palette, height=310), width="stretch")

    with c4:
        with st.container(border=True):
            shap_df = (
                pd.DataFrame(metrics["shap_global_feature_importance"])
                .head(10)
                .sort_values("mean_abs_shap", ascending=True)
            )
            fig_gshap = px.bar(
                shap_df,
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                text_auto=".3f",
                color_discrete_sequence=[palette["accent"]],
                title="Top 10 Global Feature Importance (Mean |SHAP|)",
            )
            fig_gshap.update_traces(textposition="outside")
            fig_gshap.update_layout(
                xaxis_title="Mean |SHAP Value|",
                yaxis_title="",
                xaxis_range=[0, shap_df["mean_abs_shap"].max() * 1.18],
            )
            st.plotly_chart(style_chart(fig_gshap, palette, height=310), width="stretch")

    # Flagged Account Explorer
    st.subheader("Portfolio Risk Ledger Explorer")
    with st.container(border=True):
        ex1, ex2, ex3, ex4 = st.columns([1.2, 1.1, 0.8, 0.7])
        ex_tiers = ex1.multiselect(
            "Ledger Risk Tiers",
            options=["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk"],
            key="exp_tiers",
        )
        ex_search = ex2.text_input("Search ID, Surname, or Driver", value="", key="exp_search")
        ex_sort = ex3.selectbox(
            "Sort By",
            options=["Churn_Probability", "Balance", "Age", "EstimatedSalary"],
            index=0,
            key="exp_sort",
        )
        ex_limit = ex4.selectbox("Rows Shown", options=[25, 50, 100, 250], index=0, key="exp_limit")

        exp_df = ledger_df[ledger_df["Risk_Tier"].isin(ex_tiers)].copy()
        if ex_search.strip():
            q = ex_search.strip().lower()
            s_cols = [c for c in ["CustomerId", "Surname", "Geography", "Top_Risk_Factor"] if c in exp_df.columns]
            mask = pd.Series(False, index=exp_df.index)
            for col in s_cols:
                mask = mask | exp_df[col].astype(str).str.lower().str.contains(q, na=False, regex=False)
            exp_df = exp_df[mask].copy()

        exp_df = exp_df.sort_values(by=ex_sort, ascending=False).reset_index(drop=True)
        display_cols = [
            c
            for c in [
                "CustomerId",
                "Surname",
                "Geography",
                "Age",
                "NumOfProducts",
                "IsActiveMember",
                "Balance",
                "Churn_Probability",
                "Risk_Tier",
                "Top_Risk_Factor",
                "Recommended_Action",
            ]
            if c in exp_df.columns
        ]

        if exp_df.empty:
            st.warning("No ledger accounts match the current tier or search criteria.")
        else:
            st.dataframe(
                exp_df[display_cols].head(ex_limit),
                width="stretch",
                hide_index=True,
                column_config={
                    "Balance": st.column_config.NumberColumn(format="€%.2f"),
                    "Churn_Probability": st.column_config.ProgressColumn(
                        "Churn Probability", format="%.2f", min_value=0.0, max_value=1.0
                    ),
                },
            )
            st.caption(f"Displaying top {min(len(exp_df), ex_limit):,} of {len(exp_df):,} matching accounts.")

        st.download_button(
            label="Download Filtered Risk Ledger CSV",
            data=exp_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_portfolio_risk_ledger.csv",
            mime="text/csv",
            disabled=exp_df.empty,
            key="dl_portfolio_ledger",
        )

    if SHAP_SUMMARY_PATH.exists():
        with st.expander("Global SHAP beeswarm plot (outputs/shap_summary.png)"):
            st.image(str(SHAP_SUMMARY_PATH), caption="Held-out test set TreeSHAP distribution", width=760)


def render_tab2_simulator(pipeline: Any, palette: dict[str, str], low_max: float, high_min: float) -> None:
    """Tab 2: Single Customer Risk Simulator."""
    st.subheader("Single Customer Risk Simulator")
    st.caption("Select an example profile or adjust customer attributes to estimate exit risk, feature drivers, and intervention impact.")

    p1, p2, p3, _ = st.columns([1.0, 1.0, 1.0, 2.2])
    p1.button("High risk example", on_click=apply_preset, args=("high",), width="stretch")
    p2.button("Medium risk example", on_click=apply_preset, args=("medium",), width="stretch")
    p3.button("Low risk example", on_click=apply_preset, args=("low",), width="stretch")

    st.write("")
    col_inputs, col_result = st.columns([1.0, 1.15], gap="large")

    with col_inputs:
        with st.container(border=True):
            st.markdown("**Customer Attributes**")
            c_a, c_b = st.columns(2)
            with c_a:
                geography = st.selectbox("Geography", options=["France", "Germany", "Spain"], key="sim_geography")
                gender = st.selectbox("Gender", options=["Female", "Male"], key="sim_gender")
                age = st.slider("Age (years)", min_value=18, max_value=92, step=1, key="sim_age")
                credit_score = st.slider("Credit Score", min_value=350, max_value=850, step=5, key="sim_credit_score")
                tenure = st.slider("Tenure (years)", min_value=0, max_value=10, step=1, key="sim_tenure")

            with c_b:
                num_products = st.selectbox("Number of Products", options=[1, 2, 3, 4], key="sim_num_products")
                balance = st.number_input("Balance (€)", min_value=0.0, max_value=300000.0, step=1000.0, key="sim_balance")
                estimated_salary = st.number_input(
                    "Estimated Salary (€)", min_value=0.0, max_value=250000.0, step=1000.0, key="sim_estimated_salary"
                )
                has_cr_card = st.selectbox(
                    "Credit Card Holder",
                    options=[1, 0],
                    format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
                    key="sim_has_cr_card",
                )
                is_active = st.selectbox(
                    "Active Member",
                    options=[1, 0],
                    format_func=lambda v: "Active (1)" if v == 1 else "Inactive (0)",
                    key="sim_is_active",
                )

        bal_sal = balance / (estimated_salary + 1.0)
        ten_age = tenure / age if age > 0 else 0.0
        zero_bal = 1 if balance == 0 else 0
        eng_score = int(is_active) + int(has_cr_card)
        prod_ten = num_products / (tenure + 1.0)

        st.markdown(
            f"""
            <div style="font-size:0.78rem;font-weight:600;color:{palette['text_muted']};margin-top:0.8rem;">Derived Model Features</div>
            <div class="ratio-row">
                <div class="ratio-item"><div class="ratio-k">Bal / Salary</div><div class="ratio-v">{bal_sal:.2f}</div></div>
                <div class="ratio-item"><div class="ratio-k">Tenure / Age</div><div class="ratio-v">{ten_age:.2f}</div></div>
                <div class="ratio-item"><div class="ratio-k">Zero Balance</div><div class="ratio-v">{'Yes' if zero_bal else 'No'}</div></div>
                <div class="ratio-item"><div class="ratio-k">Engagement</div><div class="ratio-v">{eng_score}/2</div></div>
                <div class="ratio-item"><div class="ratio-k">Prod / Tenure</div><div class="ratio-v">{prod_ten:.2f}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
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
    active_tier = classify_tier(result["churn_probability"], low_max, high_min)
    active_playbook = RETENTION_PLAYBOOK[active_tier]

    # What-if intervention simulation (activate member + optimize product bundle to 2)
    whatif_payload = input_payload.copy()
    changes: list[str] = []
    if int(is_active) == 0:
        whatif_payload["IsActiveMember"] = 1
        changes.append("Activate member status")
    if int(num_products) != 2:
        whatif_payload["NumOfProducts"] = 2
        changes.append("Restructure bundle to 2 products")
    whatif_prob = float(pipeline.predict_proba(whatif_payload)[:, 1][0]) if changes else result["churn_probability"]
    delta_pp = (whatif_prob - result["churn_probability"]) * 100.0

    with col_result:
        with st.container(border=True):
            g_col, b_col = st.columns([0.95, 1.1])
            with g_col:
                st.plotly_chart(
                    build_risk_gauge(result["churn_probability"], active_tier, palette, low_max, high_min),
                    width="stretch",
                )
            with b_col:
                render_risk_badge(active_tier, result["churn_probability"], palette)
                m1, m2 = st.columns(2)
                m1.metric("Priority", active_playbook["priority"])
                m2.metric("Top Driver", result["top_risk_factor"])

            st.caption(f"**Recommended Action:** {active_playbook['action']}")

            if changes:
                whatif_tier = classify_tier(whatif_prob, low_max, high_min)
                st.markdown(
                    f"""
                    <div class="whatif-box">
                        <strong>What-If Retention Simulation</strong> ({' + '.join(changes)}):
                        Risk shifts from <strong>{result['churn_probability']:.2%}</strong> to
                        <strong>{whatif_prob:.2%}</strong> ({delta_pp:+.1f} pp &rarr; {whatif_tier}).
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.write("")
        with st.container(border=True):
            drivers_df = pd.DataFrame(result["top_drivers"]).sort_values("shap_value", ascending=True)
            fig_shap = go.Figure(
                go.Bar(
                    x=drivers_df["shap_value"],
                    y=drivers_df["label"],
                    orientation="h",
                    marker_color=[palette["high"] if val > 0 else palette["low"] for val in drivers_df["shap_value"]],
                    text=[f"{val:+.3f}" for val in drivers_df["shap_value"]],
                    textposition="outside",
                    hovertemplate="%{y}<br>SHAP: %{x:+.4f}<extra></extra>",
                )
            )
            fig_shap.add_vline(x=0, line_width=1, line_color=palette["text_muted"])
            max_abs = max(float(drivers_df["shap_value"].abs().max()), 0.1)
            fig_shap.update_layout(
                title="Local Feature Contributions (TreeSHAP)",
                xaxis_title="Impact on Exit Risk (+ raises risk, - lowers risk)",
                yaxis_title="",
                xaxis_range=[-max_abs * 1.28, max_abs * 1.28],
            )
            st.plotly_chart(style_chart(fig_shap, palette, height=285), width="stretch")


def render_tab3_batch(
    pipeline: Any,
    portfolio_df: pd.DataFrame,
    palette: dict[str, str],
    low_max: float,
    high_min: float,
) -> None:
    """Tab 3: Batch CSV Scoring."""
    tier_colors = get_tier_colors(palette)
    st.subheader("Batch CSV Scoring")
    st.caption("Upload a CSV containing the 10 customer input features to score accounts in bulk and export the retention ledger.")

    with st.container(border=True):
        col_up, col_tpl = st.columns([2.0, 1.0])
        with col_up:
            uploaded_file = st.file_uploader("Upload customer CSV", type=["csv"])
        with col_tpl:
            sample_csv_bytes = portfolio_df.head(50).to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download sample CSV (50 rows)",
                data=sample_csv_bytes,
                file_name="sample_bank_customers.csv",
                mime="text/csv",
                width="stretch",
            )
            use_sample_batch = st.checkbox("Use 200-account sample from dataset", value=False)

    batch_df: pd.DataFrame | None = None
    source_label = ""
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Could not read uploaded CSV file: {exc}")
            return
        source_label = uploaded_file.name
    elif use_sample_batch:
        batch_df = portfolio_df.head(200).copy()
        source_label = "200-account dataset sample"

    if batch_df is None:
        st.info("Upload a CSV file or select the 200-account sample option to generate batch risk scores.")
        return

    missing_cols = [col for col in REQUIRED_INPUT_FEATURES if col not in batch_df.columns]
    if missing_cols:
        st.error(f"Uploaded CSV is missing required columns: {missing_cols}")
        return

    with st.spinner("Scoring accounts and computing risk drivers..."):
        scored_batch = score_accounts(batch_df, pipeline=pipeline, sort_desc=True)

    scored_batch["Risk_Tier"] = [classify_tier(float(p), low_max, high_min) for p in scored_batch["Churn_Probability"]]
    scored_batch["Operational_Priority"] = [RETENTION_PLAYBOOK[t]["priority"] for t in scored_batch["Risk_Tier"]]
    scored_batch["Recommended_Action"] = [RETENTION_PLAYBOOK[t]["action"] for t in scored_batch["Risk_Tier"]]

    st.success(f"Scored {len(scored_batch):,} rows from {source_label} (Low < {low_max:.2f}, High ≥ {high_min:.2f}).")

    high_cnt = int((scored_batch["Risk_Tier"] == "High Risk").sum())
    med_cnt = int((scored_batch["Risk_Tier"] == "Medium Risk").sum())
    low_cnt = int((scored_batch["Risk_Tier"] == "Low Risk").sum())

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Rows Scored", f"{len(scored_batch):,}", f"Avg risk {scored_batch['Churn_Probability'].mean():.1%}", delta_color="off")
    b2.metric("High Risk", f"{high_cnt:,}", f"{high_cnt / len(scored_batch):.1%} of batch", delta_color="inverse")
    b3.metric("Medium Risk", f"{med_cnt:,}", f"{med_cnt / len(scored_batch):.1%} of batch", delta_color="off")
    b4.metric("Low Risk", f"{low_cnt:,}", f"{low_cnt / len(scored_batch):.1%} of batch", delta_color="normal")

    ch1, ch2 = st.columns(2)
    with ch1:
        with st.container(border=True):
            dist_df = pd.DataFrame(
                {"Risk_Tier": ["Low Risk", "Medium Risk", "High Risk"], "Accounts": [low_cnt, med_cnt, high_cnt]}
            )
            fig_donut = px.pie(
                dist_df,
                names="Risk_Tier",
                values="Accounts",
                hole=0.6,
                color="Risk_Tier",
                color_discrete_map=tier_colors,
                title="Batch Risk Tier Share",
            )
            fig_donut.update_traces(textinfo="label+percent")
            st.plotly_chart(style_chart(fig_donut, palette, height=280), width="stretch")

    with ch2:
        with st.container(border=True):
            factor_df = (
                scored_batch["Top_Risk_Factor"].astype(str).str.split(r" \(").str[0].value_counts().head(6).reset_index()
            )
            factor_df.columns = ["Driver", "Accounts"]
            factor_df = factor_df.sort_values("Accounts", ascending=True)
            fig_factors = px.bar(
                factor_df,
                x="Accounts",
                y="Driver",
                orientation="h",
                text="Accounts",
                color_discrete_sequence=[palette["accent"]],
                title="Primary Risk Drivers in Batch",
            )
            fig_factors.update_traces(textposition="outside")
            fig_factors.update_layout(xaxis_range=[0, max(factor_df["Accounts"]) * 1.2], yaxis_title="")
            st.plotly_chart(style_chart(fig_factors, palette, height=280), width="stretch")

    f1, f2, f3, f4 = st.columns([1.2, 0.9, 1.0, 0.75])
    with f1:
        tier_filter = st.multiselect(
            "Filter by Risk Tier",
            options=["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk", "Medium Risk", "Low Risk"],
            key="batch_tier_filter",
        )
    with f2:
        geo_opts = sorted(scored_batch["Geography"].dropna().astype(str).unique().tolist())
        geo_filter = st.multiselect(
            "Filter by Geography",
            options=geo_opts,
            default=geo_opts,
            key="batch_geo_filter",
        )
    with f3:
        search_query = st.text_input("Search CustomerId, Surname, or driver", value="", key="batch_search")
    with f4:
        st.write("")
        high_only = st.checkbox("High Risk accounts only", value=False, key="batch_high_only")

    active_tiers = ["High Risk"] if high_only else tier_filter
    filtered_df = scored_batch[
        scored_batch["Risk_Tier"].isin(active_tiers) & scored_batch["Geography"].astype(str).isin(geo_filter)
    ].copy()

    if search_query.strip():
        q = search_query.strip().lower()
        search_cols = [c for c in ["CustomerId", "Surname", "Geography", "Top_Risk_Factor"] if c in filtered_df.columns]
        mask = pd.Series(False, index=filtered_df.index)
        for col in search_cols:
            mask = mask | filtered_df[col].astype(str).str.lower().str.contains(q, na=False, regex=False)
        filtered_df = filtered_df[mask].copy()

    if filtered_df.empty:
        st.warning("No accounts match the selected risk tier filter.")

    st.dataframe(
        filtered_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Churn_Probability": st.column_config.ProgressColumn(
                "Churn Probability",
                help="Calibrated exit probability (0 to 1)",
                format="%.2f",
                min_value=0.0,
                max_value=1.0,
            ),
        },
    )

    st.download_button(
        label="Download Scored CSV Report",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="customer_risk_scores_scored.csv",
        mime="text/csv",
        type="primary",
        disabled=filtered_df.empty,
    )


def main() -> None:
    """Entrypoint for the Streamlit application."""
    init_app_state()

    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        st.error("Model artifacts are missing. Run `python run_all.py` or `python -m src.train` first.")
        st.stop()

    pipeline = get_pipeline()
    raw_df = get_portfolio_data()
    metrics = get_model_metrics()
    ledger_df = get_scored_ledger()
    final_m = metrics["final_model_test_metrics"]

    with st.sidebar:
        st.markdown('<div class="sidebar-heading">Churn Risk Scoring</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-sub">Retail Banking Portfolio Analytics</div>', unsafe_allow_html=True)

        dark_mode = st.toggle("Dark mode", key="dark_mode")
        palette = inject_styles(dark_mode)
        tier_colors = get_tier_colors(palette)

        st.divider()
        st.markdown('<div class="sidebar-section-label">Portfolio Filters (Overview)</div>', unsafe_allow_html=True)
        geos = st.multiselect(
            "Geography",
            options=["France", "Germany", "Spain"],
            key="flt_geo",
        )
        products = st.multiselect(
            "Products Held",
            options=[1, 2, 3, 4],
            key="flt_prod",
        )
        active_opt = st.radio(
            "Member Activity",
            options=["All", "Active", "Inactive"],
            horizontal=True,
            key="flt_active",
        )
        age_range = st.slider(
            "Age Range",
            min_value=18,
            max_value=92,
            key="flt_age",
        )
        st.button("Reset portfolio filters", on_click=reset_portfolio_filters, width="stretch")

        st.divider()
        with st.expander("Risk Tier Policy", expanded=False):
            low_max = st.slider(
                "Low Risk ceiling (< P)",
                min_value=0.10,
                max_value=0.50,
                step=0.05,
                key="thr_low",
            )
            high_min = st.slider(
                "High Risk floor (>= P)",
                min_value=0.50,
                max_value=0.90,
                step=0.05,
                key="thr_high",
            )
            if high_min <= low_max:
                high_min = min(0.90, round(low_max + 0.05, 2))
            st.button("Reset thresholds", on_click=reset_thresholds, width="stretch")

        st.markdown(
            f"""
            <div class="kv-row"><span><span style="color:{tier_colors['Low Risk']};">&#9632;</span> Low Risk</span><span class="kv-val">P &lt; {low_max:.2f}</span></div>
            <div class="kv-row"><span><span style="color:{tier_colors['Medium Risk']};">&#9632;</span> Medium Risk</span><span class="kv-val">{low_max:.2f} – {high_min:.2f}</span></div>
            <div class="kv-row" style="border-bottom:none;"><span><span style="color:{tier_colors['High Risk']};">&#9632;</span> High Risk</span><span class="kv-val">P &ge; {high_min:.2f}</span></div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown(
            f"""
            <div class="sidebar-section-label">Active Model</div>
            <div class="kv-row"><span>Algorithm</span><span class="kv-val">{metrics['winning_base_model']}</span></div>
            <div class="kv-row"><span>Calibration</span><span class="kv-val">{metrics['winning_calibration_method'].title()}</span></div>
            <div class="kv-row"><span>Test ROC-AUC</span><span class="kv-val">{final_m['roc_auc']:.4f}</span></div>
            <div class="kv-row"><span>Test PR-AUC</span><span class="kv-val">{final_m['pr_auc']:.4f}</span></div>
            <div class="kv-row"><span>Brier Score</span><span class="kv-val">{final_m['brier_score']:.4f}</span></div>
            <div class="kv-row" style="border-bottom:none;"><span>Opt. Threshold</span><span class="kv-val">{metrics['optimal_threshold']:.4f}</span></div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.caption("Dataset: European_Bank.csv (10,000 rows, FY 2025)\n\nSource: `app.py` / `src/scoring.py`")

    st.markdown(
        """
        <div class="page-title">European Bank — Customer Churn &amp; Risk Scoring</div>
        <div class="page-subtitle">Calibrated attrition modeling, TreeSHAP feature attribution, and retention tiering across 10,000 retail accounts.</div>
        """,
        unsafe_allow_html=True,
    )

    raw_filtered, ledger_filtered = filter_portfolio_frames(
        raw_df,
        ledger_df,
        geos=geos,
        products=products,
        active_opt=active_opt,
        age_range=age_range,
        low_max=low_max,
        high_min=high_min,
    )

    tab1, tab2, tab3 = st.tabs(
        ["Portfolio Overview", "Customer Simulator", "Batch Scoring"]
    )

    with tab1:
        render_tab1_overview(raw_filtered, len(raw_df), metrics, ledger_filtered, palette, low_max, high_min)
    with tab2:
        render_tab2_simulator(pipeline, palette, low_max, high_min)
    with tab3:
        render_tab3_batch(pipeline, raw_df, palette, low_max, high_min)


if __name__ == "__main__":
    main()
