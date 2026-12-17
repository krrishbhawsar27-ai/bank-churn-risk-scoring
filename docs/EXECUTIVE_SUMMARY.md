# Executive Summary — Bank Customer Churn Predictive Modeling & Risk Scoring

## Business Context & Problem
Across a portfolio of **10,000 European retail banking customers** (`Year = 2025`), baseline annual attrition stands at **20.37%** (`2,037` churned accounts). Because acquiring a new banking client costs substantially more than retaining an existing account holder, the bank needs a proactive, explainable system to detect flight-risk customers early and target retention incentives efficiently without wasting discount spend on loyal accounts.

---

## Key Analytical Insights (EDA & SHAP Findings)
1. **Concentration in Germany:** German accounts churn at **32.44%** (`814 / 2,509`), roughly double France (**16.15%**) and Spain (**16.67%**).
2. **Product Bundling Anomaly:** Two-product customers form the retention sweet spot at **7.58%** churn (`348 / 4,590`), whereas single-product users churn at **27.71%**, 3-product users spike to **82.71%** (`220 / 266`), and 4-product users reach **100.00%** (`60 / 60`).
3. **Engagement & Demographics:** Inactive members churn at nearly twice the rate of active members (**26.85%** vs. **14.27%**), female accounts churn higher (**25.07%** vs. **16.46%**), and churned clients skew significantly older (mean **44.84** vs. **37.41** years) with higher balances (mean **91,108.54** vs. **72,745.30**).
4. **Top Global SHAP Risk Drivers:** `Age` (`0.8413`), `NumOfProducts` (`0.7770`), `IsActiveMember` (`0.3272`), `Gender` (`0.2630`), `Geography_Germany` (`0.2189`), `Balance` (`0.1577`), and engineered ratios `TenureToAgeRatio` (`0.1301`) and `BalanceToSalaryRatio` (`0.1246`).

---

## Modeling Rigor & Performance
- **Leakage-Free Pipeline:** Custom `BankFeatureEngineer` transformer + `ColumnTransformer` (`OneHotEncoder` + `RobustScaler`) fit strictly within an 80/20 stratified split (`8,000` train / `2,000` test) and 5-fold `StratifiedKFold`.
- **Champion Model:** **XGBoost (`scale_pos_weight=3.91`) with Isotonic Probability Calibration** outperformed Logistic Regression, Random Forest, and LightGBM:
  - **Test ROC-AUC:** `0.8632`
  - **Test PR-AUC:** `0.7169`
  - **Test F1-Score (optimal threshold `0.2729`):** `0.6216` (`Precision 0.5738`, `Recall 0.6781`)
  - **Test Brier Score:** `0.0995` (improved from `0.1350` uncalibrated; mean predicted risk `0.2042` vs. `0.2035` true test rate)

---

## Risk Stratification & Business ROI of Targeting High-Risk Accounts

| Risk Tier | Threshold | Accounts | Portfolio Share | Avg Predicted Risk | Actual Churners Captured | Realized Churn Rate | Operational Action |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Low Risk** | `< 0.30` | `7,765` | `77.65%` | `9.10%` | `539` | `6.94%` | Standard automated digital monitoring (no discount waste) |
| **Medium Risk** | `0.30–0.65` | `1,328` | `13.28%` | `43.51%` | `667` | `50.23%` | Low-cost digital nudges, cash-back & activation prompts |
| **High Risk** | `>= 0.65` | `907` | `9.07%` | `85.09%` | `831` | **`91.62%`** | Immediate Relationship Manager outreach, fee waivers & restructuring |

### Strategic ROI Impact
- **Precision Outreach Concentration:** Flagging just the **top 9.07% (`907` accounts)** isolates **`831` of all `2,037` churners (`40.8%` of total attrition)** at a **`91.62%` hit rate** — a **4.5× lift** over the `20.37%` portfolio baseline.
- **Cost Avoidance on Low-Risk Majority:** Keeping **77.65% (`7,765` accounts)** on automated standard monitoring eliminates unnecessary retention incentives and protects net interest/fee margins.
- **Combined High + Medium Coverage:** Engaging only **22.35% (`2,235` accounts)** reaches **`1,498` actual churners (`73.5%` of total bank attrition)** with tiered, cost-appropriate interventions delivered live through the Phase 6 Streamlit decision dashboard.
