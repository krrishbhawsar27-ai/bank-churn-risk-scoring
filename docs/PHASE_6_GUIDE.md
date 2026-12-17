# Phase 6 Guide — Interactive Streamlit Dashboard & End-to-End Delivery

**Pipeline:** Pipeline 5 (Interactive Web Application & Final Delivery)  
**Goal:** Serve the trained model (`models/churn_pipeline.joblib`), benchmark metrics (`models/model_metrics.json`), and risk-scoring engine (`src/scoring.py`) through a clean 3-tab Streamlit + Plotly dashboard (`app.py`), and verify every tab, widget, chart, and CSV upload/download flow live in the browser.

---

## 1. Dashboard Architecture (`app.py`)

- **Sidebar Status Panel:** Displays the active champion model (`XGBoost`), probability calibration method (`Isotonic`), held-out test `ROC-AUC` (`0.8632`), `PR-AUC` (`0.7169`), and exact Risk Tier probability cutoffs.
- **Tab 1 — Executive Portfolio Overview:**
  - KPI strip (`10,000` Total Customers, `20.37%` Baseline Churn Rate, `907` High-Risk Accounts, Champion `ROC-AUC 0.8632`).
  - Interactive Plotly comparison of Logistic Regression, Random Forest, XGBoost, LightGBM, and Calibrated XGBoost across `ROC-AUC`, `PR-AUC`, `F1-Score`, `Precision`, `Recall`, and `Brier Score`.
  - Segment charts for **Geography**, **NumOfProducts**, **Age Distribution**, and **Risk Tier Stratification**, plus expandable global SHAP beeswarm visual (`outputs/shap_summary.png`).
- **Tab 2 — Single Customer Risk Simulator:**
  - Interactive controls for all **10 customer inputs** (`Geography`, `Gender`, `Age`, `CreditScore`, `Tenure`, `NumOfProducts`, `Balance`, `EstimatedSalary`, `HasCrCard`, `IsActiveMember`).
  - Computes real-time calibrated exit probability via `explain_single_customer()`, renders a color-coded **Risk Tier** badge, **Operational Priority**, **Recommended Retention Action**, and a Plotly SHAP waterfall/bar chart of top drivers.
- **Tab 3 — Batch CSV Scoring Engine:**
  - Supports uploading custom CSVs matching the 10 required features (with or without `Year`, `CustomerId`, `Surname`, `Exited`) or previewing a 200-row sample batch.
  - Filters results by **Risk Tier** (including a **High Risk only** toggle) and exports the scored retention report as a downloadable CSV.

---

## 2. How to Run the Full Project Locally

```powershell
cd c:\Users\KRRISH\Pictures\Antigravity\bank-churn-risk-scoring
.\.venv\Scripts\Activate.ps1

# Optional: Re-run Phases 1 through 5 sequentially
python run_all.py

# Launch Phase 6 interactive Streamlit dashboard
streamlit run app.py
```

Open **`http://127.0.0.1:8501/`** (or `http://localhost:8501/`) in your browser.
