# Bank Customer Churn Predictive Modeling & Risk Scoring

An end-to-end machine learning, SHAP explainability, risk stratification, and interactive Streamlit web application built on `European_Bank.csv` (`10,000` retail banking accounts). Designed across **5 decoupled pipelines** and **6 sequential phases** with strict zero-leakage preprocessing, calibrated churn probabilities, actionable retention playbooks, and per-customer SHAP drivers.

---

## Modular Pipeline & Phase Architecture

| Pipeline | Phase | Module / Artifact | Purpose | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Pipeline 1: Environment & Data Ingestion** | **Phase 1** | `src/config.py`, `src/phase1_verify.py`, `requirements.txt` | Scaffold workspace, pin dependencies in `.venv`, enforce schema & data-integrity checks (`outputs/phase1_audit.json`) | Done |
| **Pipeline 2: Exploratory Data & Hypothesis Validation** | **Phase 2** | `src/eda.py`, `notebooks/01_eda_and_insights.ipynb`, `outputs/eda_plots/`, `outputs/phase2_eda_summary.json` | Audit distributions, segment churn drivers, verify zero multicollinearity, export EDA visuals | Done |
| **Pipeline 3A: Feature Engineering & Preprocessing** | **Phase 3** | `src/features.py` | Leakage-free `BankFeatureEngineer` transformer + `ColumnTransformer` inside a serializable `sklearn` `Pipeline` | Done |
| **Pipeline 3B: Model Training, CV & Explainability** | **Phase 4** | `src/train.py`, `models/churn_pipeline.joblib`, `models/model_metrics.json`, `outputs/shap_summary.png` | Stratified 80/20 split + 5-fold CV comparing LR, RF, XGBoost, LightGBM; isotonic calibration & SHAP export | Done |
| **Pipeline 4: Batch Risk Scoring & Retention Engine** | **Phase 5** | `src/scoring.py`, `outputs/customer_risk_scores.csv`, `outputs/phase5_scoring_summary.json` | Score all 10,000 accounts, assign Low/Medium/High `Risk_Tier`, attach `Recommended_Action` and top SHAP risk driver | Done |
| **Pipeline 5: Interactive Dashboard & Delivery** | **Phase 6** | `app.py`, `run_all.py`, `docs/EXECUTIVE_SUMMARY.md` | 3-tab Streamlit + Plotly dashboard (Portfolio KPIs, Single-Customer Simulator, Batch CSV Scoring) | Done |

---

## Key EDA Insights (`10,000` Accounts, `20.37%` Baseline Churn)

- **Zero Data Defects:** `0` missing values across all `14` columns, `10,000` unique `CustomerId`s, constant `Year = 2025`.
- **Geographic Risk:** Germany churns at **32.44%** (`814 / 2,509`), nearly double France (**16.15%**) and Spain (**16.67%**).
- **Non-Linear Product Effect:** 2 products = **7.58%** churn (sweet spot), 1 product = **27.71%**, 3 products = **82.71%**, 4 products = **100.00%**.
- **Engagement & Balance:** Inactive customers churn at **26.85%** vs. **14.27%** for active members; funded accounts churn at **24.08%** vs. **13.82%** for zero-balance accounts (`3,617` customers).
- **No Redundant Linear Predictors:** Max pairwise predictor correlation is `|r| = 0.3042` Pearson (`|rho| = 0.3166` Spearman) between `Balance` and `NumOfProducts`.

---

## Model Benchmark Table (80/20 Stratified Split, 5-Fold CV)

| Model | 5-Fold CV ROC-AUC | 5-Fold CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 (Opt. Thr) | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (`class_weight='balanced'`) | `0.7656` | `0.4606` | `0.7749` | `0.4660` | `0.5025` | `0.1946` |
| Random Forest (`class_weight='balanced'`) | `0.8563` | `0.6717` | `0.8584` | `0.6995` | `0.6180` | `0.1328` |
| LightGBM (`class_weight='balanced'`) | `0.8543` | `0.6821` | `0.8556` | `0.7006` | `0.6185` | `0.1221` |
| XGBoost (`scale_pos_weight=3.91`, Uncalibrated) | `0.8605` | `0.6940` | `0.8629` | `0.7132` | `0.6320` | `0.1350` |
| **XGBoost + Isotonic Calibration (Saved)** | **`0.8610`** | **`0.6946`** | **`0.8632`** | **`0.7169`** | `0.6216` | **`0.0995`** |

---

## Risk Tier Distribution (`outputs/customer_risk_scores.csv`)

| Risk Tier | Threshold | Accounts (`10,000`) | Portfolio Share | Realized Churn Rate | Action Playbook |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Low Risk** | `P(Churn) < 0.30` | `7,765` | `77.65%` | `6.94%` | Standard digital monitoring & loyalty accrual |
| **Medium Risk** | `0.30 <= P(Churn) < 0.65` | `1,328` | `13.28%` | `50.23%` | Proactive in-app nudges & cash-back prompts |
| **High Risk** | `P(Churn) >= 0.65` | `907` | `9.07%` | **`91.62%`** | Immediate Relationship Manager intervention |

---

## Setup & Execution (Windows PowerShell)

```powershell
# 1. Navigate to project directory
cd bank-churn-risk-scoring

# 2. Create and activate virtual environment (skip creation if .venv already exists)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Run Phases 1 through 5 end-to-end
python run_all.py

# 5. Launch Phase 6 interactive Streamlit dashboard
streamlit run app.py
```

---

## Repository Structure

```text
bank-churn-risk-scoring/
├── data/
│   └── European_Bank.csv              # Source dataset (10,000 rows, 14 columns)
├── docs/
│   ├── EXECUTIVE_SUMMARY.md           # 1-page business ROI & internship summary
│   ├── RESEARCH_PAPER.md              # Full detailed technical & empirical research paper
│   ├── PHASE_1_GUIDE.md               # Phase 1 setup & schema verification guide
│   ├── PHASE_2_GUIDE.md               # Phase 2 EDA findings & notebook guide
│   ├── PHASE_3_GUIDE.md               # Phase 3 feature engineering & zero-leakage guide
│   ├── PHASE_4_GUIDE.md               # Phase 4 training, calibration & SHAP guide
│   ├── PHASE_5_GUIDE.md               # Phase 5 risk tiers & retention playbook guide
│   └── PHASE_6_GUIDE.md               # Phase 6 Streamlit UI & deployment guide
├── models/
│   ├── churn_pipeline.joblib          # Trained & isotonic-calibrated XGBoost pipeline
│   └── model_metrics.json             # 5-fold CV & test benchmarks + SHAP rankings
├── notebooks/
│   └── 01_eda_and_insights.ipynb      # Executed Phase 2 EDA notebook
├── outputs/
│   ├── eda_plots/                     # High-resolution Phase 2 charts
│   ├── customer_risk_scores.csv       # Full 10,000-row retention ledger
│   ├── phase1_audit.json              # Phase 1 dataset & package audit
│   ├── phase2_eda_summary.json        # Phase 2 EDA metrics summary
│   ├── phase5_scoring_summary.json    # Phase 5 tier & driver summary
│   └── shap_summary.png               # Global SHAP beeswarm summary plot
├── src/
│   ├── __init__.py
│   ├── config.py                      # Single source of truth for schema, paths & thresholds
│   ├── phase1_verify.py               # Pipeline 1 environment & schema verification
│   ├── eda.py                         # Pipeline 2 EDA & visualization generator
│   ├── features.py                    # Pipeline 3A BankFeatureEngineer + ColumnTransformer
│   ├── train.py                       # Pipeline 3B multi-model CV, calibration & SHAP
│   └── scoring.py                     # Pipeline 4 batch scoring & retention engine
├── .gitignore
├── app.py                             # Pipeline 5 interactive Streamlit + Plotly app
├── requirements.txt                   # Pinned Python dependencies
├── run_all.py                         # End-to-end Phases 1-5 pipeline orchestrator
└── README.md
```
