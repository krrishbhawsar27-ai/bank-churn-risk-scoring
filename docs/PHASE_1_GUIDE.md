# Phase 1 Guide — Workspace Scaffolding, Environment & Data Ingestion Pipeline

**Pipeline:** Pipeline 1 (Environment & Data Ingestion)  
**Goal:** Establish a clean, reproducible project structure, pin all ML/UI dependencies in an isolated virtual environment, lock down the shared schema contract (`src/config.py`), and verify that `data/European_Bank.csv` passes all integrity checks before any EDA or modeling begins.

---

## 1. How the Full System Divides into Pipelines & Phases

To prevent data leakage and keep training, scoring, and UI decoupled, the project follows five sequential pipelines:

1. **Pipeline 1 — Environment & Data Ingestion (Phase 1 — Current):**  
   Creates the directory blueprint, pinned `.venv`, central config (`src/config.py`), and automated dataset verification (`src/phase1_verify.py`).
2. **Pipeline 2 — Exploratory Data & Hypothesis Validation (Phase 2 — Next):**  
   Audits churn drivers (`Geography`, `NumOfProducts`, `IsActiveMember`, `Gender`, `IsZeroBalance`), distributions, and correlations in `notebooks/01_eda_and_insights.ipynb`.
3. **Pipeline 3 — Feature Engineering & Model Training (Phases 3 & 4):**  
   - **Phase 3 (`src/features.py`):** Custom `BankFeatureEngineer` (`BaseEstimator` / `TransformerMixin`) + `ColumnTransformer` (`OneHotEncoder` + `RobustScaler`).
   - **Phase 4 (`src/train.py`):** Stratified 80/20 split + 5-fold `StratifiedKFold` comparing Logistic Regression, Random Forest, XGBoost, and LightGBM, saving `models/churn_pipeline.joblib`, `models/model_metrics.json`, and `outputs/shap_summary.png`.
4. **Pipeline 4 — Risk Scoring & Retention Rules (Phase 5):**  
   Applies calibrated thresholds (`Low < 0.30`, `Medium 0.30–0.65`, `High >= 0.65`) in `src/scoring.py` and writes `outputs/customer_risk_scores.csv`.
5. **Pipeline 5 — Interactive Web Application (Phase 6):**  
   Launches `app.py` (Streamlit + Plotly) with Executive Overview, Single-Customer Risk Simulator, and Batch CSV Scoring tabs.

---

## 2. Phase 1 Files Created

| File | Responsibility |
| :--- | :--- |
| `data/European_Bank.csv` | Source retail banking dataset (10,000 customer records, 14 columns). |
| `requirements.txt` | Exact pinned versions for `pandas`, `numpy`, `scikit-learn`, `xgboost`, `lightgbm`, `shap`, `streamlit`, `plotly`, `joblib`. |
| `src/__init__.py` | Marks `src` as an importable Python package. |
| `src/config.py` | Shared paths, column lists, feature definitions, CV constants (`RANDOM_STATE=42`), and risk thresholds. |
| `src/phase1_verify.py` | Automated verifier checking package imports and dataset schema/integrity; writes `outputs/phase1_audit.json`. |
| `.gitignore` | Keeps `.venv/`, caches, and notebook checkpoints untracked. |

---

## 3. Ground-Truth Schema Contract Enforced in Phase 1

`src/config.py` and `src/phase1_verify.py` validate `data/European_Bank.csv` against the blueprint contract:

- **Dimensions:** `10,000` rows × `14` columns
- **Missing values:** `0` across all columns
- **Unique identifier:** `CustomerId` (`10,000` unique IDs; excluded from model features, retained for scoring exports)
- **Constant / dropped columns:** `Year` (constant `2025`), `CustomerId`, `Surname`
- **Categorical features:** `Geography`, `Gender`
- **Base numerical / binary features:** `CreditScore`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`
- **Target column:** `Exited` (`0` = Retained, `1` = Churned; baseline churn rate `20.37%`)

---

## 4. Step-by-Step Execution Commands (Windows PowerShell)

### Step A — Navigate to the project root
```powershell
cd c:\Users\KRRISH\Pictures\Antigravity\bank-churn-risk-scoring
```

### Step B — Activate the virtual environment
```powershell
.\.venv\Scripts\Activate.ps1
```
*(If reproducing from scratch on a new machine: `python -m venv .venv`, activate it, then run `pip install -r requirements.txt`.)*

### Step C — Run the Phase 1 verification pipeline
```powershell
python -m src.phase1_verify
```

---

## 5. Phase 1 Completion Checklist

Phase 1 is complete only when `python -m src.phase1_verify` exits with code `0`, prints `"status": "PASSED"`, and writes `outputs/phase1_audit.json` confirming:
- All 9 required packages import cleanly with pinned versions.
- `row_count_matches`: `true` (`10,000`)
- `col_count_matches`: `true` (`14`)
- `exact_columns_match`: `true`
- `zero_nulls`: `true`
- `unique_customer_ids`: `true`
- `constant_year_2025`: `true`
- `churn_rate`: `0.2037`

---

## 6. Handoff to Phase 2

Once Phase 1 verification passes, proceed to **Phase 2 (Pipeline 2 — Exploratory Data & Hypothesis Validation)** by building and running `notebooks/01_eda_and_insights.ipynb` to generate high-resolution plots in `outputs/eda_plots/` and a JSON summary of segment churn rates.
