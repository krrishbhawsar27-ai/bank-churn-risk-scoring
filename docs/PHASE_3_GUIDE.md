# Phase 3 Guide — Leakage-Free Feature Engineering & Preprocessing Pipeline

**Pipeline:** Pipeline 3A (Feature Engineering & Preprocessing)  
**Goal:** Build a single, reusable `scikit-learn` preprocessing pipeline (`src/features.py`) so raw customer records—whether from `data/European_Bank.csv`, a batch CSV upload, or the 10-field live Streamlit form—always receive the exact same feature transformations with zero data leakage.

---

## 1. Why This Pipeline Matters (Beginner Explanation)

1. **Preventing Data Leakage:**  
   Scaling numbers (`RobustScaler`) learns medians and interquartile ranges (IQR). If you scale the full dataset *before* splitting into train/test or CV folds, test-set statistics leak into training. Putting `BankFeatureEngineer` + `ColumnTransformer` inside a `scikit-learn` `Pipeline` ensures `fit()` learns scaling parameters **only from training folds**.
2. **Identical Training & Live Inference:**  
   During training, inputs have 13–14 columns (`Year`, `CustomerId`, `Surname`, etc.). In the Phase 6 web app, a relationship manager enters only **10 customer inputs**. `BankFeatureEngineer` safely handles both shapes without duplicate code.

---

## 2. Transformations Performed in `src/features.py`

### Step A — Drop Non-Predictive Identifiers
- Drops `Year` (constant `2025`), `CustomerId` (arbitrary account key), `Surname` (high-cardinality string), and `Exited` (if present).

### Step B — Engineer 5 Banking Domain Features (`BankFeatureEngineer`)
| Feature | Formula | Business Intuition |
| :--- | :--- | :--- |
| `BalanceToSalaryRatio` | `Balance / (EstimatedSalary + 1.0)` | Measures bank wallet share relative to customer income (`+ 1.0` prevents divide-by-zero). |
| `TenureToAgeRatio` | `Tenure / Age` | Measures relationship loyalty normalized by customer life stage. |
| `IsZeroBalance` | `(Balance == 0).astype(int)` | Isolates the `36.2%` zero-balance cohort whose churn rate (`13.82%`) differs sharply from funded accounts (`24.08%`). |
| `EngagementScore` | `IsActiveMember + HasCrCard` | Composite engagement index (`0`, `1`, or `2`). |
| `ProductsPerTenure` | `NumOfProducts / (Tenure + 1.0)` | Flags rapid product bundling (critical since 3–4 products exhibit `82.71%`–`100%` churn). |

### Step C — Encode & Scale (`ColumnTransformer`)
- **Categorical (`Geography`, `Gender`):** `OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)` → produces `Geography_Germany`, `Geography_Spain`, `Gender_Male`.
- **Continuous Features (10 numeric & ratio features):** `RobustScaler()` (uses median & IQR so outliers in `Balance` or `BalanceToSalaryRatio` don't distort scaling).
- **Binary Flags (`HasCrCard`, `IsActiveMember`, `IsZeroBalance`):** Passed through unchanged (`0` / `1`).

Total transformed output width: **16 clean numeric columns**, `0` missing values.

---

## 3. How to Run & Verify Phase 3

```powershell
cd c:\Users\KRRISH\Pictures\Antigravity\bank-churn-risk-scoring
.\.venv\Scripts\Activate.ps1
python -m src.features
```

The built-in verification test runs an 80/20 stratified split (`random_state=42`), fits the pipeline on `8,000` training rows, transforms `2,000` test rows, tests a 10-column single-customer inference row, and verifies `sklearn.base.clone()` plus `joblib` save/load parity.

---

## 4. Handoff to Phase 4

Proceed to **Phase 4 (Pipeline 3B — Model Training, Stratified CV & SHAP Explainability)** by creating and running `src/train.py` using `build_model_pipeline` from `src/features.py`.
