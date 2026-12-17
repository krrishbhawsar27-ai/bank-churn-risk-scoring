# Phase 2 Guide — Exploratory Data Analysis & Business Hypothesis Validation

**Pipeline:** Pipeline 2 (Exploratory Data & Hypothesis Validation)  
**Goal:** Quantitatively and visually validate the business churn drivers in `data/European_Bank.csv`, verify zero data quality defects or severe predictor multicollinearity, and export high-resolution EDA visuals plus a structured JSON summary before Phase 3 feature engineering begins.

---

## 1. Phase 2 Files & Artifacts

| Artifact | Role |
| :--- | :--- |
| `src/eda.py` | Reusable EDA pipeline module (`load_eda_dataframe`, `compute_eda_summary`, `generate_eda_plots`, `run_phase2_eda`). |
| `notebooks/01_eda_and_insights.ipynb` | Executed Jupyter notebook running the full Phase 2 audit and printing the concise JSON summary. |
| `outputs/phase2_eda_summary.json` | Machine-readable JSON audit of dataset checks, segmented churn rates, cohort distributions, and correlations. |
| `outputs/eda_plots/01_segmented_churn_rates.png` | Bar charts of churn rates across `Geography`, `NumOfProducts`, `IsActiveMember`, `Gender`, and `IsZeroBalance`. |
| `outputs/eda_plots/02_distributions_violin_box.png` | Violin + boxplot comparisons (`Age`, `Balance`, `CreditScore`, `EstimatedSalary`) for Retained vs. Churned cohorts. |
| `outputs/eda_plots/03_distributions_kde.png` | KDE density overlays for `Age`, `Balance`, `CreditScore`, and `EstimatedSalary`. |
| `outputs/eda_plots/04_correlation_heatmaps.png` | Side-by-side Pearson and Spearman correlation matrices. |

---

## 2. Empirical Findings (Validated Against Ground-Truth Audit)

- **Dataset Integrity:** `10,000` rows × `14` columns, `0` nulls, `Year` constant at `2025`, `7,963` Retained (`79.63%`) vs. `2,037` Churned (`20.37%`).
- **Geography Effect:** Germany churns at **32.44%** (`814 / 2,509`), roughly double France (**16.15%**) and Spain (**16.67%**).
- **Non-Linear Product Bundling (`NumOfProducts`):**
  - 1 product: **27.71%** (`1,409 / 5,084`)
  - 2 products: **7.58%** (`348 / 4,590`) — strongest retention sweet spot
  - 3 products: **82.71%** (`220 / 266`)
  - 4 products: **100.00%** (`60 / 60`)
- **Activity & Engagement:** Inactive members churn at **26.85%** vs. **14.27%** for active members.
- **Gender:** Female accounts churn at **25.07%** vs. Male accounts at **16.46%**.
- **Balance Cohorts (`IsZeroBalance`):** Zero-balance accounts (`3,617` customers) churn at **13.82%** vs. **24.08%** for funded accounts.
- **Age & Balance Shifts:** Churned customers are noticeably older (mean `44.84` vs. `37.41`) and carry higher balances (mean `91,108.54` vs. `72,745.30`).
- **Multicollinearity Check:** Highest pairwise correlation among numeric predictors is `Balance` vs. `NumOfProducts` (`|r| = 0.3042` Pearson, `|rho| = 0.3166` Spearman) — well below any redundancy threshold.

---

## 3. How to Re-Run Phase 2

```powershell
cd c:\Users\KRRISH\Pictures\Antigravity\bank-churn-risk-scoring
.\.venv\Scripts\Activate.ps1

# Option A: Run modular Python EDA pipeline directly
python -m src.eda

# Option B: Re-execute the Jupyter notebook end-to-end
jupyter nbconvert --to notebook --execute --inplace notebooks\01_eda_and_insights.ipynb
```

---

## 4. Handoff to Phase 3

Proceed to **Phase 3 (Pipeline 3A — Leakage-Free Feature Engineering & Preprocessing)** to implement `BankFeatureEngineer` and the `ColumnTransformer` inside `src/features.py`.
