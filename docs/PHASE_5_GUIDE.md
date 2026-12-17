# Phase 5 Guide — Batch Risk Scoring & Actionable Retention Engine

**Pipeline:** Pipeline 4 (Batch Risk Scoring & Retention Decision Rules)  
**Goal:** Load the trained `models/churn_pipeline.joblib`, score all `10,000` customer accounts in `data/European_Bank.csv`, stratify accounts into **Low**, **Medium**, and **High** Risk tiers with prescribed bank retention playbooks, identify each customer's primary risk-increasing SHAP driver, and export the complete retention ledger to `outputs/customer_risk_scores.csv`.

---

## 1. Risk Stratification & Retention Playbook (`src/scoring.py`)

| Risk Tier | Probability Band | Operational Priority | Recommended Retention Action |
| :--- | :--- | :--- | :--- |
| **Low Risk** | `P(Churn) < 0.30` | Standard Monitoring | Maintain automated digital newsletters and standard loyalty accrual; avoid unnecessary discount spend. |
| **Medium Risk** | `0.30 <= P(Churn) < 0.65` | Proactive Digital Nudge | Trigger personalized in-app product tips, cash-back activation prompts, or check-in reminders for inactive users. |
| **High Risk** | `P(Churn) >= 0.65` | Immediate Intervention | Assign to Relationship Manager outbound queue; offer fee waivers, product restructuring (if 3+ products), or rate bonuses. |

---

## 2. Portfolio Scoring Results (`10,000` Accounts)

- **Mean Predicted Churn Probability:** `0.2056` (closely calibrated to the `20.37%` baseline)
- **Tier Distribution & Empirical Calibration Validation:**
  - **Low Risk (`< 0.30`):** `7,765` accounts (`77.65%`) | Avg Predicted: `9.10%` | Actual Churn Rate: **`6.94%`** (`539` churned)
  - **Medium Risk (`0.30–0.65`):** `1,328` accounts (`13.28%`) | Avg Predicted: `43.51%` | Actual Churn Rate: **`50.23%`** (`667` churned)
  - **High Risk (`>= 0.65`):** `907` accounts (`9.07%`) | Avg Predicted: `85.09%` | Actual Churn Rate: **`91.62%`** (`831` churned)
- **Top Primary Risk Drivers in High-Risk Tier:**
  - `Age`: `576` accounts
  - `NumOfProducts`: `276` accounts
  - `Geography` (`Germany`): `38` accounts
  - `CreditScore` (`8`), `Balance` (`5`), `IsActiveMember` (`3`), `TenureToAgeRatio` (`1`)

---

## 3. Outputs Generated

- `outputs/customer_risk_scores.csv` — `10,000` rows × `19` columns (`0` nulls), sorted by `Churn_Probability` descending, including `Churn_Probability`, `Risk_Tier`, `Operational_Priority`, `Top_Risk_Factor`, and `Recommended_Action`.
- `outputs/phase5_scoring_summary.json` — Tier counts, realized churn validation, and High-Risk driver distribution.

---

## 4. How to Run Phase 5

```powershell
cd c:\Users\KRRISH\Pictures\Antigravity\bank-churn-risk-scoring
.\.venv\Scripts\Activate.ps1
python -m src.scoring
```

---

## 5. Handoff to Phase 6

Proceed to **Phase 6 (Pipeline 5 — Interactive Streamlit Dashboard in `app.py`)**, reusing `score_accounts` and `explain_single_customer` from `src/scoring.py` across all three dashboard tabs.
