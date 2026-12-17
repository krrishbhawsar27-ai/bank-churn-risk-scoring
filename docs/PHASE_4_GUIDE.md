# Phase 4 Guide — Multi-Model Training, Stratified CV & SHAP Explainability

**Pipeline:** Pipeline 3B (Model Training, CV & Explainability)  
**Goal:** Train and compare four candidate classifiers on an 80/20 stratified split (`random_state=42`) using 5-fold `StratifiedKFold`, calibrate predicted probabilities so they represent true churn risk (`0.00` to `1.00`), save the winning pipeline (`models/churn_pipeline.joblib`) and metrics (`models/model_metrics.json`), and export SHAP global explainability (`outputs/shap_summary.png`).

---

## 1. Beginner Breakdown: What Happens in `src/train.py`?

1. **80/20 Stratified Split:**  
   - `8,000` rows go to training (`20.37%` churn), `2,000` rows are locked away as the unseen test set (`20.35%` churn).
2. **5-Fold Stratified Cross-Validation:**  
   - The `8,000` training rows are split into 5 folds. Each model is trained 5 times wrapped inside the Phase 3 `Pipeline` so scaling (`RobustScaler`) never leaks validation fold values.
3. **Why Compare 4 Models?**
   - **Logistic Regression (`class_weight="balanced"`):** Linear baseline (`Test ROC-AUC 0.7749`, `PR-AUC 0.4660`).
   - **Random Forest (`class_weight="balanced"`):** Bagged decision trees capturing non-linear splits (`Test ROC-AUC 0.8584`, `PR-AUC 0.6995`).
   - **LightGBM (`class_weight="balanced"`):** Fast leaf-wise gradient boosting (`Test ROC-AUC 0.8556`, `PR-AUC 0.7006`).
   - **XGBoost (`scale_pos_weight=3.91`):** Gradient boosted trees (**Winner** by CV PR-AUC `0.6940` and CV ROC-AUC `0.8605`).
4. **Why Probability Calibration Matters:**  
   Class-imbalance weights (`scale_pos_weight=3.91`) inflate raw probabilities upward so they no longer match true bank churn probabilities. Calibrating XGBoost (`CalibratedClassifierCV(..., method="isotonic", cv=5)`) improves test **Brier Score from `0.1350` to `0.0995`**, brings mean predicted probability to **`0.2042`** (matching the true `0.2035` churn rate), and keeps ranking power high (**Test ROC-AUC `0.8632`, PR-AUC `0.7169`**).
5. **SHAP Explainability (`outputs/shap_summary.png`):**  
   `shap.TreeExplainer` measures how much each feature pushes churn risk up or down per customer. Top global drivers: **`Age` (`0.8413`)**, **`NumOfProducts` (`0.7770`)**, **`IsActiveMember` (`0.3272`)**, **`Gender_Male` (`0.2630`)**, **`Geography_Germany` (`0.2189`)**, **`Balance` (`0.1577`)**, **`TenureToAgeRatio` (`0.1301`)**, and **`BalanceToSalaryRatio` (`0.1246`)**.

---

## 2. Model Benchmark Summary (Observed Results)

| Model | 5-Fold CV ROC-AUC | 5-Fold CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 (Opt. Threshold) | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.7656 | 0.4606 | 0.7749 | 0.4660 | 0.5025 | 0.1946 |
| Random Forest | 0.8563 | 0.6717 | 0.8584 | 0.6995 | 0.6180 | 0.1328 |
| LightGBM | 0.8543 | 0.6821 | 0.8556 | 0.7006 | 0.6185 | 0.1221 |
| **XGBoost (Uncalibrated)** | **0.8605** | **0.6940** | 0.8629 | 0.7132 | **0.6320** | 0.1350 |
| **XGBoost + Isotonic Calibration (Saved)** | **0.8610** | **0.6946** | **0.8632** | **0.7169** | 0.6216 | **0.0995** |

---

## 3. How to Run Phase 4

```powershell
cd c:\Users\KRRISH\Pictures\Antigravity\bank-churn-risk-scoring
.\.venv\Scripts\Activate.ps1
python -m src.train
```

Outputs generated:
- `models/churn_pipeline.joblib`
- `models/model_metrics.json`
- `outputs/shap_summary.png`

---

## 4. Handoff to Phase 5

Proceed to **Phase 5 (Pipeline 4 — Batch Risk Scoring & Retention Decision Engine)** by creating `src/scoring.py` to score all `10,000` accounts and export `outputs/customer_risk_scores.csv`.
