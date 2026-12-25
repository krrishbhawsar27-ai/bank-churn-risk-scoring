# Calibrated Predictive Modeling, TreeSHAP Explainability, and Risk-Stratified Retention Management for Retail Bank Customer Churn

**Project Repository:** [bank-churn-risk-scoring](https://github.com/krrishbhawsar27-ai/bank-churn-risk-scoring)  
**Domain:** Applied Machine Learning, Financial Services Analytics, Explainable AI (XAI)  
**Dataset:** `European_Bank.csv` ($N = 10{,}000$ accounts, $14$ attributes, snapshot year $2025$)

---

## Abstract

Retail banking customer attrition erodes long-term net interest and fee revenue because customer acquisition costs substantially exceed retention costs. Traditional attrition reporting relies on retrospective descriptive summaries rather than calibrated, customer-level intervention workflows. This paper presents an end-to-end, leakage-free machine learning and decision-support system for retail bank churn prediction, probability calibration, explainability, and risk stratification across $10{,}000$ European retail banking accounts (baseline churn rate $20.37\%$). Organized into five decoupled software pipelines spanning six sequential engineering phases, the system integrates a custom `scikit-learn` domain transformer (`BankFeatureEngineer`) and `ColumnTransformer` preprocessing pipeline to guarantee identical transformations across training, cross-validation, batch scoring, and live web inference. Four candidate model families—Logistic Regression, Random Forest, LightGBM, and XGBoost—were evaluated using an 80/20 stratified split and 5-fold stratified cross-validation. Weighted XGBoost (`scale_pos_weight=3.91`) achieved the strongest discrimination (5-fold CV ROC-AUC $0.8605$, PR-AUC $0.6940$), while post-hoc 5-fold isotonic probability calibration resolved class-weight probability inflation, improving held-out test Brier Score from $0.1350$ to $0.0995$ and achieving a final test ROC-AUC of $0.8632$ and PR-AUC of $0.7169$ with a mean predicted risk ($0.2042$) matching the empirical test base rate ($0.2035$). Using fold-averaged TreeSHAP attributions, the system ranks `Age` ($0.8413$), `NumOfProducts` ($0.7770$), and `IsActiveMember` ($0.3272$) as top global churn drivers and validates engineered features such as `TenureToAgeRatio` ($0.1301$) over raw `Tenure` ($0.0246$). Applying calibrated risk bands stratifies the portfolio into **Low Risk** ($77.65\%$, realized churn $6.94\%$), **Medium Risk** ($13.28\%$, realized churn $50.23\%$), and **High Risk** ($9.07\%$, realized churn $91.62\%$), isolating $40.8\%$ of all churners within the top $9.07\%$ of accounts ($4.5\times$ lift) inside a verified 3-tab Streamlit and Plotly application.

**Keywords:** Customer Churn Prediction, Imbalanced Classification, Probability Calibration, Isotonic Regression, XGBoost, TreeSHAP, Risk Stratification, Retail Banking, Streamlit.

---

## 1. Introduction & Problem Statement

Customer churn—defined as an existing retail account holder closing their banking relationship (`Exited = 1`)—directly degrades deposit stability, cross-sell economics, and customer lifetime value. When churn management is reactive, relationship managers learn of attrition only after balances have exited the institution. Conversely, blanket retention campaigns (offering fee waivers or promotional interest rates across an entire portfolio) waste margin on loyal customers who had low baseline exit risk.

To transition from reactive reporting to targeted retention economics, this project addresses four engineering and analytical objectives:

1. **Calibrated Probability Estimation:** Estimate a calibrated exit probability $\hat{p}_i \in [0, 1]$ representing $P(\text{Exited}_i = 1 \mid \mathbf{x}_i)$, rather than uncalibrated decision scores distorted by class-imbalance reweighting.
2. **Leakage-Free Reproducibility:** Encapsulate feature dropping, domain ratio engineering, one-hot encoding, and outlier-robust scaling inside a single serializable `scikit-learn` `Pipeline` so training, cross-validation, batch scoring, and single-customer UI inputs execute identical transformations.
3. **Global & Per-Customer Explainability:** Quantify feature contributions via TreeSHAP so business stakeholders and relationship managers receive transparent, account-specific reasons behind every risk score.
4. **Actionable Stratification & Interactive Delivery:** Map calibrated probabilities into three operational tiers paired with retention playbooks, exported both as a scored ledger (`customer_risk_scores.csv`) and served via an interactive Streamlit web dashboard (`app.py`).

---

## 2. Dataset Audit & Exploratory Data Analysis (Pipelines 1 & 2)

### 2.1 Ground-Truth Schema & Integrity Audit

Pipeline 1 (`src/phase1_verify.py`) enforces programmatic schema checks against `data/European_Bank.csv`. Table 1 summarizes the exact verified dataset schema across all $10{,}000$ customer records ($14$ columns, $0$ missing values, $10{,}000$ distinct `CustomerId` keys, and overall churn rate $20.37\%$: $7{,}963$ retained vs. $2{,}037$ churned).

| Column | Type | Empirical Range / Categories | Modeling Role |
| :--- | :--- | :--- | :--- |
| `Year` | Integer | Constant `2025` across all `10,000` rows | Dropped (zero variance) |
| `CustomerId` | Integer | `10,000` unique 8-digit IDs | Dropped from features; retained as export key |
| `Surname` | String | High-cardinality family names | Dropped prior to encoding |
| `CreditScore` | Integer | `350` to `850` | Continuous predictor (`RobustScaler`) |
| `Geography` | Categorical | France (`5,014`), Germany (`2,509`), Spain (`2,477`) | One-hot encoded (`drop='first'`) |
| `Gender` | Categorical | Male (`5,457`), Female (`4,543`) | One-hot encoded (`drop='first'`) |
| `Age` | Integer | `18` to `92` years | Continuous predictor (`RobustScaler`) |
| `Tenure` | Integer | `0` to `10` years | Continuous predictor + ratio numerator |
| `Balance` | Float | `0.00` to `250,898.09` | Continuous predictor + zero-balance flag |
| `NumOfProducts` | Integer | Discrete counts `1` to `4` | Continuous predictor + bundling ratio |
| `HasCrCard` | Binary | `0` / `1` (`70.55%` holders) | Binary passthrough + engagement index |
| `IsActiveMember` | Binary | `0` / `1` (`51.51%` active) | Binary passthrough + engagement index |
| `EstimatedSalary` | Float | `11.58` to `199,992.48` | Continuous predictor + wallet-share denominator |
| `Exited` | Binary | `0` (`7,963`; `79.63%`), `1` (`2,037`; `20.37%`) | Target label (`y`) |

### 2.2 Segmented Attrition Analysis

Pipeline 2 (`src/eda.py` and `notebooks/01_eda_and_insights.ipynb`) quantified exact churn rates across five business segments (Table 2 and Figure 1).

| Dimension | Segment | Accounts ($n$) | Churned ($n$) | Churn Rate (%) |
| :--- | :--- | :---: | :---: | :---: |
| **Geography** | France | `5,014` | `810` | `16.15%` |
| **Geography** | Germany | `2,509` | `814` | **`32.44%`** |
| **Geography** | Spain | `2,477` | `413` | `16.67%` |
| **NumOfProducts** | `1` product | `5,084` | `1,409` | `27.71%` |
| **NumOfProducts** | `2` products | `4,590` | `348` | **`7.58%`** |
| **NumOfProducts** | `3` products | `266` | `220` | **`82.71%`** |
| **NumOfProducts** | `4` products | `60` | `60` | **`100.00%`** |
| **IsActiveMember** | Inactive (`0`) | `4,849` | `1,302` | **`26.85%`** |
| **IsActiveMember** | Active (`1`) | `5,151` | `735` | `14.27%` |
| **Gender** | Female | `4,543` | `1,139` | **`25.07%`** |
| **Gender** | Male | `5,457` | `898` | `16.46%` |
| **IsZeroBalance** | Funded (`Balance > 0`) | `6,383` | `1,537` | **`24.08%`** |
| **IsZeroBalance** | Zero Balance (`Balance = 0`) | `3,617` | `500` | `13.82%` |

Three critical domain hypotheses emerged directly from this audit:
1. **Geographic Concentration:** Germany exhibits roughly double the churn rate of France and Spain (`32.44%` vs. `16.15%` and `16.67%`), accounting for $814$ exits despite representing only $25.09\%$ of customers.
2. **U-Shaped / Non-Linear Product Bundling:** Two-product customers form a strong retention anchor (`7.58%` churn), whereas single-product accounts churn at `27.71%` and multi-bundled accounts with `3` or `4` products suffer catastrophic attrition (`82.71%` and `100.00%`, respectively).
3. **Engagement & Balance Polarity:** Inactive members exit at nearly double the rate of active members (`26.85%` vs. `14.27%`), and funded balance holders churn at `24.08%` compared to `13.82%` for the $3{,}617$ zero-balance accounts.

![Segmented Churn Rates](../outputs/eda_plots/01_segmented_churn_rates.png)
*Figure 1: Observed churn rates segmented by Geography, NumOfProducts, IsActiveMember, Gender, and IsZeroBalance against the 20.37% portfolio baseline.*

### 2.3 Continuous Cohort Distributions & Multicollinearity

Comparing continuous attributes across retained (`Exited = 0`) and churned (`Exited = 1`) cohorts (Table 3, Figures 2–3) reveals strong upward shifts in `Age` and `Balance` among exiting accounts:
- **Age:** Churned customers have a mean age of `44.84` years (median `45.0`, std `9.76`) vs. `37.41` years (median `36.0`, std `10.13`) for retained customers.
- **Balance:** Churned customers hold higher average balances (`91,108.54`, median `109,349.29`) than retained accounts (`72,745.30`, median `92,072.68`).
- **CreditScore & EstimatedSalary:** Mean differences between cohorts are comparatively modest (`645.35` vs. `651.85` for `CreditScore`; `101,465.68` vs. `99,738.39` for `EstimatedSalary`), indicating weak standalone linear discriminability.

| Feature | Retained Mean (Std) | Retained Median | Churned Mean (Std) | Churned Median |
| :--- | :---: | :---: | :---: | :---: |
| `Age` | `37.41` (`10.13`) | `36.0` | `44.84` (`9.76`) | `45.0` |
| `Balance` | `72,745.30` (`62,848.04`) | `92,072.68` | `91,108.54` (`58,360.79`) | `109,349.29` |
| `CreditScore` | `651.85` (`95.65`) | `653.0` | `645.35` (`100.32`) | `646.0` |
| `EstimatedSalary` | `99,738.39` (`57,405.59`) | `99,645.04` | `101,465.68` (`57,912.42`) | `102,460.84` |

Multicollinearity checks across the eight base numeric predictors (Figure 4) confirmed the absence of redundant linear features: the highest pairwise predictor correlation occurs between `Balance` and `NumOfProducts` at $|r| = 0.3042$ (Pearson) and $|\rho| = 0.3166$ (Spearman). Noticeably, linear Pearson correlation between `NumOfProducts` and `Exited` is only $-0.0478$ (Spearman $-0.1253$), illustrating why linear models severely underfit the non-monotonic `2`-vs-`3/4` product boundary compared to tree-based ensembles.

![Violin and Box Distributions](../outputs/eda_plots/02_distributions_violin_box.png)
*Figure 2: Violin and boxplots comparing Age, Balance, CreditScore, and EstimatedSalary across Retained and Churned cohorts.*

![KDE Density Overlays](../outputs/eda_plots/03_distributions_kde.png)
*Figure 3: Kernel density overlays highlighting the older age mode and higher funded-balance concentration among churned customers.*

![Correlation Heatmaps](../outputs/eda_plots/04_correlation_heatmaps.png)
*Figure 4: Pearson and Spearman correlation matrices confirming low predictor collinearity prior to feature engineering.*

---

## 3. System Architecture & Leakage-Free Feature Engineering (Pipeline 3A)

### 3.1 Decoupled Pipeline Design

To enforce separation of concerns and eliminate train-test leakage, the codebase partitions responsibilities across central configuration (`src/config.py`) and five runnable stages orchestrated by `run_all.py`:

```text
European_Bank.csv
   │
   ├─► Pipeline 1 (src/phase1_verify.py) ──► Schema, null & key audit (phase1_audit.json)
   ├─► Pipeline 2 (src/eda.py / notebook) ──► Segment rates, distributions & EDA plots
   ├─► Pipeline 3A (src/features.py)      ──► BankFeatureEngineer + ColumnTransformer
   ├─► Pipeline 3B (src/train.py)         ──► 5-fold CV, Calibration, churn_pipeline.joblib & SHAP
   ├─► Pipeline 4 (src/scoring.py)        ──► Risk tiers, retention rules & customer_risk_scores.csv
   └─► Pipeline 5 (app.py)                ──► 3-Tab Interactive Streamlit + Plotly Dashboard
```

### 3.2 Custom Transformer (`BankFeatureEngineer`)

Implemented in `src/features.py` as a `scikit-learn` `BaseEstimator` and `TransformerMixin`, `BankFeatureEngineer` safely removes non-predictive columns (`Year`, `CustomerId`, `Surname`, and `Exited` when present) using `errors="ignore"` so both 13/14-column batch CSV files and 10-column single-customer UI inputs share an identical code path. It deterministically appends five banking domain features:

$$\text{BalanceToSalaryRatio} = \frac{\text{Balance}}{\text{EstimatedSalary} + 1.0}$$

$$\text{TenureToAgeRatio} = \begin{cases} \frac{\text{Tenure}}{\text{Age}}, & \text{if } \text{Age} > 0 \\ 0.0, & \text{otherwise} \end{cases}$$

$$\text{IsZeroBalance} = \mathbb{I}(\text{Balance} = 0)$$

$$\text{EngagementScore} = \text{IsActiveMember} + \text{HasCrCard} \in \{0, 1, 2\}$$

$$\text{ProductsPerTenure} = \frac{\text{NumOfProducts}}{\text{Tenure} + 1.0}$$

### 3.3 `ColumnTransformer` Preprocessing

Downstream of `BankFeatureEngineer`, `build_preprocessor()` applies column-specific transformations with `set_output(transform="pandas")` to preserve interpretable feature names:
- **Categorical Encoding (`Geography`, `Gender`):** `OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)` expands categories into `Geography_Germany`, `Geography_Spain`, and `Gender_Male`, preventing dummy-variable collinearity in linear models while guarding against unseen categories during inference.
- **Continuous Scaling (`10` features):** `CreditScore`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `EstimatedSalary`, `BalanceToSalaryRatio`, `TenureToAgeRatio`, `EngagementScore`, and `ProductsPerTenure` are scaled via `RobustScaler()` using training-fold medians and interquartile ranges so heavy right tails in `Balance` and `BalanceToSalaryRatio` do not skew feature magnitudes.
- **Binary Passthrough (`3` flags):** `HasCrCard`, `IsActiveMember`, and `IsZeroBalance` pass through unscaled in $\{0, 1\}$.

Verified smoke testing (`python -m src.features`) confirmed exact parity across `8,000` training rows (`[8000, 16]`), `2,000` test rows (`[2000, 16]`), live 10-column payloads (`[1, 16]`), `sklearn.base.clone()`, and `joblib` round-trip serialization with `0` nulls.

---

## 4. Predictive Modeling, Cross-Validation & Probability Calibration (Pipeline 3B)

### 4.1 Experimental Protocol

In `src/train.py`, the dataset is split into an **80/20 stratified train-test partition** (`random_state=42`): $8{,}000$ training accounts (churn rate `0.2037`) and $2{,}000$ held-out test accounts (churn rate `0.2035`). All candidate classifiers are wrapped inside `build_model_pipeline(clf)` and evaluated via **5-fold `StratifiedKFold`** (`shuffle=True`, `random_state=42`) using `cross_val_predict` on the training set so scaler statistics are computed strictly inside each fold.

Because the target distribution is imbalanced ($79.63\% / 20.37\%$), model selection prioritizes threshold-independent discrimination metrics—**PR-AUC** (`average_precision_score`) and **ROC-AUC**—alongside **F1-Score**, **Precision**, **Recall**, and **Brier Score**. Optimal operating thresholds $\tau^*$ are chosen solely from training out-of-fold Precision-Recall curves:

$$\tau^* = \arg\max_{\tau} \frac{2 \cdot \text{Precision}(\tau) \cdot \text{Recall}(\tau)}{\text{Precision}(\tau) + \text{Recall}(\tau)}$$

### 4.2 Candidate Model Configurations & Benchmark Results

Four diverse classifier families configured for class imbalance were benchmarked (Table 4):
1. **Logistic Regression:** `class_weight="balanced"`, `max_iter=1000`, `random_state=42`.
2. **Random Forest:** `n_estimators=300`, `max_depth=12`, `min_samples_leaf=5`, `class_weight="balanced"`, `random_state=42`.
3. **XGBoost:** `n_estimators=300`, `learning_rate=0.05`, `max_depth=4`, `subsample=0.8`, `colsample_bytree=0.8`, `scale_pos_weight=3.91`, `eval_metric="logloss"`, `random_state=42`.
4. **LightGBM:** `n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`, `subsample=0.8`, `colsample_bytree=0.8`, `class_weight="balanced"`, `random_state=42`.

| Model | 5-Fold CV ROC-AUC | 5-Fold CV PR-AUC | CV Opt. F1 ($\tau^*$) | Test ROC-AUC | Test PR-AUC | Test F1 (Opt. $\tau^*$) | Test Precision / Recall | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | `0.7656` | `0.4606` | `0.4981` (`0.5657`) | `0.7749` | `0.4660` | `0.5025` | `0.4276` / `0.6093` | `0.1946` |
| Random Forest | `0.8563` | `0.6717` | `0.6187` (`0.5573`) | `0.8584` | `0.6995` | `0.6180` | `0.6028` / `0.6339` | `0.1328` |
| LightGBM | `0.8543` | `0.6821` | `0.6161` (`0.5096`) | `0.8556` | `0.7006` | `0.6185` | `0.5720` / `0.6732` | `0.1221` |
| **XGBoost (Base Winner)** | **`0.8605`** | **`0.6940`** | **`0.6265`** (`0.6049`) | **`0.8629`** | **`0.7132`** | **`0.6320`** | `0.6096` / `0.6560` | `0.1350` |

*Table 4: Five-fold stratified CV and held-out test benchmarks across uncalibrated candidate models.*

Tree ensembles decisively outperform the linear Logistic Regression baseline (`+0.088` test ROC-AUC and `+0.2472` test PR-AUC for XGBoost), confirming the importance of capturing non-linear interactions such as `NumOfProducts` and `Age`. XGBoost won on both 5-fold CV PR-AUC (`0.6940`) and CV ROC-AUC (`0.8605`).

### 4.3 Post-Hoc Probability Calibration Study

Although `scale_pos_weight=3.91` enhances minority-class gradient emphasis, it shifts predicted log-odds upward, inflating uncalibrated probabilities (evidenced by the elevated optimal threshold $\tau^* = 0.6049$ and Brier Score $0.1350$). Because Phase 5 risk tiers apply fixed probability cutoffs (`0.30` and `0.65`), calibrated probabilities are essential. We evaluated 5-fold `CalibratedClassifierCV` wrapping cloned XGBoost under both Platt scaling (`sigmoid`) and non-parametric `isotonic` calibration (Table 5).

| Calibration Variant | CV ROC-AUC | CV PR-AUC | CV Brier | Test ROC-AUC | Test PR-AUC | Test F1 ($\tau^*$) | Test Brier | Mean Test $\hat{p}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uncalibrated XGBoost | `0.8605` | `0.6940` | `0.1332` | `0.8629` | `0.7132` | `0.6320` (`0.6049`) | `0.1350` | — |
| Sigmoid (Platt Scaling) | `0.8617` | `0.6944` | `0.1045` | `0.8647` | `0.7170` | `0.6341` (`0.3389`) | `0.1014` | `0.2057` |
| **Isotonic (Selected)** | `0.8610` | **`0.6946`** | **`0.1030`** | `0.8632` | `0.7169` | `0.6216` (`0.2729`) | **`0.0995`** | **`0.2042`** |

*Table 5: Post-hoc 5-fold probability calibration comparison on the winning XGBoost model.*

Selecting `isotonic` by lowest 5-fold CV Brier Score (`0.1030`) reduced held-out test Brier error by **$26.3\%$ relative** (`0.1350` $\to$ `0.0995`), slightly improved test ROC-AUC (`0.8629` $\to$ `0.8632`) and PR-AUC (`0.7132` $\to$ `0.7169`), and aligned the average predicted test probability (`0.2042`) almost identically with the ground-truth test churn rate (`0.2035`).

---

## 5. Global & Local Explainability via TreeSHAP

Because the final `churn_pipeline.joblib` encapsulates a 5-fold `CalibratedClassifierCV` over `XGBClassifier` base learners, `extract_tree_shap_values()` computes exact TreeSHAP attributions for each of the five fitted fold estimators on transformed inputs and averages them:

$$\phi_j(\mathbf{x}) = \frac{1}{K} \sum_{k=1}^{K} \phi_j^{(k)}(\mathbf{x}), \quad K = 5$$

Table 6 lists the global mean absolute SHAP rankings across the $2{,}000$ held-out test accounts (visualized in Figure 5).

| Rank | Feature | Mean $\|\text{SHAP}\|$ | Feature Type |
| :---: | :--- | :---: | :--- |
| `1` | `Age` | `0.8413` | Base Demographic |
| `2` | `NumOfProducts` | `0.7770` | Base Product Holding |
| `3` | `IsActiveMember` | `0.3272` | Base Engagement |
| `4` | `Gender_Male` | `0.2630` | Encoded Demographic |
| `5` | `Geography_Germany` | `0.2189` | Encoded Geography |
| `6` | `Balance` | `0.1577` | Base Financial |
| `7` | **`TenureToAgeRatio`** | **`0.1301`** | **Engineered Domain Ratio** |
| `8` | **`BalanceToSalaryRatio`** | **`0.1246`** | **Engineered Domain Ratio** |
| `9` | `EstimatedSalary` | `0.1215` | Base Financial |
| `10` | `CreditScore` | `0.1128` | Base Credit |
| `11` | **`EngagementScore`** | **`0.1093`** | **Engineered Composite** |
| `12` | **`ProductsPerTenure`** | **`0.0761`** | **Engineered Bundling Ratio** |
| `13` | **`IsZeroBalance`** | **`0.0530`** | **Engineered Flag** |
| `14` | `Tenure` | `0.0246` | Base Tenure |
| `15` | `Geography_Spain` | `0.0178` | Encoded Geography |
| `16` | `HasCrCard` | `0.0127` | Base Binary |

*Table 6: Global mean absolute TreeSHAP feature importance across the 2,000 held-out test accounts.*

Notably, four engineered features (`TenureToAgeRatio`, `BalanceToSalaryRatio`, `EngagementScore`, and `ProductsPerTenure`) all rank well above raw `Tenure` (`0.0246`) and raw `HasCrCard` (`0.0127`), demonstrating empirically that expressing tenure relative to customer age and combining engagement signals adds non-trivial predictive signal for gradient-boosted trees.

![Global SHAP Summary Plot](../outputs/shap_summary.png)
*Figure 5: Global TreeSHAP beeswarm summary across the held-out test set, illustrating feature impact direction and magnitude.*

---

## 6. Risk Stratification & Retention Decision Engine (Pipeline 4)

Pipeline 4 (`src/scoring.py`) operationalizes calibrated probabilities across all $10{,}000$ accounts in `European_Bank.csv`, assigning each customer a `Risk_Tier`, `Operational_Priority`, `Top_Risk_Factor` (the highest positive risk-increasing SHAP attribution formatted with raw account context), and `Recommended_Action`, exported sorted by descending risk to `outputs/customer_risk_scores.csv` (Table 7).

| Risk Tier | Probability Band | Operational Priority | Portfolio Count (%) | Avg Predicted $\hat{p}$ | Actual Churned ($n$) | Realized Churn Rate | Recommended Bank Retention Action |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Low Risk** | $\hat{p} < 0.30$ | Standard Monitoring | `7,765` (`77.65%`) | `0.0910` | `539` | **`6.94%`** | Maintain automated digital newsletters and standard loyalty accrual; avoid unnecessary discount spend. |
| **Medium Risk** | $0.30 \le \hat{p} < 0.65$ | Proactive Digital Nudge | `1,328` (`13.28%`) | `0.4351` | `667` | **`50.23%`** | Trigger personalized in-app product tips, cash-back activation prompts, or check-in reminders for inactive users. |
| **High Risk** | $\hat{p} \ge 0.65$ | Immediate Intervention | `907` (`9.07%`) | `0.8509` | `831` | **`91.62%`** | Assign to Relationship Manager outbound queue; offer fee waivers, product restructuring (if 3+ products), or rate bonuses. |

*Table 7: Risk-tier stratification and realized churn rates across all 10,000 portfolio accounts.*

### 6.1 Empirical Validation & Economic Impact

1. **Monotonic Calibration Alignment:** Realized churn progresses sharply and monotonically across bands (`6.94%` $\to$ `50.23%` $\to$ `91.62%`), with portfolio-wide mean predicted churn (`0.2056`) aligning closely with the empirical baseline (`0.2037`).
2. **Intervention Concentration Lift:** The **High Risk** tier flags just `907` accounts (`9.07%` of the bank) yet captures `831` of `2,037` total churners (`40.8%` recall concentration) at a `91.62%` precision/hit rate—a **$4.5\times$ lift** over random outreach. Combining High and Medium tiers reaches `1,498` churning accounts (`73.5%` of total attrition) while leaving `77.65%` of accounts untouched by costly manual discounts.
3. **High-Risk Driver Composition:** Within the `907` High-Risk accounts, the top primary per-customer SHAP drivers are `Age` (`576` accounts), `NumOfProducts` (`276`), `Geography` (`38`), `CreditScore` (`8`), `Balance` (`5`), `IsActiveMember` (`3`), and `TenureToAgeRatio` (`1`).

---

## 7. Interactive Web Application & End-to-End Verification (Pipeline 5)

Pipeline 5 (`app.py`) delivers the model and ledger through a responsive **Streamlit (`1.68.0`) + Plotly (`7.2.0`)** web interface comprising three functional views:
- **Tab 1 — Executive Portfolio Overview:** Displays portfolio KPIs (`10,000` accounts, `20.37%` churn baseline, `907` High-Risk accounts, `ROC-AUC 0.8632` / `PR-AUC 0.7169`), interactive model comparison bar chart and benchmark table, segment charts (`Geography`, `NumOfProducts`, `Age`, `Risk_Tier`), and the global SHAP summary plot.
- **Tab 2 — Single Customer Risk Simulator:** Exposes interactive controls for all $10$ raw customer attributes, calls `explain_single_customer()` in real time, and renders a color-coded tier card, operational priority, retention action, and horizontal SHAP driver bar chart.
- **Tab 3 — Batch CSV Scoring Engine:** Validates uploaded CSV schemas against the $10$ required input features, scores accounts in bulk via `score_accounts()`, summarizes tier counts, filters by risk tier (including a `"Show High Risk accounts only"` toggle), and exports filtered retention CSV reports.

### 7.1 System Verification Results

- **End-to-End Pipeline Execution (`python run_all.py`):** All five backend phases (`src.phase1_verify`, `src.eda`, `src.features`, `src.train`, `src.scoring`) ran sequentially and exited cleanly with code `0` (`6m12s`).
- **Live Browser UI Verification (`http://127.0.0.1:8501/`):** Verified zero Streamlit exceptions across all three tabs:
  - *Tab 1:* All KPIs, benchmark table, and five Plotly charts rendered without error.
  - *Tab 2:* A default high-risk profile (`Germany`, `Female`, `Age=48`, `NumOfProducts=3`, `Inactive`) returned `High Risk` at `99.63%` probability (`NumOfProducts (3)` primary driver); updating inputs to `France`, `NumOfProducts=2`, and `Active` dynamically updated the prediction to `Low Risk` at `23.59%` (`Age (48 yrs)` primary driver).
  - *Tab 3:* Uploading a 25-row test CSV scored all 25 rows (`13` Low Risk, `3` Medium Risk, `9` High Risk), verified the High-Risk filter narrowing the table to the 9 High-Risk rows, and rendered the CSV download trigger cleanly.

---

## 8. Limitations & Future Work

1. **Cross-Sectional Snapshot (`Year = 2025`):** Because the dataset captures a single static snapshot without monthly balance velocity, transaction frequency, or customer service complaints, temporal churn lead times cannot be modeled directly. Incorporating rolling 3–6 month behavioral trends is a high-value extension.
2. **Propensity vs. Uplift Modeling:** High exit probability identifies *who* is likely to leave, not *who is persuadable* by an incentive ("persuadables" vs. "sure things"). Pairing this calibrated churn model with randomized retention A/B trials and causal uplift modeling would further optimize retention ROI.
3. **Hyperparameter Search & Drift Monitoring:** While untuned sensible defaults for XGBoost achieved `0.8632` ROC-AUC, Bayesian hyperparameter optimization (e.g., Optuna) inside nested CV and automated population stability index (PSI) drift checks on incoming production batches would strengthen long-term governance.

---

## 9. Conclusion

This work demonstrates how combining domain-grounded feature engineering, leakage-free `scikit-learn` pipelines, gradient boosting with isotonic probability calibration, and TreeSHAP explainability converts a static retail banking churn dataset into an operational retention decision system. By calibrating class-weighted XGBoost (`Brier Score = 0.0995`, `ROC-AUC = 0.8632`, `PR-AUC = 0.7169`) and stratifying $10{,}000$ accounts into actionable tiers, the system enables relationship teams to target $91.62\%$-churn High-Risk accounts immediately while preventing wasted retention incentives on the $77.65\%$ Low-Risk majority.

---

## Appendix A: Software Stack & Reproducibility

Executed and verified in `Python 3.14.3` with exact pinned versions in `requirements.txt`: `pandas==3.1.2`, `numpy==2.5.5`, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `lightgbm==4.7.0`, `shap==0.54.1`, `streamlit==1.68.0`, `plotly==7.2.0`, `joblib==1.6.0`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `nbformat==5.11.1`, `nbconvert==7.18.0`, and `ipykernel==7.4.0`.

```powershell
cd bank-churn-risk-scoring
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_all.py
streamlit run app.py
```
