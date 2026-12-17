"""Central configuration and schema contract across all project pipelines."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "European_Bank.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EDA_PLOTS_DIR = OUTPUTS_DIR / "eda_plots"

MODEL_PATH = MODELS_DIR / "churn_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
RISK_SCORES_PATH = OUTPUTS_DIR / "customer_risk_scores.csv"
SHAP_SUMMARY_PATH = OUTPUTS_DIR / "shap_summary.png"
PHASE1_AUDIT_PATH = OUTPUTS_DIR / "phase1_audit.json"
PHASE2_SUMMARY_PATH = OUTPUTS_DIR / "phase2_eda_summary.json"
PHASE5_SUMMARY_PATH = OUTPUTS_DIR / "phase5_scoring_summary.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET_COLUMN = "Exited"
ID_COLUMN = "CustomerId"
DROP_COLUMNS = ["Year", "CustomerId", "Surname"]

RAW_COLUMNS = [
    "Year",
    "CustomerId",
    "Surname",
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Exited",
]

EXPECTED_ROWS = 10000
EXPECTED_COLS = 14
EXPECTED_YEAR = 2025

CATEGORICAL_FEATURES = ["Geography", "Gender"]
BASE_NUMERIC_FEATURES = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
ENGINEERED_FEATURES = [
    "BalanceToSalaryRatio",
    "TenureToAgeRatio",
    "IsZeroBalance",
    "EngagementScore",
    "ProductsPerTenure",
]

RISK_THRESHOLDS = {
    "low_max": 0.30,
    "high_min": 0.65,
}
