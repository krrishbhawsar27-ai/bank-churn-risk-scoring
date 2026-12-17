"""Phase 1 Pipeline: Environment & Dataset Schema Verification."""

from __future__ import annotations

import importlib
import json
from typing import Any

import pandas as pd

from src.config import (
    DATA_PATH,
    EXPECTED_COLS,
    EXPECTED_ROWS,
    EXPECTED_YEAR,
    ID_COLUMN,
    OUTPUTS_DIR,
    PHASE1_AUDIT_PATH,
    RAW_COLUMNS,
    TARGET_COLUMN,
)

REQUIRED_PACKAGES = [
    "pandas",
    "numpy",
    "sklearn",
    "xgboost",
    "lightgbm",
    "shap",
    "streamlit",
    "plotly",
    "joblib",
]


def verify_environment() -> dict[str, str]:
    """Import core packages and return their installed versions."""
    versions: dict[str, str] = {}
    for pkg in REQUIRED_PACKAGES:
        module = importlib.import_module(pkg)
        versions[pkg] = getattr(module, "__version__", "unknown")
    return versions


def verify_dataset() -> dict[str, Any]:
    """Load European_Bank.csv and validate schema, nulls, keys, and summary stats."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    rows, cols = df.shape
    missing_cols = [c for c in RAW_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in RAW_COLUMNS]
    null_count = int(df.isna().sum().sum())
    unique_ids = int(df[ID_COLUMN].nunique())
    unique_years = sorted(int(y) for y in df["Year"].unique())
    churn_counts = {str(k): int(v) for k, v in df[TARGET_COLUMN].value_counts().sort_index().items()}
    churn_rate = round(float(df[TARGET_COLUMN].mean()), 4)

    checks = {
        "row_count_matches": rows == EXPECTED_ROWS,
        "col_count_matches": cols == EXPECTED_COLS,
        "exact_columns_match": list(df.columns) == RAW_COLUMNS,
        "zero_nulls": null_count == 0,
        "unique_customer_ids": unique_ids == EXPECTED_ROWS,
        "constant_year_2025": unique_years == [EXPECTED_YEAR],
    }

    if not all(checks.values()):
        failed = [k for k, passed in checks.items() if not passed]
        raise ValueError(f"Dataset audit failed checks: {failed}")

    return {
        "data_path": str(DATA_PATH),
        "shape": [rows, cols],
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "null_count": null_count,
        "unique_customer_ids": unique_ids,
        "unique_years": unique_years,
        "churn_counts": churn_counts,
        "churn_rate": churn_rate,
        "checks": checks,
    }


def main() -> None:
    """Run full Phase 1 verification and persist audit artifact."""
    versions = verify_environment()
    dataset_audit = verify_dataset()
    report = {
        "phase": "Phase 1 - Workspace Scaffolding & Data Ingestion",
        "status": "PASSED",
        "package_versions": versions,
        "dataset_audit": dataset_audit,
    }
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    PHASE1_AUDIT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
