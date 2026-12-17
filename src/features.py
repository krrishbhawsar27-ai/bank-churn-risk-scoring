"""Phase 3 Pipeline: Leakage-Free Feature Engineering & Preprocessing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config import (
    BASE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    DROP_COLUMNS,
    ENGINEERED_FEATURES,
    TARGET_COLUMN,
)

BINARY_MODEL_FEATURES = ["HasCrCard", "IsActiveMember", "IsZeroBalance"]
CONTINUOUS_MODEL_FEATURES = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
    "BalanceToSalaryRatio",
    "TenureToAgeRatio",
    "EngagementScore",
    "ProductsPerTenure",
]
REQUIRED_INPUT_FEATURES = CATEGORICAL_FEATURES + BASE_NUMERIC_FEATURES


class BankFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain banking churn features and drop non-predictive identifier columns.

    Accepts either the full 14-column training schema or the 10-column inference schema
    (omitting Year, CustomerId, Surname, and Exited) so training, batch scoring, and
    real-time UI inputs execute the exact same transformation logic.
    """

    def __init__(self, drop_columns: tuple[str, ...] | list[str] | None = None) -> None:
        self.drop_columns = drop_columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "BankFeatureEngineer":
        """Validate required schema columns and record deterministic output names."""
        df = self._to_dataframe(X)
        missing = [col for col in REQUIRED_INPUT_FEATURES if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")
        self.feature_names_out_ = list(CATEGORICAL_FEATURES) + list(BASE_NUMERIC_FEATURES) + list(ENGINEERED_FEATURES)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Drop identifier/target columns and append the 5 engineered banking features."""
        df = self._to_dataframe(X).copy()

        cols_to_drop = list(self.drop_columns) if self.drop_columns is not None else list(DROP_COLUMNS)
        if TARGET_COLUMN not in cols_to_drop:
            cols_to_drop.append(TARGET_COLUMN)
        df = df.drop(columns=cols_to_drop, errors="ignore")

        missing = [col for col in REQUIRED_INPUT_FEATURES if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required input columns during transform: {missing}")

        age = pd.to_numeric(df["Age"], errors="raise").astype(float)
        tenure = pd.to_numeric(df["Tenure"], errors="raise").astype(float)
        balance = pd.to_numeric(df["Balance"], errors="raise").astype(float)
        salary = pd.to_numeric(df["EstimatedSalary"], errors="raise").astype(float)
        num_products = pd.to_numeric(df["NumOfProducts"], errors="raise").astype(float)
        is_active = pd.to_numeric(df["IsActiveMember"], errors="raise").astype(int)
        has_card = pd.to_numeric(df["HasCrCard"], errors="raise").astype(int)

        df["BalanceToSalaryRatio"] = balance / (salary + 1.0)
        df["TenureToAgeRatio"] = np.where(age > 0.0, tenure / age, 0.0)
        df["IsZeroBalance"] = (balance == 0.0).astype(int)
        df["EngagementScore"] = is_active + has_card
        df["ProductsPerTenure"] = num_products / (tenure + 1.0)

        ordered_cols = list(CATEGORICAL_FEATURES) + list(BASE_NUMERIC_FEATURES) + list(ENGINEERED_FEATURES)
        return df[ordered_cols]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return output feature names for downstream scikit-learn introspection."""
        names = getattr(
            self,
            "feature_names_out_",
            list(CATEGORICAL_FEATURES) + list(BASE_NUMERIC_FEATURES) + list(ENGINEERED_FEATURES),
        )
        return np.asarray(names, dtype=object)

    @staticmethod
    def _to_dataframe(X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X)


def build_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer for categorical one-hot encoding and robust numeric scaling."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("continuous", RobustScaler(), CONTINUOUS_MODEL_FEATURES),
            ("binary", "passthrough", BINARY_MODEL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def build_preprocessing_pipeline() -> Pipeline:
    """Create a serializable preprocessing Pipeline (feature engineering + column transforms)."""
    return Pipeline(
        steps=[
            ("feature_engineer", BankFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
        ]
    )


def build_model_pipeline(classifier: BaseEstimator) -> Pipeline:
    """Wrap preprocessing pipeline and a classifier into one end-to-end Pipeline."""
    return Pipeline(
        steps=[
            ("feature_engineer", BankFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def _run_verification() -> None:
    """Smoke-test Phase 3 pipeline on training schema, 10-col UI input, clone, and joblib."""
    import json
    import tempfile
    from pathlib import Path

    import joblib
    from sklearn.base import clone
    from sklearn.model_selection import train_test_split

    from src.config import DATA_PATH, RANDOM_STATE, TEST_SIZE

    raw_df = pd.read_csv(DATA_PATH)
    X = raw_df.drop(columns=[TARGET_COLUMN])
    y = raw_df[TARGET_COLUMN]

    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    pipe = build_preprocessing_pipeline()
    X_train_proc = pipe.fit_transform(X_train, y_train)
    X_test_proc = pipe.transform(X_test)

    # Simulate single-customer 10-column live Streamlit inference payload
    live_input = X_test[REQUIRED_INPUT_FEATURES].iloc[[0]].copy()
    live_proc = pipe.transform(live_input)

    # Verify scikit-learn clone & joblib serialization round-trip
    cloned_pipe = clone(pipe)
    cloned_pipe.fit(X_train, y_train)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "test_preprocessor.joblib"
        joblib.dump(pipe, tmp_path)
        reloaded_pipe = joblib.load(tmp_path)
        reloaded_proc = reloaded_pipe.transform(live_input)
        assert np.allclose(live_proc.to_numpy(), reloaded_proc.to_numpy()), "Joblib round-trip mismatch"

    summary = {
        "phase": "Phase 3 - Leakage-Free Feature Engineering & Preprocessing",
        "status": "PASSED",
        "train_input_shape": list(X_train.shape),
        "train_transformed_shape": list(X_train_proc.shape),
        "test_transformed_shape": list(X_test_proc.shape),
        "live_10col_transformed_shape": list(live_proc.shape),
        "nulls_after_transform": int(X_train_proc.isna().sum().sum() + X_test_proc.isna().sum().sum()),
        "engineered_features": ENGINEERED_FEATURES,
        "output_columns": list(X_train_proc.columns),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _run_verification()
