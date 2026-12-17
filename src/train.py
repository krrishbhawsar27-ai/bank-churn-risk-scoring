"""Phase 4 Pipeline: Multi-Model Training, Stratified CV, Calibration & SHAP Explainability."""

from __future__ import annotations

import json
import warnings
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.config import (
    CV_FOLDS,
    DATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    SHAP_SUMMARY_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.features import build_model_pipeline


def get_candidate_models() -> dict[str, BaseEstimator]:
    """Return the four candidate classifiers configured for imbalanced churn."""
    return {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=3.91,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def find_optimal_f1_threshold(y_true: pd.Series | np.ndarray, y_prob: np.ndarray) -> float:
    """Select the probability threshold maximizing F1 along the precision-recall curve."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.50
    f1_scores = (2.0 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-12
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray, y_prob: np.ndarray, threshold: float = 0.50
) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, F1, Precision, Recall, and Brier score."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "threshold": round(float(threshold), 4),
    }


def extract_tree_shap_values(
    estimator: BaseEstimator, X_transformed: pd.DataFrame
) -> np.ndarray:
    """Compute class-1 SHAP values for raw or calibrated tree-based estimators."""
    if isinstance(estimator, CalibratedClassifierCV):
        fold_shaps = [
            extract_tree_shap_values(cal.estimator, X_transformed)
            for cal in estimator.calibrated_classifiers_
        ]
        return np.mean(fold_shaps, axis=0)

    explainer = shap.TreeExplainer(estimator)
    shap_vals = explainer.shap_values(X_transformed)
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1], dtype=float)
    arr = np.asarray(shap_vals, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def save_shap_summary_plot(
    shap_values: np.ndarray,
    X_transformed: pd.DataFrame,
    output_path: Any = SHAP_SUMMARY_PATH,
) -> list[dict[str, float | str]]:
    """Save SHAP beeswarm summary plot and return ranked mean |SHAP| feature importance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 7), dpi=200)
    shap.summary_plot(shap_values, X_transformed, show=False, max_display=16)
    plt.title("Global SHAP Feature Impact on Bank Churn Prediction", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close("all")

    mean_abs = np.abs(shap_values).mean(axis=0)
    ranking = sorted(
        [
            {"feature": str(feat), "mean_abs_shap": round(float(val), 4)}
            for feat, val in zip(X_transformed.columns, mean_abs)
        ],
        key=lambda item: item["mean_abs_shap"],
        reverse=True,
    )
    return ranking


def train_and_evaluate() -> dict[str, Any]:
    """Run full Phase 4 training, 5-fold CV benchmark, calibration, and SHAP export."""
    warnings.filterwarnings("ignore", category=UserWarning)

    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    candidates = get_candidate_models()

    model_results: dict[str, Any] = {}
    fitted_uncalibrated: dict[str, Any] = {}

    for name, clf in candidates.items():
        pipe = build_model_pipeline(clone(clf))
        oof_probs = cross_val_predict(
            pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        cv_opt_thresh = find_optimal_f1_threshold(y_train, oof_probs)
        cv_default_metrics = compute_classification_metrics(y_train, oof_probs, threshold=0.50)
        cv_opt_metrics = compute_classification_metrics(y_train, oof_probs, threshold=cv_opt_thresh)

        pipe.fit(X_train, y_train)
        fitted_uncalibrated[name] = pipe
        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_default_metrics = compute_classification_metrics(y_test, test_probs, threshold=0.50)
        test_opt_metrics = compute_classification_metrics(y_test, test_probs, threshold=cv_opt_thresh)

        model_results[name] = {
            "cv_5fold_default_threshold": cv_default_metrics,
            "cv_5fold_optimal_f1": cv_opt_metrics,
            "test_default_threshold": test_default_metrics,
            "test_optimal_f1": test_opt_metrics,
        }

    # Select winning base model by 5-fold CV PR-AUC (tie-breaker: CV ROC-AUC)
    best_model_name = max(
        model_results.keys(),
        key=lambda m: (
            model_results[m]["cv_5fold_optimal_f1"]["pr_auc"],
            model_results[m]["cv_5fold_optimal_f1"]["roc_auc"],
        ),
    )

    # Calibrate winning classifier probabilities (compare sigmoid vs. isotonic on CV Brier score)
    best_base_clf = candidates[best_model_name]
    calibration_comparison: dict[str, Any] = {}
    best_cal_method = "sigmoid"
    best_cal_brier = float("inf")
    best_calibrated_pipeline = None

    for method in ("sigmoid", "isotonic"):
        cal_clf = CalibratedClassifierCV(
            estimator=clone(best_base_clf),
            method=method,
            cv=cv,
        )
        cal_pipe = build_model_pipeline(cal_clf)
        cal_oof_probs = cross_val_predict(
            cal_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        cal_cv_thresh = find_optimal_f1_threshold(y_train, cal_oof_probs)
        cal_cv_metrics = compute_classification_metrics(y_train, cal_oof_probs, threshold=cal_cv_thresh)

        cal_pipe.fit(X_train, y_train)
        cal_test_probs = cal_pipe.predict_proba(X_test)[:, 1]
        cal_test_metrics = compute_classification_metrics(y_test, cal_test_probs, threshold=cal_cv_thresh)

        calibration_comparison[method] = {
            "cv_5fold_optimal_f1": cal_cv_metrics,
            "test_optimal_f1": cal_test_metrics,
            "test_mean_predicted_prob": round(float(cal_test_probs.mean()), 4),
        }

        if cal_cv_metrics["brier_score"] < best_cal_brier:
            best_cal_brier = cal_cv_metrics["brier_score"]
            best_cal_method = method
            best_calibrated_pipeline = cal_pipe

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_calibrated_pipeline, MODEL_PATH)

    # Generate SHAP global explainability on held-out test sample using the calibrated tree ensemble
    feat_eng = best_calibrated_pipeline.named_steps["feature_engineer"]
    preproc = best_calibrated_pipeline.named_steps["preprocessor"]
    X_test_transformed = preproc.transform(feat_eng.transform(X_test))
    cal_estimator = best_calibrated_pipeline.named_steps["classifier"]
    shap_values = extract_tree_shap_values(cal_estimator, X_test_transformed)
    shap_ranking = save_shap_summary_plot(shap_values, X_test_transformed, SHAP_SUMMARY_PATH)

    metrics_payload = {
        "phase": "Phase 4 - Model Training, Stratified CV, Calibration & SHAP",
        "split_config": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_churn_rate": round(float(y_train.mean()), 4),
            "test_churn_rate": round(float(y_test.mean()), 4),
            "cv_folds": CV_FOLDS,
            "random_state": RANDOM_STATE,
        },
        "candidate_models": model_results,
        "winning_base_model": best_model_name,
        "winning_calibration_method": best_cal_method,
        "calibration_comparison": calibration_comparison,
        "optimal_threshold": calibration_comparison[best_cal_method]["cv_5fold_optimal_f1"]["threshold"],
        "final_model_test_metrics": calibration_comparison[best_cal_method]["test_optimal_f1"],
        "shap_global_feature_importance": shap_ranking,
        "artifacts": {
            "model_path": str(MODEL_PATH),
            "metrics_path": str(METRICS_PATH),
            "shap_summary_path": str(SHAP_SUMMARY_PATH),
        },
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(json.dumps(summary, indent=2))
