"""Phase 3: Supervised Learning - Regression Models.

Implements:
- Simple Linear Regression (using strongest single predictor: log_votes)
- Multiple Linear Regression (using all preprocessed numeric + categorical features)
- Polynomial Regression (degree=2 on numeric features + categorical features)
- Ordinary Least Squares (OLS) statistical summary via statsmodels
- Evaluation metrics: MAE, MSE, RMSE, and R-squared (R2)
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from src.config import MODELS_DIR, OUTPUTS_DIR, TRAIN_TEST_SPLIT_PATH
from src.data_preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression evaluation metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def build_polynomial_regression_pipeline(degree: int = 2) -> Pipeline:
    """Build a leakage-free Pipeline applying PolynomialFeatures to numeric inputs."""
    numeric_poly = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=25,
                    sparse_output=False,
                ),
            ),
        ]
    )
    poly_preprocessor = ColumnTransformer(
        transformers=[
            ("num_poly", numeric_poly, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", poly_preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def fit_ols_statistical_summary(
    X_train_raw: pd.DataFrame, y_train: np.ndarray
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit Ordinary Least Squares (OLS) on numeric features for coefficient & p-value analysis."""
    X_num = X_train_raw[NUMERIC_FEATURES].copy()
    X_num["approx_cost"] = X_num["approx_cost"].fillna(X_num["approx_cost"].median())
    X_const = sm.add_constant(X_num, has_constant="add")
    ols_model = sm.OLS(y_train, X_const).fit()

    coef_table = pd.DataFrame(
        {
            "feature": ols_model.params.index,
            "coefficient": ols_model.params.values.round(6),
            "std_err": ols_model.bse.values.round(6),
            "t_stat": ols_model.tvalues.values.round(4),
            "p_value": ols_model.pvalues.values.round(6),
        }
    )
    summary_stats = {
        "r_squared": round(float(ols_model.rsquared), 4),
        "adj_r_squared": round(float(ols_model.rsquared_adj), 4),
        "f_statistic": round(float(ols_model.fvalue), 2),
        "f_pvalue": float(ols_model.f_pvalue),
        "aic": round(float(ols_model.aic), 2),
        "bic": round(float(ols_model.bic), 2),
        "n_observations": int(ols_model.nobs),
    }
    return coef_table, summary_stats


def run_regression_pipeline() -> pd.DataFrame:
    """Train Simple, Multiple, and Polynomial Regression models and save results."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PHASE 3: REGRESSION MODELS")
    print("=" * 70)

    data = joblib.load(TRAIN_TEST_SPLIT_PATH)
    X_train_raw: pd.DataFrame = data["X_train_raw"]
    X_test_raw: pd.DataFrame = data["X_test_raw"]
    X_train_proc: np.ndarray = data["X_train_processed"]
    X_test_proc: np.ndarray = data["X_test_processed"]
    y_train: np.ndarray = data["y_reg_train"]
    y_test: np.ndarray = data["y_reg_test"]

    results = []
    test_predictions = pd.DataFrame({"Actual_Rating": y_test})
    trained_models: dict[str, Any] = {}

    # 1. Simple Linear Regression (single strongest predictor: log_votes)
    log_votes_idx = NUMERIC_FEATURES.index("log_votes")
    X_train_simple = X_train_proc[:, [log_votes_idx]]
    X_test_simple = X_test_proc[:, [log_votes_idx]]

    simple_lr = LinearRegression()
    simple_lr.fit(X_train_simple, y_train)
    pred_train_simple = simple_lr.predict(X_train_simple)
    pred_test_simple = np.clip(simple_lr.predict(X_test_simple), 1.0, 5.0)

    results.append(
        {
            "Model": "Simple Linear Regression (log_votes)",
            "Train_R2": round(float(r2_score(y_train, pred_train_simple)), 4),
            **compute_regression_metrics(y_test, pred_test_simple),
        }
    )
    test_predictions["Simple_Linear_Regression"] = np.round(pred_test_simple, 3)
    trained_models["Simple Linear Regression"] = simple_lr

    # 2. Multiple Linear Regression (all preprocessed features)
    multi_lr = LinearRegression()
    multi_lr.fit(X_train_proc, y_train)
    pred_train_multi = multi_lr.predict(X_train_proc)
    pred_test_multi = np.clip(multi_lr.predict(X_test_proc), 1.0, 5.0)

    results.append(
        {
            "Model": "Multiple Linear Regression",
            "Train_R2": round(float(r2_score(y_train, pred_train_multi)), 4),
            **compute_regression_metrics(y_test, pred_test_multi),
        }
    )
    test_predictions["Multiple_Linear_Regression"] = np.round(pred_test_multi, 3)
    trained_models["Multiple Linear Regression"] = multi_lr

    # 3. Polynomial Regression (degree=2 on numeric features + categorical features)
    poly_pipe = build_polynomial_regression_pipeline(degree=2)
    poly_pipe.fit(X_train_raw, y_train)
    pred_train_poly = poly_pipe.predict(X_train_raw)
    pred_test_poly = np.clip(poly_pipe.predict(X_test_raw), 1.0, 5.0)

    results.append(
        {
            "Model": "Polynomial Regression (Degree 2)",
            "Train_R2": round(float(r2_score(y_train, pred_train_poly)), 4),
            **compute_regression_metrics(y_test, pred_test_poly),
        }
    )
    test_predictions["Polynomial_Regression"] = np.round(pred_test_poly, 3)
    trained_models["Polynomial Regression"] = poly_pipe

    # 4. Ordinary Least Squares (OLS) statistical summary
    ols_table, ols_stats = fit_ols_statistical_summary(X_train_raw, y_train)
    ols_table.to_csv(OUTPUTS_DIR / "ols_coefficients.csv", index=False)
    with open(OUTPUTS_DIR / "ols_summary.json", "w", encoding="utf-8") as f:
        json.dump(ols_stats, f, indent=2)

    results_df = pd.DataFrame(results).sort_values(by="RMSE", ascending=True).reset_index(drop=True)
    results_df.to_csv(OUTPUTS_DIR / "regression_base_results.csv", index=False)
    test_predictions.to_csv(OUTPUTS_DIR / "regression_predictions.csv", index=False)

    joblib.dump(trained_models, MODELS_DIR / "regression_base_models.pkl")
    # Save best linear/polynomial model temporarily as regression_model.pkl (updated after neural/ensemble models)
    joblib.dump(poly_pipe if results_df.iloc[0]["Model"].startswith("Polynomial") else multi_lr, MODELS_DIR / "regression_model.pkl")

    print("Regression Model Performance (Test Set):")
    print(results_df.to_string(index=False))
    print("\nOLS Statistical Summary (Numeric Predictors):")
    print(ols_table.to_string(index=False))
    print("\nOLS Fit Diagnostics:", ols_stats)

    return results_df


if __name__ == "__main__":
    run_regression_pipeline()
