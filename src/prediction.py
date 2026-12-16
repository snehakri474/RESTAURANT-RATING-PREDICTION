"""Unified Prediction Service (loads saved joblib models, never retrains at runtime).

Supports:
- Input validation for restaurant characteristics
- Single-model numerical rating prediction & multi-model regression comparison
- Single-model rating category prediction & multi-model classification comparison
- Consistent preprocessing matching training data
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    MODELS_DIR,
    OUTPUTS_DIR,
    PREPROCESSOR_PATH,
    RATING_CLASSES,
    classify_rating,
)
from src.data_preprocessing import NUMERIC_FEATURES, prepare_single_input


def validate_restaurant_input(
    approx_cost: float,
    votes: int,
    city: str,
    primary_cuisine: str,
    primary_rest_type: str,
    online_order: str,
    book_table: str,
    listed_in_type: str = "Delivery",
    cuisine_count: int = 1,
    rest_type_count: int = 1,
) -> dict[str, Any]:
    """Validate user inputs before preprocessing and model inference."""
    errors: list[str] = []

    if approx_cost is None or float(approx_cost) < 20 or float(approx_cost) > 50000:
        errors.append("Average Cost for Two must be between ₹20 and ₹50,000.")
    if votes is None or int(votes) < 0 or int(votes) > 100000:
        errors.append("Number of Votes must be between 0 and 100,000.")
    if not str(city or "").strip():
        errors.append("City / Zone cannot be empty.")
    if not str(primary_cuisine or "").strip():
        errors.append("Primary Cuisine cannot be empty.")
    if not str(primary_rest_type or "").strip():
        errors.append("Restaurant Type cannot be empty.")
    if str(online_order).strip().lower() not in {"yes", "no"}:
        errors.append("Online Delivery must be 'Yes' or 'No'.")
    if str(book_table).strip().lower() not in {"yes", "no"}:
        errors.append("Table Booking must be 'Yes' or 'No'.")
    if int(cuisine_count) < 1 or int(cuisine_count) > 15:
        errors.append("Number of Cuisines must be between 1 and 15.")
    if int(rest_type_count) < 1 or int(rest_type_count) > 10:
        errors.append("Number of Restaurant Types must be between 1 and 10.")

    if errors:
        raise ValueError(" ".join(errors))

    return {
        "approx_cost": float(approx_cost),
        "votes": int(votes),
        "city": str(city).strip(),
        "primary_cuisine": str(primary_cuisine).strip(),
        "primary_rest_type": str(primary_rest_type).strip(),
        "online_order": "Yes" if str(online_order).strip().lower() == "yes" else "No",
        "book_table": "Yes" if str(book_table).strip().lower() == "yes" else "No",
        "listed_in_type": str(listed_in_type).strip() or "Delivery",
        "cuisine_count": int(cuisine_count),
        "rest_type_count": int(rest_type_count),
    }


class RatingPredictor:
    """Loads persisted preprocessor, regression models, and classification models."""

    def __init__(self) -> None:
        self.preprocessor = joblib.load(PREPROCESSOR_PATH)
        self.best_reg_bundle = joblib.load(MODELS_DIR / "regression_model.pkl")
        self.best_clf_bundle = joblib.load(MODELS_DIR / "classification_model.pkl")

        base_regs = joblib.load(MODELS_DIR / "regression_base_models.pkl")
        base_clfs = joblib.load(MODELS_DIR / "classification_base_models.pkl")
        mlp_models = joblib.load(MODELS_DIR / "mlp_models.pkl")
        ensembles = joblib.load(MODELS_DIR / "ensemble_models.pkl")

        self.regression_models: dict[str, Any] = {
            "Simple Linear Regression (log_votes)": base_regs["Simple Linear Regression"],
            "Multiple Linear Regression": base_regs["Multiple Linear Regression"],
            "Polynomial Regression (Degree 2)": base_regs["Polynomial Regression"],
            "MLP Regressor (64, 32)": mlp_models["mlp_regressor"],
            **ensembles["regressors"],
        }

        self.classification_models: dict[str, Any] = {
            **base_clfs,
            "MLP Classifier (64, 32)": mlp_models["mlp_classifier"],
            **ensembles["classifiers"],
        }

        self.reg_metrics_df = pd.read_csv(OUTPUTS_DIR / "all_regression_results.csv")
        self.clf_metrics_df = pd.read_csv(OUTPUTS_DIR / "all_classification_results.csv")

    @property
    def best_regression_name(self) -> str:
        return str(self.best_reg_bundle["model_name"])

    @property
    def best_classification_name(self) -> str:
        return str(self.best_clf_bundle["model_name"])

    def get_regression_model_names(self) -> list[str]:
        return list(self.reg_metrics_df["Model"])

    def get_classification_model_names(self) -> list[str]:
        return list(self.clf_metrics_df["Model"])

    def _predict_single_regressor(
        self,
        model_name: str,
        input_df: pd.DataFrame,
        X_proc: np.ndarray,
    ) -> float:
        model = self.regression_models[model_name]
        if model_name == "Polynomial Regression (Degree 2)":
            raw_pred = float(model.predict(input_df)[0])
        elif model_name == "Simple Linear Regression (log_votes)":
            log_votes_idx = NUMERIC_FEATURES.index("log_votes")
            raw_pred = float(model.predict(X_proc[:, [log_votes_idx]])[0])
        else:
            raw_pred = float(model.predict(X_proc)[0])
        return round(float(np.clip(raw_pred, 1.0, 5.0)), 2)

    def predict_regression(
        self,
        input_df: pd.DataFrame,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Predict numerical restaurant rating using a saved regression model."""
        chosen_name = model_name or self.best_regression_name
        if chosen_name not in self.regression_models:
            raise ValueError(f"Unknown regression model: {chosen_name}")

        X_proc = self.preprocessor.transform(input_df)
        predicted_rating = self._predict_single_regressor(chosen_name, input_df, X_proc)
        metrics_row = (
            self.reg_metrics_df[self.reg_metrics_df["Model"] == chosen_name]
            .iloc[0]
            .to_dict()
        )
        return {
            "predicted_rating": predicted_rating,
            "derived_category": classify_rating(predicted_rating),
            "model_used": chosen_name,
            "metrics": metrics_row,
        }

    def compare_regression_models(self, input_df: pd.DataFrame) -> pd.DataFrame:
        """Run the same preprocessed input through every saved regression model."""
        X_proc = self.preprocessor.transform(input_df)
        rows = []
        for _, metric_row in self.reg_metrics_df.iterrows():
            name = str(metric_row["Model"])
            pred = self._predict_single_regressor(name, input_df, X_proc)
            rows.append(
                {
                    "Model": name,
                    "Predicted Rating": pred,
                    "Derived Category": classify_rating(pred),
                    "Test R²": round(float(metric_row["R2"]), 4),
                    "Test RMSE": round(float(metric_row["RMSE"]), 4),
                    "Test MAE": round(float(metric_row["MAE"]), 4),
                }
            )
        return pd.DataFrame(rows)

    def _predict_single_classifier(
        self,
        model_name: str,
        X_proc: np.ndarray,
    ) -> tuple[str, dict[str, float] | None]:
        model = self.classification_models[model_name]
        pred_idx = int(model.predict(X_proc)[0])
        predicted_category = RATING_CLASSES[pred_idx]

        probabilities: dict[str, float] | None = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_proc)[0]
            probabilities = {
                cls_name: round(float(prob) * 100, 2)
                for cls_name, prob in zip(RATING_CLASSES, probs)
            }
        return predicted_category, probabilities

    def predict_classification(
        self,
        input_df: pd.DataFrame,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Predict rating category and class probabilities using a saved classifier."""
        chosen_name = model_name or self.best_classification_name
        if chosen_name not in self.classification_models:
            raise ValueError(f"Unknown classification model: {chosen_name}")

        X_proc = self.preprocessor.transform(input_df)
        predicted_category, probabilities = self._predict_single_classifier(chosen_name, X_proc)

        metrics_row = (
            self.clf_metrics_df[self.clf_metrics_df["Model"] == chosen_name]
            .iloc[0]
            .to_dict()
        )
        return {
            "predicted_category": predicted_category,
            "probabilities_pct": probabilities,
            "model_used": chosen_name,
            "metrics": metrics_row,
        }

    def compare_classification_models(self, input_df: pd.DataFrame) -> pd.DataFrame:
        """Run the same preprocessed input through every saved classification model."""
        X_proc = self.preprocessor.transform(input_df)
        rows = []
        for _, metric_row in self.clf_metrics_df.iterrows():
            name = str(metric_row["Model"])
            pred_cat, probs = self._predict_single_classifier(name, X_proc)
            rows.append(
                {
                    "Model": name,
                    "Predicted Category": pred_cat,
                    "Low Rated (%)": probs["Low Rated"] if probs else np.nan,
                    "Average Rated (%)": probs["Average Rated"] if probs else np.nan,
                    "Highly Rated (%)": probs["Highly Rated"] if probs else np.nan,
                    "Test Accuracy": round(float(metric_row["Accuracy"]), 4),
                    "Test F1": round(float(metric_row["F1_Score"]), 4),
                    "Test ROC-AUC": round(float(metric_row["ROC_AUC"]), 4),
                }
            )
        return pd.DataFrame(rows)

    def predict_all(
        self,
        approx_cost: float,
        votes: int,
        city: str,
        primary_cuisine: str,
        primary_rest_type: str,
        online_order: str,
        book_table: str,
        listed_in_type: str = "Delivery",
        cuisine_count: int = 1,
        rest_type_count: int = 1,
        regression_model_name: str | None = None,
        classification_model_name: str | None = None,
    ) -> dict[str, Any]:
        """Validate user input and return both numerical rating & category predictions."""
        clean = validate_restaurant_input(
            approx_cost=approx_cost,
            votes=votes,
            city=city,
            primary_cuisine=primary_cuisine,
            primary_rest_type=primary_rest_type,
            online_order=online_order,
            book_table=book_table,
            listed_in_type=listed_in_type,
            cuisine_count=cuisine_count,
            rest_type_count=rest_type_count,
        )
        input_df = prepare_single_input(**clean)
        reg_out = self.predict_regression(input_df, model_name=regression_model_name)
        clf_out = self.predict_classification(input_df, model_name=classification_model_name)
        return {
            "validated_input": clean,
            "regression": reg_out,
            "classification": clf_out,
        }


if __name__ == "__main__":
    predictor = RatingPredictor()
    sample = predictor.predict_all(
        approx_cost=900,
        votes=350,
        city="Koramangala 5th Block",
        primary_cuisine="North Indian",
        primary_rest_type="Casual Dining",
        online_order="Yes",
        book_table="Yes",
        listed_in_type="Dine-out",
        cuisine_count=2,
        rest_type_count=1,
    )
    print("Sample Prediction Output:")
    print(sample)
