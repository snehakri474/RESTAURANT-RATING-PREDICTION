"""Unified Prediction Service (loads saved joblib models, never retrains at runtime).

Supports:
- Predicting numerical rating with the best regression model or any named model
- Predicting rating category (Low / Average / Highly Rated) + class probabilities
- Validating user input and applying the exact Phase 1 preprocessing pipeline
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

    def predict_regression(
        self,
        input_df: pd.DataFrame,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Predict numerical restaurant rating using a saved regression model."""
        chosen_name = model_name or self.best_regression_name
        model = self.regression_models[chosen_name]

        if chosen_name == "Polynomial Regression (Degree 2)":
            raw_pred = float(model.predict(input_df)[0])
        elif chosen_name == "Simple Linear Regression (log_votes)":
            X_proc = self.preprocessor.transform(input_df)
            log_votes_idx = NUMERIC_FEATURES.index("log_votes")
            raw_pred = float(model.predict(X_proc[:, [log_votes_idx]])[0])
        else:
            X_proc = self.preprocessor.transform(input_df)
            raw_pred = float(model.predict(X_proc)[0])

        predicted_rating = round(float(np.clip(raw_pred, 1.0, 5.0)), 2)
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

    def predict_classification(
        self,
        input_df: pd.DataFrame,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Predict rating category and class probabilities using a saved classifier."""
        chosen_name = model_name or self.best_classification_name
        model = self.classification_models[chosen_name]
        X_proc = self.preprocessor.transform(input_df)

        pred_idx = int(model.predict(X_proc)[0])
        predicted_category = RATING_CLASSES[pred_idx]

        probabilities: dict[str, float] | None = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_proc)[0]
            probabilities = {
                cls_name: round(float(prob) * 100, 2)
                for cls_name, prob in zip(RATING_CLASSES, probs)
            }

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
        input_df = prepare_single_input(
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
        reg_out = self.predict_regression(input_df, model_name=regression_model_name)
        clf_out = self.predict_classification(input_df, model_name=classification_model_name)
        return {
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
