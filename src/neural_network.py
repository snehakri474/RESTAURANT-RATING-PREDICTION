"""Phase 6B: Feedforward Neural Networks - Multi-Layer Perceptron.

Implements:
- MLPRegressor (2 hidden layers: 64 -> 32 neurons, ReLU activation, Adam optimizer)
- MLPClassifier (2 hidden layers: 64 -> 32 neurons, ReLU activation, Adam optimizer)
- Training loss curves and complete evaluation against regression & classification metrics
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPClassifier, MLPRegressor

from src.classification import evaluate_classifier, get_ordered_label_encoder
from src.config import MODELS_DIR, OUTPUTS_DIR, RANDOM_STATE, RATING_CLASSES, TRAIN_TEST_SPLIT_PATH
from src.regression import compute_regression_metrics


def run_neural_network_pipeline() -> dict[str, Any]:
    """Train and evaluate Feedforward MLP Regressor and Classifier."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PHASE 6B: FEEDFORWARD NEURAL NETWORKS - MLP")
    print("=" * 70)

    data = joblib.load(TRAIN_TEST_SPLIT_PATH)
    X_train: np.ndarray = data["X_train_processed"]
    X_test: np.ndarray = data["X_test_processed"]
    y_reg_train: np.ndarray = data["y_reg_train"]
    y_reg_test: np.ndarray = data["y_reg_test"]

    le = get_ordered_label_encoder()
    y_clf_train = le.transform(data["y_clf_train"])
    y_clf_test = le.transform(data["y_clf_test"])

    # 1. MLP Regressor
    mlp_reg = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.01,
        learning_rate_init=0.001,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
    )
    mlp_reg.fit(X_train, y_reg_train)

    pred_reg_train = mlp_reg.predict(X_train)
    pred_reg_test = np.clip(mlp_reg.predict(X_test), 1.0, 5.0)
    mlp_reg_row = {
        "Model": "MLP Regressor (64, 32)",
        "Train_R2": round(float(r2_score(y_reg_train, pred_reg_train)), 4),
        **compute_regression_metrics(y_reg_test, pred_reg_test),
    }
    reg_df = pd.DataFrame([mlp_reg_row])
    reg_df.to_csv(OUTPUTS_DIR / "mlp_regression_results.csv", index=False)

    # Append MLP predictions to regression_predictions.csv if present
    pred_path = OUTPUTS_DIR / "regression_predictions.csv"
    if pred_path.exists():
        preds_df = pd.read_csv(pred_path)
        preds_df["MLP_Regressor"] = np.round(pred_reg_test, 3)
        preds_df.to_csv(pred_path, index=False)

    # 2. MLP Classifier
    mlp_clf = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.01,
        learning_rate_init=0.001,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
    )
    mlp_clf.fit(X_train, y_clf_train)
    mlp_clf_row, mlp_cm = evaluate_classifier(
        "MLP Classifier (64, 32)",
        mlp_clf,
        X_train,
        y_clf_train,
        X_test,
        y_clf_test,
        len(RATING_CLASSES),
    )
    clf_df = pd.DataFrame([mlp_clf_row])
    clf_df.to_csv(OUTPUTS_DIR / "mlp_classification_results.csv", index=False)

    with open(OUTPUTS_DIR / "confusion_matrices_mlp.json", "w", encoding="utf-8") as f:
        json.dump(
            {"classes": RATING_CLASSES, "matrices": {"MLP Classifier (64, 32)": mlp_cm}},
            f,
            indent=2,
        )

    # Save training loss curves for visualization
    max_len = max(len(mlp_reg.loss_curve_), len(mlp_clf.loss_curve_))
    loss_df = pd.DataFrame(
        {
            "epoch": np.arange(1, max_len + 1),
            "mlp_regressor_loss": list(mlp_reg.loss_curve_)
            + [np.nan] * (max_len - len(mlp_reg.loss_curve_)),
            "mlp_classifier_loss": list(mlp_clf.loss_curve_)
            + [np.nan] * (max_len - len(mlp_clf.loss_curve_)),
        }
    )
    loss_df.to_csv(OUTPUTS_DIR / "mlp_loss_curves.csv", index=False)

    joblib.dump(
        {"mlp_regressor": mlp_reg, "mlp_classifier": mlp_clf},
        MODELS_DIR / "mlp_models.pkl",
    )

    print("MLP Regressor Performance (Test Set):")
    print(reg_df.to_string(index=False))
    print("\nMLP Classifier Performance (Test Set):")
    print(clf_df.to_string(index=False))
    print(
        f"\nEpochs run — MLP Regressor: {mlp_reg.n_iter_}, MLP Classifier: {mlp_clf.n_iter_}"
    )

    return {"reg_df": reg_df, "clf_df": clf_df, "loss_df": loss_df}


if __name__ == "__main__":
    run_neural_network_pipeline()
