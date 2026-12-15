"""Phase 4: Supervised Learning - Classification Models.

Implements:
- K-Nearest Neighbors (KNN)
- Naive Bayes (GaussianNB)
- Decision Tree Classifier
- Support Vector Machine (SVM with RBF kernel and probability estimates)

Evaluation metrics:
- Accuracy (Train & Test)
- Precision, Recall, F1 Score (weighted across Low / Average / Highly Rated)
- Logarithmic Loss (Log Loss)
- Multi-class ROC-AUC (One-vs-Rest weighted)
- Confusion Matrix
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    RATING_CLASSES,
    TRAIN_TEST_SPLIT_PATH,
)


def compute_classification_metrics(
    y_true_idx: np.ndarray,
    y_pred_idx: np.ndarray,
    y_prob: np.ndarray | None,
    n_classes: int,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute standard classification metrics and confusion matrix."""
    metrics: dict[str, float] = {
        "Accuracy": round(float(accuracy_score(y_true_idx, y_pred_idx)), 4),
        "Precision": round(
            float(precision_score(y_true_idx, y_pred_idx, average="weighted", zero_division=0)),
            4,
        ),
        "Recall": round(
            float(recall_score(y_true_idx, y_pred_idx, average="weighted", zero_division=0)),
            4,
        ),
        "F1_Score": round(
            float(f1_score(y_true_idx, y_pred_idx, average="weighted", zero_division=0)),
            4,
        ),
    }

    if y_prob is not None:
        clipped_prob = np.clip(y_prob, 1e-15, 1.0 - 1e-15)
        clipped_prob = clipped_prob / clipped_prob.sum(axis=1, keepdims=True)
        metrics["Log_Loss"] = round(
            float(log_loss(y_true_idx, clipped_prob, labels=list(range(n_classes)))),
            4,
        )
        metrics["ROC_AUC"] = round(
            float(
                roc_auc_score(
                    y_true_idx,
                    clipped_prob,
                    multi_class="ovr",
                    average="weighted",
                    labels=list(range(n_classes)),
                )
            ),
            4,
        )
    else:
        metrics["Log_Loss"] = np.nan
        metrics["ROC_AUC"] = np.nan

    cm = confusion_matrix(y_true_idx, y_pred_idx, labels=list(range(n_classes)))
    return metrics, cm


def get_ordered_label_encoder() -> LabelEncoder:
    """Create a LabelEncoder with fixed class order: Low -> Average -> Highly Rated."""
    le = LabelEncoder()
    le.classes_ = np.array(RATING_CLASSES)
    return le


def evaluate_classifier(
    name: str,
    model: Any,
    X_train: np.ndarray,
    y_train_idx: np.ndarray,
    X_test: np.ndarray,
    y_test_idx: np.ndarray,
    n_classes: int,
) -> tuple[dict[str, Any], list[list[int]]]:
    """Fit or evaluate an already-fitted classifier and return metrics + confusion matrix."""
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    test_prob = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

    metrics, cm = compute_classification_metrics(y_test_idx, test_pred, test_prob, n_classes)
    row = {
        "Model": name,
        "Train_Accuracy": round(float(accuracy_score(y_train_idx, train_pred)), 4),
        **metrics,
    }
    return row, cm.tolist()


def run_classification_pipeline() -> pd.DataFrame:
    """Train KNN, Naive Bayes, Decision Tree, and SVM classifiers and save outputs."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PHASE 4: CLASSIFICATION MODELS")
    print("=" * 70)

    data = joblib.load(TRAIN_TEST_SPLIT_PATH)
    X_train: np.ndarray = data["X_train_processed"]
    X_test: np.ndarray = data["X_test_processed"]

    le = get_ordered_label_encoder()
    y_train_idx = le.transform(data["y_clf_train"])
    y_test_idx = le.transform(data["y_clf_test"])
    n_classes = len(RATING_CLASSES)

    base_models = {
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(
            n_neighbors=15, weights="distance", metric="minkowski"
        ),
        "Naive Bayes (GaussianNB)": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=10, random_state=RANDOM_STATE
        ),
        "Support Vector Machine (SVM)": SVC(
            kernel="rbf", C=1.5, probability=True, random_state=RANDOM_STATE
        ),
    }

    rows = []
    confusion_matrices: dict[str, list[list[int]]] = {}
    trained_models: dict[str, Any] = {}

    for name, clf in base_models.items():
        print(f"Training {name}...")
        clf.fit(X_train, y_train_idx)
        row, cm_list = evaluate_classifier(
            name, clf, X_train, y_train_idx, X_test, y_test_idx, n_classes
        )
        rows.append(row)
        confusion_matrices[name] = cm_list
        trained_models[name] = clf

    results_df = pd.DataFrame(rows).sort_values(by="F1_Score", ascending=False).reset_index(drop=True)
    results_df.to_csv(OUTPUTS_DIR / "classification_base_results.csv", index=False)

    with open(OUTPUTS_DIR / "confusion_matrices_base.json", "w", encoding="utf-8") as f:
        json.dump(
            {"classes": RATING_CLASSES, "matrices": confusion_matrices},
            f,
            indent=2,
        )

    joblib.dump(trained_models, MODELS_DIR / "classification_base_models.pkl")
    best_name = results_df.iloc[0]["Model"]
    joblib.dump(
        {"model": trained_models[best_name], "classes": RATING_CLASSES, "model_name": best_name},
        MODELS_DIR / "classification_model.pkl",
    )

    print("\nClassification Model Performance (Test Set):")
    print(results_df.to_string(index=False))
    print(f"\nBest Base Classifier: {best_name}")
    print(f"Confusion Matrices saved for: {list(confusion_matrices.keys())}")
    return results_df


if __name__ == "__main__":
    run_classification_pipeline()
