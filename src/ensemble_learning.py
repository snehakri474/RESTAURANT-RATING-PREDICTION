"""Phase 7A: Ensemble Learning, Random Forest, and Bias-Variance Trade-off.

Implements (strictly within syllabus):
- Bias-Variance Trade-off curve across Decision Tree complexity (max_depth)
- Bagging (BaggingRegressor, BaggingClassifier)
- Boosting (AdaBoostRegressor, AdaBoostClassifier, GradientBoostingRegressor, GradientBoostingClassifier)
- Random Forest (RandomForestRegressor, RandomForestClassifier)
- Unified model comparison tables (outputs/evaluation_results.csv) and best model saving
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.classification import evaluate_classifier, get_ordered_label_encoder
from src.config import MODELS_DIR, OUTPUTS_DIR, RANDOM_STATE, RATING_CLASSES, TRAIN_TEST_SPLIT_PATH
from src.regression import compute_regression_metrics


def compute_bias_variance_curve(
    X_train: np.ndarray,
    y_reg_train: np.ndarray,
    X_test: np.ndarray,
    y_reg_test: np.ndarray,
    y_clf_train: np.ndarray,
    y_clf_test: np.ndarray,
) -> pd.DataFrame:
    """Measure Train vs. Test error across tree depths to illustrate Bias-Variance Trade-off."""
    depths = [2, 4, 6, 8, 10, 14, 18, 25, None]
    rows = []

    for depth in depths:
        depth_label = str(depth) if depth is not None else "Unlimited"

        dt_reg = DecisionTreeRegressor(max_depth=depth, random_state=RANDOM_STATE)
        dt_reg.fit(X_train, y_reg_train)
        train_rmse = float(np.sqrt(mean_squared_error(y_reg_train, dt_reg.predict(X_train))))
        test_rmse = float(np.sqrt(mean_squared_error(y_reg_test, dt_reg.predict(X_test))))

        dt_clf = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        dt_clf.fit(X_train, y_clf_train)
        train_err = 1.0 - float(accuracy_score(y_clf_train, dt_clf.predict(X_train)))
        test_err = 1.0 - float(accuracy_score(y_clf_test, dt_clf.predict(X_test)))

        rows.append(
            {
                "max_depth": depth_label,
                "train_rmse": round(train_rmse, 4),
                "test_rmse": round(test_rmse, 4),
                "train_clf_error": round(train_err, 4),
                "test_clf_error": round(test_err, 4),
            }
        )

    return pd.DataFrame(rows)


def run_ensemble_pipeline() -> dict[str, Any]:
    """Train Bagging, Boosting, and Random Forest models, and compile unified comparisons."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PHASE 7: ENSEMBLE LEARNING & MODEL PERFORMANCE")
    print("=" * 70)

    data = joblib.load(TRAIN_TEST_SPLIT_PATH)
    X_train: np.ndarray = data["X_train_processed"]
    X_test: np.ndarray = data["X_test_processed"]
    y_reg_train: np.ndarray = data["y_reg_train"]
    y_reg_test: np.ndarray = data["y_reg_test"]
    feature_names: list[str] = data["feature_names"]

    le = get_ordered_label_encoder()
    y_clf_train = le.transform(data["y_clf_train"])
    y_clf_test = le.transform(data["y_clf_test"])
    n_classes = len(RATING_CLASSES)

    # 1. Bias-Variance Trade-off Experiment
    bv_df = compute_bias_variance_curve(
        X_train, y_reg_train, X_test, y_reg_test, y_clf_train, y_clf_test
    )
    bv_df.to_csv(OUTPUTS_DIR / "bias_variance_tradeoff.csv", index=False)

    # 2. Ensemble Regression Models (Bagging, AdaBoost, Gradient Boosting, Random Forest)
    reg_ensembles = {
        "Bagging Regressor": BaggingRegressor(
            estimator=DecisionTreeRegressor(max_depth=12, random_state=RANDOM_STATE),
            n_estimators=50,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "AdaBoost Regressor": AdaBoostRegressor(
            estimator=DecisionTreeRegressor(max_depth=5, random_state=RANDOM_STATE),
            n_estimators=80,
            learning_rate=0.5,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=4,
            random_state=RANDOM_STATE,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    reg_rows = []
    trained_reg_ensembles: dict[str, Any] = {}
    preds_path = OUTPUTS_DIR / "regression_predictions.csv"
    preds_df = pd.read_csv(preds_path) if preds_path.exists() else pd.DataFrame({"Actual_Rating": y_reg_test})

    for name, reg in reg_ensembles.items():
        print(f"Training {name}...")
        reg.fit(X_train, y_reg_train)
        pred_train = reg.predict(X_train)
        pred_test = np.clip(reg.predict(X_test), 1.0, 5.0)
        reg_rows.append(
            {
                "Model": name,
                "Train_R2": round(float(r2_score(y_reg_train, pred_train)), 4),
                **compute_regression_metrics(y_reg_test, pred_test),
            }
        )
        trained_reg_ensembles[name] = reg
        preds_df[name.replace(" ", "_")] = np.round(pred_test, 3)

    preds_df.to_csv(preds_path, index=False)
    ensemble_reg_df = pd.DataFrame(reg_rows)
    ensemble_reg_df.to_csv(OUTPUTS_DIR / "ensemble_regression_results.csv", index=False)

    # 3. Ensemble Classification Models (Bagging, AdaBoost, Gradient Boosting, Random Forest)
    clf_ensembles = {
        "Bagging Classifier": BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=12, random_state=RANDOM_STATE),
            n_estimators=50,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "AdaBoost Classifier": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
            n_estimators=80,
            learning_rate=0.5,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting Classifier": GradientBoostingClassifier(
            n_estimators=120,
            learning_rate=0.1,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    clf_rows = []
    ensemble_cms: dict[str, list[list[int]]] = {}
    trained_clf_ensembles: dict[str, Any] = {}

    for name, clf in clf_ensembles.items():
        print(f"Training {name}...")
        clf.fit(X_train, y_clf_train)
        row, cm_list = evaluate_classifier(
            name, clf, X_train, y_clf_train, X_test, y_clf_test, n_classes
        )
        clf_rows.append(row)
        ensemble_cms[name] = cm_list
        trained_clf_ensembles[name] = clf

    ensemble_clf_df = pd.DataFrame(clf_rows)
    ensemble_clf_df.to_csv(OUTPUTS_DIR / "ensemble_classification_results.csv", index=False)

    # 4. Feature Importances from Random Forest
    rf_reg = trained_reg_ensembles["Random Forest Regressor"]
    rf_clf = trained_clf_ensembles["Random Forest Classifier"]
    clean_names = [fn.replace("num__", "").replace("cat__", "") for fn in feature_names]
    fi_df = (
        pd.DataFrame(
            {
                "feature": clean_names,
                "rf_regressor_importance": np.round(rf_reg.feature_importances_, 5),
                "rf_classifier_importance": np.round(rf_clf.feature_importances_, 5),
            }
        )
        .sort_values(by="rf_regressor_importance", ascending=False)
        .reset_index(drop=True)
    )
    fi_df.to_csv(OUTPUTS_DIR / "feature_importances.csv", index=False)

    # 5. Merge all Regression and Classification Comparison Tables
    reg_parts = [
        pd.read_csv(OUTPUTS_DIR / "regression_base_results.csv"),
        pd.read_csv(OUTPUTS_DIR / "mlp_regression_results.csv"),
        ensemble_reg_df,
    ]
    all_reg_df = pd.concat(reg_parts, ignore_index=True).sort_values(
        by="RMSE", ascending=True
    ).reset_index(drop=True)
    all_reg_df["Task"] = "Regression"
    all_reg_df.to_csv(OUTPUTS_DIR / "all_regression_results.csv", index=False)

    clf_parts = [
        pd.read_csv(OUTPUTS_DIR / "classification_base_results.csv"),
        pd.read_csv(OUTPUTS_DIR / "mlp_classification_results.csv"),
        ensemble_clf_df,
    ]
    all_clf_df = pd.concat(clf_parts, ignore_index=True).sort_values(
        by="F1_Score", ascending=False
    ).reset_index(drop=True)
    all_clf_df["Task"] = "Classification"
    all_clf_df.to_csv(OUTPUTS_DIR / "all_classification_results.csv", index=False)

    # Unified evaluation_results.csv (as required in project structure)
    unified_eval = pd.concat([all_reg_df, all_clf_df], ignore_index=True, sort=False)
    unified_eval.to_csv(OUTPUTS_DIR / "evaluation_results.csv", index=False)

    # Merge all confusion matrices
    all_cms: dict[str, list[list[int]]] = {}
    for cm_file in ["confusion_matrices_base.json", "confusion_matrices_mlp.json"]:
        path = OUTPUTS_DIR / cm_file
        if path.exists():
            with open(path, encoding="utf-8") as f:
                all_cms.update(json.load(f)["matrices"])
    all_cms.update(ensemble_cms)
    with open(OUTPUTS_DIR / "all_confusion_matrices.json", "w", encoding="utf-8") as f:
        json.dump({"classes": RATING_CLASSES, "matrices": all_cms}, f, indent=2)

    # Persist ensemble models and select best overall Regression & Classification models
    joblib.dump(
        {
            "regressors": trained_reg_ensembles,
            "classifiers": trained_clf_ensembles,
        },
        MODELS_DIR / "ensemble_models.pkl",
    )

    # Gather all regression models & select best by lowest RMSE
    base_regs = joblib.load(MODELS_DIR / "regression_base_models.pkl")
    mlp_bundle = joblib.load(MODELS_DIR / "mlp_models.pkl")
    all_reg_models = {
        "Simple Linear Regression (log_votes)": base_regs["Simple Linear Regression"],
        "Multiple Linear Regression": base_regs["Multiple Linear Regression"],
        "Polynomial Regression (Degree 2)": base_regs["Polynomial Regression"],
        "MLP Regressor (64, 32)": mlp_bundle["mlp_regressor"],
        **trained_reg_ensembles,
    }
    best_reg_name = str(all_reg_df.iloc[0]["Model"])
    joblib.dump(
        {"model": all_reg_models[best_reg_name], "model_name": best_reg_name},
        MODELS_DIR / "regression_model.pkl",
    )

    # Gather all classification models & select best by highest F1_Score
    base_clfs = joblib.load(MODELS_DIR / "classification_base_models.pkl")
    all_clf_models = {
        **base_clfs,
        "MLP Classifier (64, 32)": mlp_bundle["mlp_classifier"],
        **trained_clf_ensembles,
    }
    best_clf_name = str(all_clf_df.iloc[0]["Model"])
    joblib.dump(
        {
            "model": all_clf_models[best_clf_name],
            "classes": RATING_CLASSES,
            "model_name": best_clf_name,
        },
        MODELS_DIR / "classification_model.pkl",
    )

    print("\nALL REGRESSION MODELS (Test Set Comparison):")
    print(all_reg_df.drop(columns=["Task"]).to_string(index=False))
    print(f"\nBest Regression Model: {best_reg_name}")

    print("\nALL CLASSIFICATION MODELS (Test Set Comparison):")
    print(all_clf_df.drop(columns=["Task"]).to_string(index=False))
    print(f"\nBest Classification Model: {best_clf_name}")

    print("\nTop 8 Features (Random Forest Regressor Importance):")
    print(fi_df.head(8).to_string(index=False))

    return {
        "all_reg_df": all_reg_df,
        "all_clf_df": all_clf_df,
        "bv_df": bv_df,
        "fi_df": fi_df,
    }


if __name__ == "__main__":
    run_ensemble_pipeline()
