"""Phase 6A: Dimensionality Reduction - Principal Component Analysis.

Implements:
- Full-feature PCA variance analysis (scree & cumulative explained variance)
- 2D PCA projection of high-dimensional restaurant data (95 features -> 2 PCs)
- 2D PCA projection of clustered restaurant space for Page 5 cluster visualization
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.clustering import CLUSTER_FEATURES
from src.config import MODELS_DIR, OUTPUTS_DIR, RANDOM_STATE, TRAIN_TEST_SPLIT_PATH


def run_pca_pipeline() -> dict[str, Any]:
    """Run PCA on high-dimensional features and cluster features and save projections."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PHASE 6A: DIMENSIONALITY REDUCTION - PCA")
    print("=" * 70)

    split_data = joblib.load(TRAIN_TEST_SPLIT_PATH)
    X_train_proc: np.ndarray = split_data["X_train_processed"]
    X_test_proc: np.ndarray = split_data["X_test_processed"]
    y_reg_test: np.ndarray = split_data["y_reg_test"]
    y_clf_test: np.ndarray = split_data["y_clf_test"]
    X_test_raw: pd.DataFrame = split_data["X_test_raw"]

    # 1. Full PCA on high-dimensional preprocessed features (fit on train only)
    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(X_train_proc)

    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    scree_df = pd.DataFrame(
        {
            "component": np.arange(1, len(cum_var) + 1),
            "explained_variance_ratio": np.round(pca_full.explained_variance_ratio_, 5),
            "cumulative_variance_ratio": np.round(cum_var, 5),
        }
    )
    scree_df.to_csv(OUTPUTS_DIR / "pca_explained_variance.csv", index=False)

    n_80 = int(np.argmax(cum_var >= 0.80) + 1)
    n_90 = int(np.argmax(cum_var >= 0.90) + 1)
    n_95 = int(np.argmax(cum_var >= 0.95) + 1)

    # 2. 2D PCA projection of test high-dimensional data for visualization
    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_2d.fit(X_train_proc)
    coords_test = pca_2d.transform(X_test_proc)

    pca_test_df = pd.DataFrame(
        {
            "PC1": np.round(coords_test[:, 0], 4),
            "PC2": np.round(coords_test[:, 1], 4),
            "rating": y_reg_test,
            "rating_category": y_clf_test,
            "city": X_test_raw["city"].values,
            "primary_cuisine": X_test_raw["primary_cuisine"].values,
            "approx_cost": X_test_raw["approx_cost"].values,
            "votes": X_test_raw["votes"].values,
        }
    )
    pca_test_df.to_csv(OUTPUTS_DIR / "pca_2d_projection.csv", index=False)

    # 3. 2D PCA projection on clustered restaurant dataset for cluster visualization
    clustered_df = pd.read_csv(OUTPUTS_DIR / "clustered_restaurants.csv")
    cluster_scaler = StandardScaler()
    X_cluster_scaled = cluster_scaler.fit_transform(clustered_df[CLUSTER_FEATURES])
    pca_cluster = PCA(n_components=2, random_state=RANDOM_STATE)
    cluster_coords = pca_cluster.fit_transform(X_cluster_scaled)

    clustered_df["PC1"] = np.round(cluster_coords[:, 0], 4)
    clustered_df["PC2"] = np.round(cluster_coords[:, 1], 4)
    clustered_df.to_csv(OUTPUTS_DIR / "clustered_restaurants_pca.csv", index=False)

    joblib.dump(
        {
            "pca_full": pca_full,
            "pca_2d": pca_2d,
            "pca_cluster": pca_cluster,
            "n_components_80": n_80,
            "n_components_90": n_90,
            "n_components_95": n_95,
            "cluster_2d_explained_var": [
                round(float(v), 4) for v in pca_cluster.explained_variance_ratio_
            ],
        },
        MODELS_DIR / "pca_model.pkl",
    )

    print(f"Original encoded feature dimensionality : {X_train_proc.shape[1]}")
    print(f"Components for 80% / 90% / 95% variance : {n_80} / {n_90} / {n_95}")
    print(
        "High-dim 2D PCA explained variance      :",
        [round(float(v), 4) for v in pca_2d.explained_variance_ratio_],
    )
    print(
        "Cluster-space 2D PCA explained variance :",
        [round(float(v), 4) for v in pca_cluster.explained_variance_ratio_],
    )

    return {
        "scree_df": scree_df,
        "pca_test_df": pca_test_df,
        "n_80": n_80,
        "n_90": n_90,
        "n_95": n_95,
    }


if __name__ == "__main__":
    run_pca_pipeline()
