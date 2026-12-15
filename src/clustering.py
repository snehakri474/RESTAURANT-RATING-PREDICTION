"""Phase 5A: Unsupervised Learning - Clustering.

Implements:
- K-Means Clustering with random initialization (init='random')
- Elbow Method (WCSS / Inertia across K=2..10) + Silhouette Score
- Hierarchical Agglomerative Clustering using SciPy with:
  - Single Linkage
  - Complete Linkage
  - Average Linkage
  - Centroid Linkage
- Cluster profiling and business interpretation
"""

from __future__ import annotations

from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import CLEANED_DATA_PATH, MODELS_DIR, OUTPUTS_DIR, RANDOM_STATE

CLUSTER_FEATURES = [
    "approx_cost",
    "log_votes",
    "rating",
    "cuisine_count",
    "online_order_bin",
    "book_table_bin",
]

LINKAGE_METHODS = ["single", "complete", "average", "centroid"]


def compute_elbow_curve(
    X_scaled: np.ndarray, k_range: range = range(2, 11)
) -> pd.DataFrame:
    """Evaluate K-Means inertia (WCSS) and silhouette score across candidate K values."""
    rows = []
    for k in k_range:
        km = KMeans(
            n_clusters=k,
            init="random",
            n_init=10,
            random_state=RANDOM_STATE,
        )
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels, sample_size=min(3000, len(X_scaled)), random_state=RANDOM_STATE))
        rows.append(
            {
                "k": k,
                "inertia_wcss": round(float(km.inertia_), 2),
                "silhouette_score": round(sil, 4),
            }
        )
    return pd.DataFrame(rows)


def name_business_clusters(profile_df: pd.DataFrame) -> dict[int, str]:
    """Assign clear, data-driven business names to K-Means clusters."""
    # Sort clusters by avg_cost and avg_rating to label deterministically
    names: dict[int, str] = {}
    used = set()

    # Highest cost + table booking -> Fine Dining & Premium Hangouts
    premium_idx = int(profile_df["avg_cost"].idxmax())
    names[int(profile_df.loc[premium_idx, "cluster"])] = "Premium Fine Dining & Table-Booking"
    used.add(premium_idx)

    # Highest votes + high rating among remaining -> Popular Crowd Favorites
    rem = profile_df.drop(index=list(used))
    pop_idx = int(rem["avg_votes"].idxmax())
    names[int(rem.loc[pop_idx, "cluster"])] = "Popular High-Engagement Favorites"
    used.add(pop_idx)

    # Lowest online delivery or lowest cost among remaining
    rem = profile_df.drop(index=list(used))
    for idx, row in rem.iterrows():
        if row["online_delivery_pct"] >= 60:
            names[int(row["cluster"])] = "Budget Online-Delivery Spots"
        else:
            names[int(row["cluster"])] = "Local Walk-In / Offline Eateries"
    return names


def run_hierarchical_comparison(
    X_scaled: np.ndarray,
    n_clusters: int = 4,
    sample_size: int = 1200,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Run Single, Complete, Average, and Centroid linkage on a reproducible sample."""
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_scaled), size=min(sample_size, len(X_scaled)), replace=False)
    X_sample = X_scaled[idx]
    dist_condensed = pdist(X_sample, metric="euclidean")

    rows = []
    linkage_matrices: dict[str, np.ndarray] = {}

    for method in LINKAGE_METHODS:
        Z = linkage(X_sample, method=method, metric="euclidean")
        linkage_matrices[method] = Z
        coph_corr, _ = cophenet(Z, dist_condensed)
        labels = fcluster(Z, t=n_clusters, criterion="maxclust")
        unique_labels = len(np.unique(labels))
        sil = (
            float(silhouette_score(X_sample, labels))
            if unique_labels > 1 and unique_labels < len(X_sample)
            else np.nan
        )
        rows.append(
            {
                "Linkage_Method": method.capitalize(),
                "Clusters": int(unique_labels),
                "Cophenetic_Correlation": round(float(coph_corr), 4),
                "Silhouette_Score": round(sil, 4) if not np.isnan(sil) else np.nan,
            }
        )

    return pd.DataFrame(rows), linkage_matrices


def save_dendrogram_figure(Z: np.ndarray, method_name: str = "Average") -> None:
    """Save a truncated SciPy dendrogram image for academic inspection."""
    fig_dir = OUTPUTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 5))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=25,
        leaf_rotation=45.0,
        leaf_font_size=9.0,
        show_contracted=True,
    )
    plt.title(f"Hierarchical Agglomerative Clustering Dendrogram ({method_name} Linkage, Truncated)")
    plt.xlabel("Cluster / Sample Size")
    plt.ylabel("Euclidean Distance")
    plt.tight_layout()
    plt.savefig(fig_dir / "06_hierarchical_dendrogram.png", dpi=150)
    plt.close()


def run_clustering_pipeline(optimal_k: int = 4) -> dict[str, Any]:
    """Execute full Phase 5A clustering workflow and persist models and tables."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PHASE 5A: CLUSTERING - K-MEANS & HIERARCHICAL")
    print("=" * 70)

    df = pd.read_csv(CLEANED_DATA_PATH)
    X_cluster = df[CLUSTER_FEATURES].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    # 1. Elbow Method
    elbow_df = compute_elbow_curve(X_scaled, k_range=range(2, 11))
    elbow_df.to_csv(OUTPUTS_DIR / "elbow_curve.csv", index=False)

    # 2. K-Means with random initialization
    kmeans = KMeans(
        n_clusters=optimal_k,
        init="random",
        n_init=10,
        random_state=RANDOM_STATE,
    )
    df["cluster"] = kmeans.fit_predict(X_scaled)

    # 3. Cluster Profiling
    profile = (
        df.groupby("cluster", as_index=False)
        .agg(
            restaurant_count=("rating", "count"),
            avg_cost=("approx_cost", "mean"),
            avg_votes=("votes", "mean"),
            avg_rating=("rating", "mean"),
            avg_cuisines=("cuisine_count", "mean"),
            online_delivery_pct=("online_order_bin", lambda s: s.mean() * 100),
            table_booking_pct=("book_table_bin", lambda s: s.mean() * 100),
            top_cuisine=("primary_cuisine", lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown"),
        )
        .round(2)
    )
    cluster_names = name_business_clusters(profile)
    profile["cluster_label"] = profile["cluster"].map(cluster_names)
    df["cluster_label"] = df["cluster"].map(cluster_names)

    profile.to_csv(OUTPUTS_DIR / "cluster_profiles.csv", index=False)
    df.to_csv(OUTPUTS_DIR / "clustered_restaurants.csv", index=False)

    # 4. Hierarchical Agglomerative Clustering (Single, Complete, Average, Centroid)
    linkage_df, linkage_matrices = run_hierarchical_comparison(X_scaled, n_clusters=optimal_k)
    linkage_df.to_csv(OUTPUTS_DIR / "hierarchical_linkage_comparison.csv", index=False)

    best_hier_method = linkage_df.sort_values(by="Cophenetic_Correlation", ascending=False).iloc[0][
        "Linkage_Method"
    ]
    save_dendrogram_figure(
        linkage_matrices[best_hier_method.lower()], method_name=best_hier_method
    )

    joblib.dump(
        {
            "kmeans": kmeans,
            "scaler": scaler,
            "features": CLUSTER_FEATURES,
            "cluster_names": cluster_names,
            "linkage_matrices": linkage_matrices,
        },
        MODELS_DIR / "clustering_model.pkl",
    )

    print("Elbow Method Results (K=2..10):")
    print(elbow_df.to_string(index=False))
    print(f"\nK-Means Cluster Profiles (K={optimal_k}, init='random'):")
    print(profile.to_string(index=False))
    print("\nHierarchical Agglomerative Clustering Comparison:")
    print(linkage_df.to_string(index=False))

    return {
        "elbow_df": elbow_df,
        "profile_df": profile,
        "linkage_df": linkage_df,
    }


if __name__ == "__main__":
    run_clustering_pipeline()
