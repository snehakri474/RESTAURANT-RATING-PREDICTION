"""Phase 2: Exploratory Data Analysis and visualization.

Provides:
- Summary statistics and aggregated breakdowns (cuisines, cities, service options)
- Interactive Plotly figure builders reused by the Streamlit dashboard
- Static Matplotlib/Seaborn figures saved to outputs/figures/ for academic reporting
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from src.config import CLEANED_DATA_PATH, OUTPUTS_DIR, RATING_CLASSES

FIGURES_DIR = OUTPUTS_DIR / "figures"

CATEGORY_COLORS = {
    "Low Rated": "#EF4444",
    "Average Rated": "#F59E0B",
    "Highly Rated": "#10B981",
}

PRICE_TIER_ORDER = [
    "Budget (<=300)",
    "Mid-Range (301-700)",
    "Upper-Mid (701-1200)",
    "Luxury (>1200)",
]


def add_price_tier(df: pd.DataFrame) -> pd.DataFrame:
    """Attach an ordered price category column based on approx_cost."""
    out = df.copy()
    bins = [0, 300, 700, 1200, float("inf")]
    out["price_tier"] = pd.cut(out["approx_cost"], bins=bins, labels=PRICE_TIER_ORDER)
    return out


def _style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent SaaS analytics chart styling."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=48, b=24),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#0F172A"),
        title_font=dict(size=15, color="#0F172A"),
    )
    return fig


def load_cleaned_data(filepath: Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load the cleaned restaurant dataset generated in Phase 1."""
    if not filepath.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at {filepath}. Run Phase 1 first.")
    return pd.read_csv(filepath)


def load_missing_report(filepath: Path = OUTPUTS_DIR / "missing_values_report.csv") -> pd.DataFrame:
    """Load the raw dataset missing-values report generated in Phase 1."""
    if not filepath.exists():
        raise FileNotFoundError(f"Missing-values report not found at {filepath}.")
    return pd.read_csv(filepath)


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core descriptive statistics and grouped insights for EDA."""
    cuisine_stats = (
        df.groupby("primary_cuisine", as_index=False)
        .agg(
            restaurant_count=("rating", "count"),
            avg_rating=("rating", "mean"),
            avg_cost=("approx_cost", "mean"),
        )
        .sort_values(by="restaurant_count", ascending=False)
    )

    city_stats = (
        df.groupby("city", as_index=False)
        .agg(
            restaurant_count=("rating", "count"),
            avg_rating=("rating", "mean"),
            avg_cost=("approx_cost", "mean"),
        )
        .sort_values(by="restaurant_count", ascending=False)
    )

    online_stats = df.groupby("online_order")["rating"].agg(["count", "mean", "median"]).round(3)
    table_stats = df.groupby("book_table")["rating"].agg(["count", "mean", "median"]).round(3)

    corr_cols = [
        "rating",
        "approx_cost",
        "votes",
        "log_votes",
        "cuisine_count",
        "rest_type_count",
        "online_order_bin",
        "book_table_bin",
    ]
    corr_matrix = df[corr_cols].corr().round(4)

    return {
        "total_rated_restaurants": int(len(df)),
        "mean_rating": round(float(df["rating"].mean()), 3),
        "median_rating": round(float(df["rating"].median()), 3),
        "unique_primary_cuisines": int(df["primary_cuisine"].nunique()),
        "unique_cities": int(df["city"].nunique()),
        "mean_cost_for_two": round(float(df["approx_cost"].mean()), 2),
        "median_cost_for_two": round(float(df["approx_cost"].median()), 2),
        "top_10_cuisines": cuisine_stats.head(10).round(3).to_dict(orient="records"),
        "top_10_cities": city_stats.head(10).round(3).to_dict(orient="records"),
        "online_order_impact": online_stats.to_dict(orient="index"),
        "book_table_impact": table_stats.to_dict(orient="index"),
        "correlation_with_rating": corr_matrix["rating"].drop("rating").to_dict(),
    }


# ---------------------------------------------------------------------------
# Interactive Plotly Figure Builders (shared with Streamlit Dashboard)
# ---------------------------------------------------------------------------

def plot_rating_histogram_plotly(df: pd.DataFrame) -> go.Figure:
    """Histogram of numerical restaurant ratings colored by rating category."""
    fig = px.histogram(
        df,
        x="rating",
        color="rating_category",
        nbins=32,
        category_orders={"rating_category": RATING_CLASSES},
        color_discrete_map=CATEGORY_COLORS,
        title="Rating Distribution",
        labels={"rating": "Aggregate Rating", "count": "Restaurants"},
    )
    fig.update_layout(bargap=0.08, legend_title_text="Category")
    return _style_plotly(fig)


def plot_rating_counts_plotly(df: pd.DataFrame) -> go.Figure:
    """Bar chart of exact restaurant counts per rating value and category."""
    counts = (
        df.groupby(["rating", "rating_category"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    fig = px.bar(
        counts,
        x="rating",
        y="count",
        color="rating_category",
        category_orders={"rating_category": RATING_CLASSES},
        color_discrete_map=CATEGORY_COLORS,
        title="Restaurant Count by Rating Score",
        labels={"rating": "Rating", "count": "Restaurants"},
    )
    fig.update_layout(legend_title_text="Category")
    return _style_plotly(fig)


def plot_scatter_feature_vs_rating_plotly(
    df: pd.DataFrame,
    x_col: str,
    title: str,
    x_label: str,
    log_x: bool = False,
) -> go.Figure:
    """Reusable scatter plot of a numeric feature against rating."""
    plot_df = df.sample(n=min(3000, len(df)), random_state=42) if len(df) > 0 else df
    if log_x and len(plot_df) > 0:
        plot_df = plot_df[plot_df[x_col] > 0]
    fig = px.scatter(
        plot_df,
        x=x_col,
        y="rating",
        color="rating_category",
        category_orders={"rating_category": RATING_CLASSES},
        color_discrete_map=CATEGORY_COLORS,
        opacity=0.62,
        log_x=log_x,
        hover_data=["name", "city", "primary_cuisine", "approx_cost", "votes"],
        title=title,
        labels={x_col: x_label, "rating": "Rating"},
    )
    fig.update_layout(legend_title_text="Category")
    return _style_plotly(fig)


def plot_top_group_bar_plotly(
    df: pd.DataFrame,
    group_col: str,
    top_n: int,
    title: str,
    group_label: str,
) -> go.Figure:
    """Reusable horizontal bar chart showing top-N groups by count and mean rating."""
    grouped = (
        df.groupby(group_col, as_index=False)
        .agg(count=("rating", "count"), avg_rating=("rating", "mean"))
        .sort_values(by="count", ascending=False)
        .head(top_n)
        .sort_values(by="count", ascending=True)
    )
    grouped["avg_rating"] = grouped["avg_rating"].round(2)
    fig = px.bar(
        grouped,
        x="count",
        y=group_col,
        color="avg_rating",
        orientation="h",
        color_continuous_scale="Teal",
        text="avg_rating",
        title=title,
        labels={
            "count": "Restaurants",
            group_col: group_label,
            "avg_rating": "Avg Rating",
        },
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    return _style_plotly(fig, height=400)


def plot_top_rated_cuisines_plotly(
    df: pd.DataFrame, min_count: int = 20, top_n: int = 12
) -> go.Figure:
    """Top-rated cuisines filtered by minimum sample count to avoid single-outlier noise."""
    grouped = (
        df.groupby("primary_cuisine", as_index=False)
        .agg(count=("rating", "count"), avg_rating=("rating", "mean"), avg_cost=("approx_cost", "mean"))
    )
    filtered = grouped[grouped["count"] >= min_count]
    if filtered.empty:
        filtered = grouped
    top_df = (
        filtered.sort_values(by="avg_rating", ascending=False)
        .head(top_n)
        .sort_values(by="avg_rating", ascending=True)
    )
    top_df["avg_rating"] = top_df["avg_rating"].round(2)
    top_df["avg_cost"] = top_df["avg_cost"].round(0)
    fig = px.bar(
        top_df,
        x="avg_rating",
        y="primary_cuisine",
        orientation="h",
        color="avg_rating",
        color_continuous_scale="Blues",
        text="avg_rating",
        hover_data=["count", "avg_cost"],
        title=f"Top-Rated Cuisines (min {min_count} restaurants)",
        labels={"avg_rating": "Average Rating", "primary_cuisine": "Cuisine"},
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.update_xaxes(range=[3.0, 4.6])
    return _style_plotly(fig, height=400)


def plot_city_rating_distribution_plotly(df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Box plot comparing restaurant rating distributions across top city zones."""
    top_cities = df["city"].value_counts().head(top_n).index.tolist()
    sub = df[df["city"].isin(top_cities)]
    order = (
        sub.groupby("city")["rating"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    fig = px.box(
        sub,
        x="city",
        y="rating",
        color="city",
        category_orders={"city": order},
        title=f"Rating Distribution Across Top {len(top_cities)} City Zones",
        labels={"city": "City Zone", "rating": "Rating"},
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-30)
    return _style_plotly(fig, height=400)


def plot_price_category_rating_plotly(df: pd.DataFrame) -> go.Figure:
    """Violin/box comparison of rating distribution across price tiers."""
    tiered = add_price_tier(df)
    fig = px.box(
        tiered,
        x="price_tier",
        y="rating",
        color="price_tier",
        category_orders={"price_tier": PRICE_TIER_ORDER},
        color_discrete_sequence=["#94A3B8", "#38BDF8", "#2563EB", "#1E3A8A"],
        title="Rating Distribution Across Price Categories",
        labels={"price_tier": "Price Category (Cost for Two INR)", "rating": "Rating"},
    )
    fig.update_layout(showlegend=False)
    return _style_plotly(fig)


def plot_correlation_heatmap_plotly(df: pd.DataFrame) -> go.Figure:
    """Interactive correlation matrix heatmap for numeric features and rating."""
    corr_cols = [
        "rating",
        "approx_cost",
        "votes",
        "log_votes",
        "cuisine_count",
        "rest_type_count",
        "online_order_bin",
        "book_table_bin",
    ]
    corr = df[corr_cols].corr().round(2)
    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Numeric Feature Correlation Matrix",
    )
    return _style_plotly(fig, height=420)


def plot_missing_values_plotly(missing_df: pd.DataFrame) -> go.Figure:
    """Bar chart visualizing missing value percentages in the raw dataset."""
    non_zero = missing_df[missing_df["missing_count"] > 0].sort_values(
        by="missing_pct", ascending=True
    )
    fig = px.bar(
        non_zero,
        x="missing_pct",
        y="column",
        orientation="h",
        text="missing_count",
        color="missing_pct",
        color_continuous_scale="OrRd",
        title="Missing Values in Raw Dataset",
        labels={"missing_pct": "Missing (%)", "column": "Column"},
    )
    fig.update_traces(texttemplate="%{text:,} rows", textposition="outside")
    return _style_plotly(fig)


# ---------------------------------------------------------------------------
# Static Matplotlib/Seaborn Plots for Report Export
# ---------------------------------------------------------------------------

def save_static_eda_figures(df: pd.DataFrame, missing_df: pd.DataFrame) -> list[Path]:
    """Generate and save clean static EDA charts to outputs/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved_paths: list[Path] = []

    # 1. Rating distribution & category counts
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(df["rating"], bins=30, kde=True, color="#2E86C1", ax=axes[0])
    axes[0].axvline(3.5, color="#E74C3C", linestyle="--", label="Low/Avg Threshold (3.5)")
    axes[0].axvline(4.0, color="#27AE60", linestyle="--", label="Avg/High Threshold (4.0)")
    axes[0].set_title("Aggregate Rating Distribution")
    axes[0].set_xlabel("Rating")
    axes[0].legend()

    order_counts = df["rating_category"].value_counts().reindex(RATING_CLASSES)
    sns.barplot(
        x=order_counts.index,
        y=order_counts.values,
        hue=order_counts.index,
        palette=CATEGORY_COLORS,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Restaurant Count by Rating Category")
    axes[1].set_ylabel("Count")
    plt.tight_layout()
    p1 = FIGURES_DIR / "01_rating_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Cost vs Rating & Log-Votes vs Rating
    sample_df = df.sample(n=min(3000, len(df)), random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.scatterplot(
        data=sample_df,
        x="approx_cost",
        y="rating",
        hue="rating_category",
        palette=CATEGORY_COLORS,
        alpha=0.55,
        ax=axes[0],
    )
    axes[0].set_title("Approximate Cost for Two vs. Rating")
    axes[0].set_xlabel("Cost for Two (INR)")

    sns.scatterplot(
        data=sample_df,
        x="log_votes",
        y="rating",
        hue="rating_category",
        palette=CATEGORY_COLORS,
        alpha=0.55,
        ax=axes[1],
    )
    axes[1].set_title("Log(1 + Votes) vs. Rating")
    axes[1].set_xlabel("log1p(Votes)")
    plt.tight_layout()
    p2 = FIGURES_DIR / "02_cost_and_votes_vs_rating.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Top Cuisines & Top Cities
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    top_cuisines = df["primary_cuisine"].value_counts().head(12)
    sns.barplot(x=top_cuisines.values, y=top_cuisines.index, color="#16A085", ax=axes[0])
    axes[0].set_title("Top 12 Primary Cuisines")
    axes[0].set_xlabel("Number of Restaurants")

    top_cities = df["city"].value_counts().head(12)
    sns.barplot(x=top_cities.values, y=top_cities.index, color="#2980B9", ax=axes[1])
    axes[1].set_title("Top 12 Bangalore Zones (City)")
    axes[1].set_xlabel("Number of Restaurants")
    plt.tight_layout()
    p3 = FIGURES_DIR / "03_cuisines_and_cities.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Correlation Heatmap
    corr_cols = [
        "rating",
        "approx_cost",
        "votes",
        "log_votes",
        "cuisine_count",
        "rest_type_count",
        "online_order_bin",
        "book_table_bin",
    ]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        df[corr_cols].corr(),
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Numeric Features")
    plt.tight_layout()
    p4 = FIGURES_DIR / "04_correlation_heatmap.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Missing values & Service features (Online Delivery / Table Booking)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    non_zero_miss = missing_df[missing_df["missing_count"] > 0]
    sns.barplot(
        x=non_zero_miss["missing_pct"],
        y=non_zero_miss["column"],
        color="#C0392B",
        ax=axes[0],
    )
    axes[0].set_title("Missing Values in Raw Dataset (%)")
    axes[0].set_xlabel("Missing Percentage (%)")

    melted = df.melt(
        id_vars="rating",
        value_vars=["online_order", "book_table"],
        var_name="Service",
        value_name="Available",
    )
    sns.boxplot(data=melted, x="Service", y="rating", hue="Available", ax=axes[1])
    axes[1].set_title("Rating by Online Delivery & Table Booking")
    plt.tight_layout()
    p5 = FIGURES_DIR / "05_missing_values_and_services.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths


def run_eda_pipeline() -> dict[str, Any]:
    """Execute Phase 2 EDA computations, print insights, and export figures."""
    print("=" * 70)
    print("PHASE 2: EXPLORATORY DATA ANALYSIS & VISUALIZATION")
    print("=" * 70)

    df = load_cleaned_data()
    missing_df = load_missing_report()
    summary = compute_eda_summary(df)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    saved_figs = save_static_eda_figures(df, missing_df)

    print(f"Total rated restaurants : {summary['total_rated_restaurants']}")
    print(f"Mean / Median rating    : {summary['mean_rating']} / {summary['median_rating']}")
    print(f"Unique primary cuisines : {summary['unique_primary_cuisines']}")
    print(f"Unique city zones       : {summary['unique_cities']}")
    print(f"Mean / Median cost (2)  : {summary['mean_cost_for_two']} / {summary['median_cost_for_two']}")
    print("\nTop 5 Primary Cuisines:")
    print(pd.DataFrame(summary["top_10_cuisines"]).head(5).to_string(index=False))
    print("\nTop 5 City Zones:")
    print(pd.DataFrame(summary["top_10_cities"]).head(5).to_string(index=False))
    print("\nTable Booking Impact on Rating:")
    print(pd.DataFrame.from_dict(summary["book_table_impact"], orient="index").to_string())
    print("\nOnline Order Impact on Rating:")
    print(pd.DataFrame.from_dict(summary["online_order_impact"], orient="index").to_string())
    print(f"\nSaved {len(saved_figs)} static EDA plots to: {FIGURES_DIR}")
    return summary


if __name__ == "__main__":
    run_eda_pipeline()
