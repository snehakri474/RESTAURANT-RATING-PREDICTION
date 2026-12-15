"""Phase 1: Dataset selection, inspection, cleaning, and preprocessing.

Covers:
- Introduction to Predictive Analytics & Machine Learning data pipeline
- Missing value analysis and imputation
- Duplicate removal (restaurant-level deduplication to prevent train/test leakage)
- Data type correction (parsing 'rate' and 'approx_cost(for two people)')
- Outlier analysis (IQR method)
- Feature selection & engineering (avoiding target leakage from reviews_list)
- Categorical encoding (One-Hot Encoding) and feature scaling (StandardScaler)
- Stratified train-test split
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CLEANED_DATA_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TEST_SIZE,
    TRAIN_TEST_SPLIT_PATH,
    classify_rating,
)

# Features selected for supervised modeling (strictly leakage-free)
NUMERIC_FEATURES = [
    "approx_cost",
    "votes",
    "log_votes",
    "cuisine_count",
    "rest_type_count",
    "online_order_bin",
    "book_table_bin",
]

CATEGORICAL_FEATURES = [
    "city",
    "primary_cuisine",
    "primary_rest_type",
    "listed_in_type",
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_raw_dataset(filepath: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Zomato restaurant CSV dataset."""
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found at: {filepath}")
    return pd.read_csv(filepath, encoding="utf-8", low_memory=False)


def analyze_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize missing value counts and percentages per column."""
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df) * 100).round(2)
    report = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": df.dtypes.astype(str).values,
            "missing_count": missing_count.values,
            "missing_pct": missing_pct.values,
            "unique_values": df.nunique(dropna=True).values,
        }
    )
    return report.sort_values(by="missing_count", ascending=False).reset_index(drop=True)


def parse_rating_column(series: pd.Series) -> pd.Series:
    """Convert rating strings like '4.1/5' into floats; 'NEW' and '-' become NaN."""
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace("/5", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def parse_cost_column(series: pd.Series) -> pd.Series:
    """Convert cost strings like '1,200' into numeric floats."""
    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def _extract_primary_tag(series: pd.Series, default: str = "Unknown") -> pd.Series:
    """Extract the first comma-separated tag from a multi-label text column."""
    filled = series.fillna(default).astype(str)
    primary = filled.str.split(",").str[0].str.strip()
    return primary.replace("", default)


def _count_tags(series: pd.Series) -> pd.Series:
    """Count comma-separated entries in a text column (0 if missing)."""
    return series.fillna("").astype(str).apply(
        lambda val: len([item for item in val.split(",") if item.strip()])
    )


def analyze_outliers_iqr(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Detect outliers using the Interquartile Range (IQR) method."""
    rows = []
    for col in columns:
        series = df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_mask = (series < lower_bound) | (series > upper_bound)
        rows.append(
            {
                "feature": col,
                "q1": round(q1, 2),
                "median": round(float(series.median()), 2),
                "q3": round(q3, 2),
                "iqr": round(iqr, 2),
                "lower_bound": round(lower_bound, 2),
                "upper_bound": round(upper_bound, 2),
                "outlier_count": int(outlier_mask.sum()),
                "outlier_pct": round(float(outlier_mask.mean() * 100), 2),
                "min_value": round(float(series.min()), 2),
                "max_value": round(float(series.max()), 2),
            }
        )
    return pd.DataFrame(rows)


def clean_and_engineer_features(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw restaurant records, remove duplicates, and engineer model features.

    Steps:
    1. Parse numeric rating and drop rows without valid ratings ('NEW', '-', NaN).
    2. Remove duplicate restaurant listings based on (name, address) to prevent
       the exact same restaurant from appearing in both train and test sets.
    3. Parse 'approx_cost(for two people)' into numeric 'approx_cost'.
    4. Drop leakage/irrelevant columns (reviews_list, url, phone, address, dish_liked, menu_item).
    5. Engineer clean numeric and categorical features.
    """
    stats: dict[str, Any] = {
        "raw_rows": int(len(raw_df)),
        "raw_columns": int(raw_df.shape[1]),
        "exact_row_duplicates_excl_url": int(raw_df.drop(columns=["url"]).duplicated().sum()),
    }

    df = raw_df.copy()

    # Step 1: Parse rating and track unrated rows
    raw_rate_str = df["rate"].astype(str).str.strip()
    stats["unrated_new_count"] = int((raw_rate_str == "NEW").sum())
    stats["unrated_dash_count"] = int((raw_rate_str == "-").sum())
    stats["unrated_nan_count"] = int(df["rate"].isna().sum())

    df["rating"] = parse_rating_column(df["rate"])

    # Step 2: Deduplicate on restaurant identity (name + address)
    # Prefer rows with valid ratings when deduplicating
    df["_has_rating"] = df["rating"].notna().astype(int)
    df = df.sort_values(by=["_has_rating", "votes"], ascending=[False, False])
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["name", "address"], keep="first").copy()
    stats["unique_restaurants_total"] = int(len(df))
    stats["duplicates_removed_name_address"] = int(before_dedup - len(df))

    # Keep only restaurants with valid numerical ratings for supervised modeling
    df = df[df["rating"].notna()].copy()
    stats["rated_unique_restaurants"] = int(len(df))

    # Step 3: Correct data types and parse numeric cost
    df["approx_cost"] = parse_cost_column(df["approx_cost(for two people)"])
    df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(0).astype(int)

    # Step 4: Engineer domain features (strictly free of target leakage)
    df["log_votes"] = np.log1p(df["votes"].clip(lower=0))
    df["online_order_bin"] = (df["online_order"].astype(str).str.strip() == "Yes").astype(int)
    df["book_table_bin"] = (df["book_table"].astype(str).str.strip() == "Yes").astype(int)

    df["cuisines_raw"] = df["cuisines"].fillna("Unknown").astype(str).str.strip()
    df["primary_cuisine"] = _extract_primary_tag(df["cuisines"], default="Unknown")
    df["cuisine_count"] = _count_tags(df["cuisines"]).clip(lower=1)

    df["rest_type_raw"] = df["rest_type"].fillna("Unknown").astype(str).str.strip()
    df["primary_rest_type"] = _extract_primary_tag(df["rest_type"], default="Unknown")
    df["rest_type_count"] = _count_tags(df["rest_type"]).clip(lower=1)

    df["city"] = df["listed_in(city)"].fillna("Unknown").astype(str).str.strip()
    df["location"] = df["location"].fillna("Unknown").astype(str).str.strip()
    df["listed_in_type"] = df["listed_in(type)"].fillna("Unknown").astype(str).str.strip()
    df["online_order"] = df["online_order"].fillna("No").astype(str).str.strip()
    df["book_table"] = df["book_table"].fillna("No").astype(str).str.strip()

    # Step 5: Classification target using consistent project thresholds
    df["rating_category"] = df["rating"].apply(classify_rating)

    # Select clean, readable columns (explicitly excluding reviews_list, url, phone, etc.)
    keep_cols = [
        "name",
        "city",
        "location",
        "primary_cuisine",
        "cuisines_raw",
        "cuisine_count",
        "primary_rest_type",
        "rest_type_raw",
        "rest_type_count",
        "listed_in_type",
        "online_order",
        "book_table",
        "online_order_bin",
        "book_table_bin",
        "approx_cost",
        "votes",
        "log_votes",
        "rating",
        "rating_category",
    ]
    cleaned_df = df[keep_cols].reset_index(drop=True)
    return cleaned_df, stats


def build_preprocessor() -> ColumnTransformer:
    """Create the scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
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

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def prepare_single_input(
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
) -> pd.DataFrame:
    """Build a single-row DataFrame matching MODEL_FEATURES for inference."""
    safe_cost = max(float(approx_cost), 1.0)
    safe_votes = max(int(votes), 0)
    safe_cuisine_count = max(int(cuisine_count), 1)
    safe_rest_count = max(int(rest_type_count), 1)

    online_clean = "Yes" if str(online_order).strip().lower() == "yes" else "No"
    book_clean = "Yes" if str(book_table).strip().lower() == "yes" else "No"

    row = {
        "approx_cost": safe_cost,
        "votes": safe_votes,
        "log_votes": float(np.log1p(safe_votes)),
        "cuisine_count": safe_cuisine_count,
        "rest_type_count": safe_rest_count,
        "online_order_bin": 1 if online_clean == "Yes" else 0,
        "book_table_bin": 1 if book_clean == "Yes" else 0,
        "city": str(city).strip() or "Unknown",
        "primary_cuisine": str(primary_cuisine).strip() or "Unknown",
        "primary_rest_type": str(primary_rest_type).strip() or "Unknown",
        "listed_in_type": str(listed_in_type).strip() or "Delivery",
    }
    return pd.DataFrame([row], columns=MODEL_FEATURES)


def run_preprocessing_pipeline() -> dict[str, Any]:
    """Execute full Phase 1 pipeline and persist cleaned data and fitted preprocessor."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PHASE 1: DATASET INSPECTION & PREPROCESSING")
    print("=" * 70)

    raw_df = load_raw_dataset()
    missing_report = analyze_missing_values(raw_df)
    missing_report.to_csv(OUTPUTS_DIR / "missing_values_report.csv", index=False)

    cleaned_df, stats = clean_and_engineer_features(raw_df)

    # Outlier analysis on numeric attributes before imputation
    outlier_report = analyze_outliers_iqr(cleaned_df, ["approx_cost", "votes", "rating"])
    outlier_report.to_csv(OUTPUTS_DIR / "outlier_report.csv", index=False)

    # Impute remaining small missingness in approx_cost for cleaned EDA CSV using median
    # Note: for ML train/test, SimpleImputer inside ColumnTransformer fits ONLY on X_train!
    eda_df = cleaned_df.copy()
    eda_df["approx_cost"] = eda_df["approx_cost"].fillna(eda_df["approx_cost"].median())
    eda_df.to_csv(CLEANED_DATA_PATH, index=False)

    # Stratified train-test split on rating_category to preserve class proportions
    X = cleaned_df[MODEL_FEATURES].copy()
    y_reg = cleaned_df["rating"].copy()
    y_clf = cleaned_df["rating_category"].copy()

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X,
        y_reg,
        y_clf,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_clf,
    )

    # Fit preprocessor ONLY on training data to avoid data leakage
    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())

    # Save fitted preprocessor & split data for downstream phases
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    joblib.dump(
        {
            "X_train_raw": X_train,
            "X_test_raw": X_test,
            "X_train_processed": X_train_processed,
            "X_test_processed": X_test_processed,
            "y_reg_train": y_reg_train.to_numpy(),
            "y_reg_test": y_reg_test.to_numpy(),
            "y_clf_train": y_clf_train.to_numpy(),
            "y_clf_test": y_clf_test.to_numpy(),
            "feature_names": feature_names,
        },
        TRAIN_TEST_SPLIT_PATH,
    )

    # Compute correlation with rating on training set
    train_corr_df = X_train[NUMERIC_FEATURES].copy()
    train_corr_df["approx_cost"] = train_corr_df["approx_cost"].fillna(
        train_corr_df["approx_cost"].median()
    )
    train_corr_df["rating"] = y_reg_train.values
    corr_with_rating = (
        train_corr_df.corr()["rating"].drop("rating").sort_values(ascending=False).round(4)
    )

    summary = {
        **stats,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "encoded_feature_count": int(len(feature_names)),
        "class_distribution": cleaned_df["rating_category"].value_counts().to_dict(),
        "rating_summary": {
            "mean": round(float(y_reg.mean()), 4),
            "median": round(float(y_reg.median()), 4),
            "std": round(float(y_reg.std()), 4),
            "min": round(float(y_reg.min()), 2),
            "max": round(float(y_reg.max()), 2),
        },
        "train_numeric_correlations_with_rating": corr_with_rating.to_dict(),
    }

    with open(OUTPUTS_DIR / "data_inspection_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Raw dataset shape          : {stats['raw_rows']} rows x {stats['raw_columns']} columns")
    print(f"Unique restaurants (dedup) : {stats['unique_restaurants_total']}")
    print(f"Rated unique restaurants   : {stats['rated_unique_restaurants']}")
    print(f"Train / Test split (80/20) : {len(X_train)} train / {len(X_test)} test")
    print(f"Processed feature count    : {len(feature_names)} features")
    print("\nMissing Values (Top 6 columns in raw data):")
    print(missing_report.head(6).to_string(index=False))
    print("\nIQR Outlier Analysis (Cleaned Rated Restaurants):")
    print(outlier_report.to_string(index=False))
    print("\nRating Category Distribution:")
    print(cleaned_df["rating_category"].value_counts().to_string())
    print("\nTraining Numeric Correlations with Target Rating:")
    print(corr_with_rating.to_string())
    print(f"\nSaved cleaned dataset to   : {CLEANED_DATA_PATH}")
    print(f"Saved preprocessor to      : {PREPROCESSOR_PATH}")
    print(f"Saved train/test split to  : {TRAIN_TEST_SPLIT_PATH}")

    return summary


if __name__ == "__main__":
    run_preprocessing_pipeline()
