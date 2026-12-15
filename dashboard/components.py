"""Reusable UI components, cached loaders, and Plotly charts for the Streamlit dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import OUTPUTS_DIR, RATING_CLASSES
from src.prediction import RatingPredictor


def inject_custom_css() -> None:
    """Apply clean, modern academic dashboard styling."""
    st.markdown(
        """
        <style>
        .main-header {
            background: linear-gradient(135deg, #1E3A5F 0%, #2C5E8A 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 12px;
            color: #FFFFFF;
            margin-bottom: 1.2rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
            color: #DCE8F5;
        }
        .kpi-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #2C5E8A;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.6rem;
        }
        .kpi-label {
            font-size: 0.8rem;
            color: #475569;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.15rem;
        }
        .topic-badge {
            display: inline-block;
            background-color: #E0F2FE;
            color: #0369A1;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str) -> None:
    """Render a styled KPI metric card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_banner(title: str, subtitle: str, topic_tag: str) -> None:
    """Render a consistent header and topic tag at the top of each page."""
    st.markdown(f'<span class="topic-badge">{topic_tag}</span>', unsafe_allow_html=True)
    st.subheader(title)
    st.caption(subtitle)


@st.cache_resource
def load_predictor() -> RatingPredictor:
    """Load saved models and preprocessor once per Streamlit session."""
    return RatingPredictor()


@st.cache_data
def load_csv_output(filename: str) -> pd.DataFrame:
    """Load a generated CSV output table with caching."""
    return pd.read_csv(OUTPUTS_DIR / filename)


@st.cache_data
def load_json_output(filename: str) -> dict[str, Any]:
    """Load a generated JSON output artifact with caching."""
    with open(OUTPUTS_DIR / filename, encoding="utf-8") as f:
        return json.load(f)


def render_restaurant_input_form(
    df: pd.DataFrame,
    form_key: str,
    model_options: list[str],
    default_model: str,
    model_label: str,
) -> tuple[bool, dict[str, Any], str]:
    """Reusable interactive restaurant feature input form for Regression & Classification pages."""
    cities = sorted(df["city"].dropna().unique().tolist())
    cuisines = sorted(df["primary_cuisine"].value_counts().head(45).index.tolist())
    rest_types = sorted(df["primary_rest_type"].dropna().unique().tolist())
    listed_types = sorted(df["listed_in_type"].dropna().unique().tolist())

    default_idx = model_options.index(default_model) if default_model in model_options else 0

    with st.form(key=form_key):
        c1, c2, c3 = st.columns(3)
        with c1:
            approx_cost = st.number_input(
                "Average Cost for Two (INR)",
                min_value=50,
                max_value=10000,
                value=600,
                step=50,
            )
            votes = st.number_input(
                "Number of Votes",
                min_value=0,
                max_value=25000,
                value=220,
                step=10,
            )
            cuisine_count = st.slider("Number of Cuisines Offered", min_value=1, max_value=8, value=2)
        with c2:
            city = st.selectbox("City / Zone (Bangalore)", options=cities, index=0)
            primary_cuisine = st.selectbox("Primary Cuisine", options=cuisines, index=0)
            primary_rest_type = st.selectbox("Restaurant Type", options=rest_types, index=0)
        with c3:
            online_order = st.radio("Online Delivery Available?", options=["Yes", "No"], horizontal=True)
            book_table = st.radio("Table Booking Available?", options=["Yes", "No"], horizontal=True)
            listed_in_type = st.selectbox("Service Category", options=listed_types, index=0)
            chosen_model = st.selectbox(model_label, options=model_options, index=default_idx)

        submitted = st.form_submit_button("Predict Restaurant Rating", use_container_width=True)

    payload = {
        "approx_cost": approx_cost,
        "votes": votes,
        "city": city,
        "primary_cuisine": primary_cuisine,
        "primary_rest_type": primary_rest_type,
        "online_order": online_order,
        "book_table": book_table,
        "listed_in_type": listed_in_type,
        "cuisine_count": cuisine_count,
        "rest_type_count": 1,
    }
    return submitted, payload, chosen_model


def plot_actual_vs_predicted(preds_df: pd.DataFrame, col_name: str, model_title: str) -> go.Figure:
    """Interactive scatter plot of actual vs. predicted ratings with ideal diagonal."""
    sample_df = preds_df.sample(n=min(1200, len(preds_df)), random_state=42)
    fig = px.scatter(
        sample_df,
        x="Actual_Rating",
        y=col_name,
        opacity=0.55,
        title=f"Actual vs. Predicted Ratings ({model_title})",
        labels={"Actual_Rating": "Actual Rating", col_name: "Predicted Rating"},
    )
    fig.add_trace(
        go.Scatter(
            x=[1.8, 4.9],
            y=[1.8, 4.9],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color="#E74C3C", dash="dash"),
        )
    )
    return fig


def plot_confusion_matrix_plotly(cm: list[list[int]], model_name: str) -> go.Figure:
    """Interactive heatmap for 3x3 rating category confusion matrix."""
    fig = px.imshow(
        cm,
        x=RATING_CLASSES,
        y=RATING_CLASSES,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={"x": "Predicted Category", "y": "Actual Category", "color": "Count"},
        title=f"Confusion Matrix — {model_name}",
    )
    return fig
