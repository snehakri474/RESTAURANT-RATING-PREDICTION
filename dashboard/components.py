"""Reusable UI components, cached data/model loaders, and Plotly visualizations."""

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

CATEGORY_PALETTE = {
    "Low Rated": "#EF4444",
    "Average Rated": "#F59E0B",
    "Highly Rated": "#10B981",
}


def inject_custom_css() -> None:
    """Apply clean SaaS analytics dashboard CSS."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        .app-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: linear-gradient(120deg, #0F172A 0%, #1E293B 55%, #1D4ED8 100%);
            padding: 1.15rem 1.5rem;
            border-radius: 12px;
            color: #FFFFFF;
            margin-bottom: 1.1rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
        }
        .app-topbar h1 {
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .app-topbar p {
            margin: 0.25rem 0 0 0;
            font-size: 0.88rem;
            color: #CBD5E1;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.74rem;
            color: #64748B;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .kpi-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.2rem;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 0.25rem;
        }
        .pred-hero {
            background: linear-gradient(135deg, #EFF6FF 0%, #FFFFFF 100%);
            border: 1px solid #BFDBFE;
            border-left: 5px solid #2563EB;
            border-radius: 12px;
            padding: 1.25rem 1.4rem;
            margin: 0.75rem 0 1rem 0;
        }
        .pred-hero-label {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #1D4ED8;
        }
        .pred-hero-score {
            font-size: 2.5rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.1;
            margin: 0.2rem 0;
        }
        .cat-pill {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            margin-top: 0.25rem;
        }
        .cat-low { background: #FEE2E2; color: #B91C1C; }
        .cat-avg { background: #FEF3C7; color: #B45309; }
        .cat-high { background: #D1FAE5; color: #047857; }
        .section-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0.4rem 0 0.6rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str | None = None) -> None:
    """Render a clean SaaS metric card."""
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_category_pill(category: str) -> str:
    """Return an HTML badge styled according to rating category."""
    css_map = {
        "Low Rated": "cat-low",
        "Average Rated": "cat-avg",
        "Highly Rated": "cat-high",
    }
    cls = css_map.get(category, "cat-avg")
    return f'<span class="cat-pill {cls}">{category}</span>'


def render_prediction_hero(
    title: str,
    primary_value: str,
    category: str,
    model_used: str,
    subtitle: str,
) -> None:
    """Render the visual highlight card for regression or classification output."""
    pill = render_category_pill(category)
    st.markdown(
        f"""
        <div class="pred-hero">
            <div class="pred-hero-label">{title}</div>
            <div class="pred-hero-score">{primary_value}</div>
            {pill}
            <div class="kpi-sub" style="margin-top:0.55rem;">
                <strong>Model:</strong> {model_used} &nbsp;|&nbsp; {subtitle}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_predictor() -> RatingPredictor:
    """Load saved models and preprocessor once per server session."""
    return RatingPredictor()


@st.cache_data
def load_csv_output(filename: str) -> pd.DataFrame:
    """Load a generated CSV artifact with caching."""
    return pd.read_csv(OUTPUTS_DIR / filename)


@st.cache_data
def load_json_output(filename: str) -> dict[str, Any]:
    """Load a generated JSON artifact with caching."""
    with open(OUTPUTS_DIR / filename, encoding="utf-8") as f:
        return json.load(f)


def render_restaurant_input_form(
    df: pd.DataFrame,
    form_key: str,
    model_options: list[str],
    default_model: str,
    model_label: str,
    submit_label: str = "Predict Rating",
) -> tuple[bool, dict[str, Any], str]:
    """Interactive restaurant feature form aligned with all trained model inputs."""
    cities = sorted(df["city"].dropna().unique().tolist())
    cuisines = sorted(df["primary_cuisine"].dropna().unique().tolist())
    rest_types = sorted(df["primary_rest_type"].dropna().unique().tolist())
    listed_types = sorted(df["listed_in_type"].dropna().unique().tolist())

    default_city_idx = cities.index("Koramangala 5th Block") if "Koramangala 5th Block" in cities else 0
    default_cuisine_idx = cuisines.index("North Indian") if "North Indian" in cuisines else 0
    default_rest_idx = rest_types.index("Casual Dining") if "Casual Dining" in rest_types else 0
    default_listed_idx = listed_types.index("Dine-out") if "Dine-out" in listed_types else 0
    default_model_idx = model_options.index(default_model) if default_model in model_options else 0

    with st.form(key=form_key):
        c1, c2, c3 = st.columns(3)
        with c1:
            city = st.selectbox("City / Zone", options=cities, index=default_city_idx)
            primary_cuisine = st.selectbox("Primary Cuisine", options=cuisines, index=default_cuisine_idx)
            primary_rest_type = st.selectbox("Restaurant Type", options=rest_types, index=default_rest_idx)
            listed_in_type = st.selectbox("Service Category", options=listed_types, index=default_listed_idx)
        with c2:
            approx_cost = st.number_input(
                "Average Cost for Two (INR)",
                min_value=20,
                max_value=20000,
                value=700,
                step=50,
            )
            votes = st.number_input(
                "Number of Votes",
                min_value=0,
                max_value=50000,
                value=250,
                step=25,
            )
            cuisine_count = st.slider("Number of Cuisines Offered", min_value=1, max_value=10, value=2)
            rest_type_count = st.slider("Number of Restaurant Formats", min_value=1, max_value=5, value=1)
        with c3:
            online_order = st.radio("Online Delivery Available", options=["Yes", "No"], horizontal=True)
            book_table = st.radio("Table Booking Available", options=["Yes", "No"], horizontal=True)
            chosen_model = st.selectbox(model_label, options=model_options, index=default_model_idx)

        submitted = st.form_submit_button(submit_label, type="primary", width="stretch")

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
        "rest_type_count": rest_type_count,
    }
    return submitted, payload, chosen_model


def plot_rating_gauge(predicted_rating: float) -> go.Figure:
    """Visual gauge meter displaying predicted numerical rating against category bands."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=predicted_rating,
            number={"suffix": " / 5.0", "font": {"size": 30, "color": "#0F172A"}},
            gauge={
                "axis": {"range": [1.0, 5.0], "tickwidth": 1, "tickcolor": "#64748B"},
                "bar": {"color": "#1E293B", "thickness": 0.28},
                "bgcolor": "white",
                "steps": [
                    {"range": [1.0, 3.5], "color": "#FEE2E2"},
                    {"range": [3.5, 4.0], "color": "#FEF3C7"},
                    {"range": [4.0, 5.0], "color": "#D1FAE5"},
                ],
                "threshold": {
                    "line": {"color": "#2563EB", "width": 4},
                    "thickness": 0.8,
                    "value": predicted_rating,
                },
            },
            title={"text": "Rating Scale (Low < 3.5 | Avg 3.5-3.9 | High >= 4.0)", "font": {"size": 13}},
        )
    )
    fig.update_layout(
        height=265,
        margin=dict(l=20, r=20, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#0F172A"),
    )
    return fig


def plot_actual_vs_predicted(preds_df: pd.DataFrame, col_name: str, model_title: str) -> go.Figure:
    """Interactive scatter plot of actual vs. predicted ratings with ideal y=x diagonal."""
    sample_df = preds_df.sample(n=min(1200, len(preds_df)), random_state=42)
    fig = px.scatter(
        sample_df,
        x="Actual_Rating",
        y=col_name,
        opacity=0.55,
        color_discrete_sequence=["#2563EB"],
        title=f"Actual vs. Predicted Ratings ({model_title})",
        labels={"Actual_Rating": "Actual Rating", col_name: "Predicted Rating"},
    )
    fig.add_trace(
        go.Scatter(
            x=[1.8, 4.9],
            y=[1.8, 4.9],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color="#EF4444", dash="dash", width=2),
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=390,
        margin=dict(l=20, r=20, t=48, b=24),
    )
    return fig


def plot_residuals_plotly(preds_df: pd.DataFrame, col_name: str, model_title: str) -> tuple[go.Figure, go.Figure]:
    """Return residual scatter (Predicted vs Residual) and residual distribution histogram."""
    work_df = preds_df[["Actual_Rating", col_name]].copy()
    work_df["Residual"] = work_df["Actual_Rating"] - work_df[col_name]
    sample_df = work_df.sample(n=min(1200, len(work_df)), random_state=42)

    fig_scatter = px.scatter(
        sample_df,
        x=col_name,
        y="Residual",
        opacity=0.5,
        color_discrete_sequence=["#0EA5E9"],
        title=f"Residuals vs. Predicted ({model_title})",
        labels={col_name: "Predicted Rating", "Residual": "Residual (Actual - Predicted)"},
    )
    fig_scatter.add_hline(y=0.0, line_dash="dash", line_color="#EF4444")
    fig_scatter.update_layout(
        template="plotly_white",
        height=360,
        margin=dict(l=20, r=20, t=48, b=24),
    )

    fig_hist = px.histogram(
        work_df,
        x="Residual",
        nbins=40,
        color_discrete_sequence=["#2563EB"],
        title=f"Residual Error Distribution ({model_title})",
        labels={"Residual": "Prediction Error (Actual - Predicted)"},
    )
    fig_hist.add_vline(x=0.0, line_dash="dash", line_color="#EF4444")
    fig_hist.update_layout(
        template="plotly_white",
        height=360,
        margin=dict(l=20, r=20, t=48, b=24),
    )
    return fig_scatter, fig_hist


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
    fig.update_layout(
        template="plotly_white",
        height=380,
        margin=dict(l=20, r=20, t=48, b=24),
    )
    return fig
