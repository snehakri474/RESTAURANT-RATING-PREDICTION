"""Restaurant Rating Prediction — End-to-End Interactive ML Application.

Pages:
1. Overview
2. Data Exploration
3. Rating Prediction (Regression)
4. Rating Classification
5. Restaurant Insights (Clustering & PCA)
6. Cuisine and Market Patterns (Association Rules)
7. Model Performance
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components import (
    CATEGORY_PALETTE,
    inject_custom_css,
    load_csv_output,
    load_json_output,
    load_predictor,
    plot_actual_vs_predicted,
    plot_confusion_matrix_plotly,
    plot_rating_gauge,
    plot_residuals_plotly,
    render_kpi_card,
    render_prediction_hero,
    render_restaurant_input_form,
)
from src.config import OUTPUTS_DIR, RATING_CLASSES
from src.data_preprocessing import prepare_single_input
from src.eda import (
    PRICE_TIER_ORDER,
    add_price_tier,
    plot_city_rating_distribution_plotly,
    plot_correlation_heatmap_plotly,
    plot_price_category_rating_plotly,
    plot_rating_histogram_plotly,
    plot_scatter_feature_vs_rating_plotly,
    plot_top_group_bar_plotly,
    plot_top_rated_cuisines_plotly,
)
from src.prediction import validate_restaurant_input

st.set_page_config(
    page_title="Restaurant Rating Prediction",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

st.markdown(
    """
    <div class="app-topbar">
        <div>
            <h1>Restaurant Rating Prediction</h1>
            <p>Interactive Predictive Analytics, Customer Segmentation & Market Pattern Platform</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

PAGES = [
    "Overview",
    "Data Exploration",
    "Rating Prediction",
    "Rating Classification",
    "Restaurant Insights",
    "Cuisine & Market Patterns",
    "Model Performance",
]

# Load cached dataset, outputs, and pre-trained models once
df = load_csv_output("cleaned_restaurants.csv")
df_tiered = add_price_tier(df)
predictor = load_predictor()

with st.sidebar:
    st.markdown("### Navigation")
    selected_page = st.radio(
        "Navigation",
        PAGES,
        index=0,
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Rating Thresholds**")
    st.markdown(
        "- **Low Rated:** `< 3.5`\n"
        "- **Average Rated:** `3.5 – 3.9`\n"
        "- **Highly Rated:** `>= 4.0`"
    )
    st.divider()
    st.caption(
        f"Dataset: {len(df):,} restaurants | "
        f"{df['city'].nunique()} city zones | "
        f"{df['primary_cuisine'].nunique()} cuisines"
    )


# ===========================================================================
# PAGE 1: OVERVIEW
# ===========================================================================
if selected_page == "Overview":
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Restaurants", f"{len(df):,}", "Unique rated listings")
    with k2:
        render_kpi_card("Average Rating", f"{df['rating'].mean():.2f} / 5.0", f"Median: {df['rating'].median():.1f}")
    with k3:
        render_kpi_card("Total Votes", f"{int(df['votes'].sum()):,}", f"Median: {int(df['votes'].median()):,} / rest.")
    with k4:
        render_kpi_card("Cuisines", f"{df['primary_cuisine'].nunique()}", "Primary categories")
    with k5:
        render_kpi_card("Avg Cost for Two", f"₹{df['approx_cost'].mean():.0f}", f"Median: ₹{df['approx_cost'].median():.0f}")

    r1c1, r1c2 = st.columns([1.2, 1])
    with r1c1:
        st.plotly_chart(plot_rating_histogram_plotly(df), width="stretch")
    with r1c2:
        st.plotly_chart(plot_top_rated_cuisines_plotly(df, min_count=20, top_n=10), width="stretch")

    r2c1, r2c2 = st.columns([1.2, 1])
    with r2c1:
        st.plotly_chart(plot_city_rating_distribution_plotly(df, top_n=12), width="stretch")
    with r2c2:
        st.plotly_chart(plot_price_category_rating_plotly(df), width="stretch")

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        st.plotly_chart(
            plot_scatter_feature_vs_rating_plotly(
                df,
                "approx_cost",
                "Rating vs. Price (Cost for Two)",
                "Approximate Cost for Two (INR)",
            ),
            width="stretch",
        )
    with r3c2:
        st.plotly_chart(
            plot_scatter_feature_vs_rating_plotly(
                df,
                "votes",
                "Rating vs. Customer Votes (Log Scale)",
                "Votes",
                log_x=True,
            ),
            width="stretch",
        )


# ===========================================================================
# PAGE 2: DATA EXPLORATION
# ===========================================================================
elif selected_page == "Data Exploration":
    st.markdown('<div class="section-title">Interactive Restaurant Data Explorer</div>', unsafe_allow_html=True)

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.2, 1.2])
        with f1:
            search_query = st.text_input(
                "Search Restaurant, Location, or Cuisine",
                placeholder="e.g., Truffles, Indiranagar, Biryani...",
            )
        with f2:
            all_cities = sorted(df["city"].dropna().unique().tolist())
            selected_cities = st.multiselect("City / Zone", options=all_cities, default=[])
        with f3:
            all_cuisines = sorted(df["primary_cuisine"].dropna().unique().tolist())
            selected_cuisines = st.multiselect("Primary Cuisine", options=all_cuisines, default=[])
        with f4:
            selected_tiers = st.multiselect("Price Category", options=PRICE_TIER_ORDER, default=[])

        s1, s2, s3, s4 = st.columns([1.3, 1.3, 0.9, 0.9])
        with s1:
            min_cost, max_cost = int(df["approx_cost"].min()), int(df["approx_cost"].max())
            cost_range = st.slider(
                "Price Range (Cost for Two INR)",
                min_value=min_cost,
                max_value=max_cost,
                value=(min_cost, max_cost),
                step=50,
            )
        with s2:
            min_rate, max_rate = float(df["rating"].min()), float(df["rating"].max())
            rating_range = st.slider(
                "Rating Range",
                min_value=min_rate,
                max_value=max_rate,
                value=(min_rate, max_rate),
                step=0.1,
            )
        with s3:
            online_filter = st.selectbox("Online Delivery", options=["All", "Yes", "No"])
        with s4:
            table_filter = st.selectbox("Table Booking", options=["All", "Yes", "No"])

    # Apply filters dynamically
    filtered = df_tiered[
        (df_tiered["approx_cost"] >= cost_range[0])
        & (df_tiered["approx_cost"] <= cost_range[1])
        & (df_tiered["rating"] >= rating_range[0])
        & (df_tiered["rating"] <= rating_range[1])
    ]
    if selected_cities:
        filtered = filtered[filtered["city"].isin(selected_cities)]
    if selected_cuisines:
        filtered = filtered[filtered["primary_cuisine"].isin(selected_cuisines)]
    if selected_tiers:
        filtered = filtered[filtered["price_tier"].astype(str).isin(selected_tiers)]
    if online_filter != "All":
        filtered = filtered[filtered["online_order"] == online_filter]
    if table_filter != "All":
        filtered = filtered[filtered["book_table"] == table_filter]
    if search_query.strip():
        q = search_query.strip().lower()
        mask = (
            filtered["name"].astype(str).str.lower().str.contains(q, na=False)
            | filtered["location"].astype(str).str.lower().str.contains(q, na=False)
            | filtered["cuisines_raw"].astype(str).str.lower().str.contains(q, na=False)
        )
        filtered = filtered[mask]

    if filtered.empty:
        st.warning("No restaurants match the selected filters. Widen one or more criteria to explore records.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Matched Restaurants", f"{len(filtered):,}", f"{len(filtered) / len(df) * 100:.1f}% of dataset")
        with m2:
            render_kpi_card("Filtered Avg Rating", f"{filtered['rating'].mean():.2f} / 5.0")
        with m3:
            render_kpi_card("Filtered Avg Cost", f"₹{filtered['approx_cost'].mean():.0f}")
        with m4:
            render_kpi_card("Filtered Total Votes", f"{int(filtered['votes'].sum()):,}")

        t_dist, t_rel, t_geo, t_corr, t_table = st.tabs(
            [
                "Rating & Price Distributions",
                "Cost & Votes Analysis",
                "Cuisine & City Performance",
                "Feature Correlations",
                "Restaurant Records Table",
            ]
        )

        with t_dist:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(plot_rating_histogram_plotly(filtered), width="stretch")
            with c2:
                st.plotly_chart(plot_price_category_rating_plotly(filtered), width="stretch")

        with t_rel:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    plot_scatter_feature_vs_rating_plotly(
                        filtered, "approx_cost", "Cost for Two vs. Rating", "Cost for Two (INR)"
                    ),
                    width="stretch",
                )
            with c2:
                log_votes_axis = st.checkbox("Log scale on Votes axis", value=True, key="eda_log_votes")
                st.plotly_chart(
                    plot_scatter_feature_vs_rating_plotly(
                        filtered, "votes", "Votes vs. Rating", "Votes", log_x=log_votes_axis
                    ),
                    width="stretch",
                )

        with t_geo:
            top_n = st.slider("Top Categories to Display", min_value=5, max_value=20, value=12)
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    plot_top_group_bar_plotly(
                        filtered,
                        "primary_cuisine",
                        top_n,
                        f"Top {top_n} Cuisines (Volume & Avg Rating)",
                        "Primary Cuisine",
                    ),
                    width="stretch",
                )
            with c2:
                st.plotly_chart(
                    plot_city_rating_distribution_plotly(filtered, top_n=top_n),
                    width="stretch",
                )

        with t_corr:
            st.plotly_chart(plot_correlation_heatmap_plotly(filtered), width="stretch")

        with t_table:
            display_cols = [
                "name",
                "city",
                "location",
                "primary_cuisine",
                "primary_rest_type",
                "approx_cost",
                "votes",
                "online_order",
                "book_table",
                "rating",
                "rating_category",
            ]
            sorted_filtered = filtered[display_cols].sort_values(by=["rating", "votes"], ascending=[False, False])
            st.dataframe(sorted_filtered.head(500), width="stretch", hide_index=True)
            st.download_button(
                label=f"Download Filtered Dataset ({len(sorted_filtered):,} rows CSV)",
                data=sorted_filtered.to_csv(index=False).encode("utf-8"),
                file_name="filtered_restaurants.csv",
                mime="text/csv",
            )


# ===========================================================================
# PAGE 3: RATING PREDICTION (MAIN FEATURE)
# ===========================================================================
elif selected_page == "Rating Prediction":
    st.markdown('<div class="section-title">Predict Restaurant Rating (Regression)</div>', unsafe_allow_html=True)

    submitted, payload, chosen_reg_model = render_restaurant_input_form(
        df=df,
        form_key="main_reg_form",
        model_options=predictor.get_regression_model_names(),
        default_model=predictor.best_regression_name,
        model_label="Regression Model",
        submit_label="Generate Rating Prediction",
    )

    if submitted or "last_reg_payload" in st.session_state:
        active_payload = payload if submitted else st.session_state["last_reg_payload"]
        active_model = chosen_reg_model if submitted else st.session_state["last_reg_model"]

        try:
            validated = validate_restaurant_input(**active_payload)
            st.session_state["last_reg_payload"] = validated
            st.session_state["last_reg_model"] = active_model

            input_df = prepare_single_input(**validated)
            res = predictor.predict_regression(input_df, model_name=active_model)
            all_reg_preds = predictor.compare_regression_models(input_df)

            hero_col, gauge_col = st.columns([1.15, 1])
            with hero_col:
                render_prediction_hero(
                    title="Predicted Aggregate Rating",
                    primary_value=f"{res['predicted_rating']:.2f} / 5.0",
                    category=res["derived_category"],
                    model_used=res["model_used"],
                    subtitle=f"Test R²: {res['metrics']['R2']:.4f} | RMSE: {res['metrics']['RMSE']:.4f}",
                )

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    render_kpi_card("Test MAE", f"{res['metrics']['MAE']:.4f}")
                with m2:
                    render_kpi_card("Test MSE", f"{res['metrics']['MSE']:.4f}")
                with m3:
                    render_kpi_card("Test RMSE", f"{res['metrics']['RMSE']:.4f}")
                with m4:
                    render_kpi_card("Test R²", f"{res['metrics']['R2']:.4f}")

            with gauge_col:
                st.plotly_chart(plot_rating_gauge(res["predicted_rating"]), width="stretch")

            st.divider()
            c_left, c_right = st.columns([1.3, 1])
            with c_left:
                fig_cmp = px.bar(
                    all_reg_preds.sort_values(by="Predicted Rating", ascending=True),
                    x="Predicted Rating",
                    y="Model",
                    orientation="h",
                    color="Test R²",
                    color_continuous_scale="Blues",
                    text="Predicted Rating",
                    title="Prediction Comparison Across All Regression Models",
                )
                fig_cmp.update_traces(texttemplate="%{text:.2f}", textposition="outside")
                fig_cmp.update_xaxes(range=[1.0, 5.2])
                fig_cmp.update_layout(template="plotly_white", height=360, margin=dict(l=20, r=20, t=48, b=20))
                st.plotly_chart(fig_cmp, width="stretch")
                st.dataframe(all_reg_preds, width="stretch", hide_index=True)

            with c_right:
                st.markdown("**Actual Feature Values Used for Inference**")
                feature_view = pd.DataFrame(
                    [{"Feature": k, "Value": str(v)} for k, v in validated.items()]
                )
                st.dataframe(feature_view, width="stretch", hide_index=True)

                export_df = all_reg_preds.copy()
                for k, v in validated.items():
                    export_df[k] = v
                st.download_button(
                    label="Download Prediction Report (CSV)",
                    data=export_df.to_csv(index=False).encode("utf-8"),
                    file_name="rating_prediction_report.csv",
                    mime="text/csv",
                    width="stretch",
                )

        except ValueError as err:
            st.error(f"Invalid input: {err}")


# ===========================================================================
# PAGE 4: RATING CLASSIFICATION
# ===========================================================================
elif selected_page == "Rating Classification":
    st.markdown('<div class="section-title">Predict Rating Category (Classification)</div>', unsafe_allow_html=True)

    clf_results = load_csv_output("all_classification_results.csv").drop(columns=["Task"])
    all_cms = load_json_output("all_confusion_matrices.json")["matrices"]

    submitted, payload, chosen_clf_model = render_restaurant_input_form(
        df=df,
        form_key="main_clf_form",
        model_options=predictor.get_classification_model_names(),
        default_model=predictor.best_classification_name,
        model_label="Classification Model",
        submit_label="Classify Restaurant Rating",
    )

    if submitted or "last_clf_payload" in st.session_state:
        active_payload = payload if submitted else st.session_state["last_clf_payload"]
        active_model = chosen_clf_model if submitted else st.session_state["last_clf_model"]

        try:
            validated = validate_restaurant_input(**active_payload)
            st.session_state["last_clf_payload"] = validated
            st.session_state["last_clf_model"] = active_model

            input_df = prepare_single_input(**validated)
            clf_res = predictor.predict_classification(input_df, model_name=active_model)
            all_clf_preds = predictor.compare_classification_models(input_df)

            left_h, right_p = st.columns([1.1, 1])
            with left_h:
                top_conf = (
                    f"Confidence: {clf_res['probabilities_pct'][clf_res['predicted_category']]:.1f}%"
                    if clf_res["probabilities_pct"]
                    else "Probability unavailable"
                )
                render_prediction_hero(
                    title="Predicted Rating Category",
                    primary_value=clf_res["predicted_category"],
                    category=clf_res["predicted_category"],
                    model_used=clf_res["model_used"],
                    subtitle=top_conf,
                )

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    render_kpi_card("Accuracy", f"{clf_res['metrics']['Accuracy']:.4f}")
                with m2:
                    render_kpi_card("Precision", f"{clf_res['metrics']['Precision']:.4f}")
                with m3:
                    render_kpi_card("Recall", f"{clf_res['metrics']['Recall']:.4f}")
                with m4:
                    render_kpi_card("F1 Score", f"{clf_res['metrics']['F1_Score']:.4f}")

            with right_p:
                if clf_res["probabilities_pct"]:
                    prob_df = pd.DataFrame(
                        {
                            "Category": list(clf_res["probabilities_pct"].keys()),
                            "Probability (%)": list(clf_res["probabilities_pct"].values()),
                        }
                    )
                    fig_prob = px.bar(
                        prob_df,
                        x="Category",
                        y="Probability (%)",
                        color="Category",
                        text="Probability (%)",
                        color_discrete_map=CATEGORY_PALETTE,
                        title=f"Class Probability Distribution ({clf_res['model_used']})",
                    )
                    fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                    fig_prob.update_yaxes(range=[0, 110])
                    fig_prob.update_layout(
                        template="plotly_white",
                        showlegend=False,
                        height=300,
                        margin=dict(l=20, r=20, t=48, b=20),
                    )
                    st.plotly_chart(fig_prob, width="stretch")

            st.markdown("**Live Comparison Across All Classification Models**")
            st.dataframe(all_clf_preds, width="stretch", hide_index=True)

            st.download_button(
                label="Download Classification Comparison (CSV)",
                data=all_clf_preds.to_csv(index=False).encode("utf-8"),
                file_name="rating_classification_report.csv",
                mime="text/csv",
            )
        except ValueError as err:
            st.error(f"Invalid input: {err}")

    st.divider()
    c1, c2 = st.columns([1, 1.2])
    with c1:
        cm_names = list(all_cms.keys())
        default_cm_idx = cm_names.index(predictor.best_classification_name) if predictor.best_classification_name in cm_names else 0
        cm_choice = st.selectbox("Confusion Matrix Model", options=cm_names, index=default_cm_idx)
        st.plotly_chart(plot_confusion_matrix_plotly(all_cms[cm_choice], cm_choice), width="stretch")
    with c2:
        melted_clf = clf_results.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_clf_metrics = px.bar(
            melted_clf,
            x="Score",
            y="Model",
            color="Metric",
            barmode="group",
            orientation="h",
            title="Classifier Evaluation Metrics (Test Set)",
        )
        fig_clf_metrics.update_xaxes(range=[0, 1.0])
        fig_clf_metrics.update_layout(template="plotly_white", height=380, margin=dict(l=20, r=20, t=48, b=20))
        st.plotly_chart(fig_clf_metrics, width="stretch")


# ===========================================================================
# PAGE 5: RESTAURANT INSIGHTS (CLUSTERING & PCA)
# ===========================================================================
elif selected_page == "Restaurant Insights":
    st.markdown('<div class="section-title">Customer & Market Segments (Clustering)</div>', unsafe_allow_html=True)

    elbow_df = load_csv_output("elbow_curve.csv")
    profiles_df = load_csv_output("cluster_profiles.csv")
    clustered_pca = load_csv_output("clustered_restaurants_pca.csv")
    linkage_df = load_csv_output("hierarchical_linkage_comparison.csv")

    # Segment KPI strip
    cols = st.columns(len(profiles_df))
    for col, (_, row) in zip(cols, profiles_df.iterrows()):
        with col:
            render_kpi_card(
                str(row["cluster_label"]),
                f"{int(row['restaurant_count']):,}",
                f"Avg ★ {row['avg_rating']:.2f} | Avg ₹{row['avg_cost']:.0f}",
            )

    tab_seg, tab_inspect, tab_hier = st.tabs(
        ["Segment Map & Elbow Method", "Inspect Cluster Restaurants", "Hierarchical Linkages & PCA"]
    )

    with tab_seg:
        c1, c2 = st.columns([1.35, 1])
        with c1:
            sample_cluster = clustered_pca.sample(n=min(3500, len(clustered_pca)), random_state=42)
            fig_pca = px.scatter(
                sample_cluster,
                x="PC1",
                y="PC2",
                color="cluster_label",
                opacity=0.65,
                hover_data=["name", "city", "primary_cuisine", "approx_cost", "votes", "rating"],
                title="2D PCA Projection of Restaurant Segments (K-Means, K=4)",
                labels={"cluster_label": "Segment"},
            )
            fig_pca.update_layout(template="plotly_white", height=410, margin=dict(l=20, r=20, t=48, b=20))
            st.plotly_chart(fig_pca, width="stretch")
        with c2:
            fig_elbow = px.line(
                elbow_df,
                x="k",
                y="inertia_wcss",
                markers=True,
                title="Elbow Curve (WCSS vs. K)",
                labels={"k": "Number of Clusters (K)", "inertia_wcss": "Inertia (WCSS)"},
            )
            fig_elbow.add_vline(x=4, line_dash="dash", line_color="#EF4444", annotation_text="Selected K=4")
            fig_elbow.update_layout(template="plotly_white", height=410, margin=dict(l=20, r=20, t=48, b=20))
            st.plotly_chart(fig_elbow, width="stretch")

        st.markdown("**Cluster Profiles Summary**")
        st.dataframe(profiles_df, width="stretch", hide_index=True)

    with tab_inspect:
        cluster_options = profiles_df["cluster_label"].tolist()
        selected_cluster = st.selectbox("Select a Restaurant Segment to Inspect", options=cluster_options)
        sub_cluster = clustered_pca[clustered_pca["cluster_label"] == selected_cluster]

        s1, s2, s3, s4 = st.columns(4)
        with s1:
            render_kpi_card("Segment Size", f"{len(sub_cluster):,}", f"{len(sub_cluster)/len(clustered_pca)*100:.1f}% of total")
        with s2:
            render_kpi_card("Average Rating", f"{sub_cluster['rating'].mean():.2f} / 5.0")
        with s3:
            render_kpi_card("Average Price (2)", f"₹{sub_cluster['approx_cost'].mean():.0f}")
        with s4:
            render_kpi_card("Average Votes", f"{sub_cluster['votes'].mean():.0f}")

        cc1, cc2 = st.columns(2)
        with cc1:
            cuisine_dist = (
                sub_cluster["primary_cuisine"]
                .value_counts()
                .head(12)
                .reset_index()
            )
            cuisine_dist.columns = ["Cuisine", "Count"]
            fig_c_dist = px.bar(
                cuisine_dist.sort_values(by="Count", ascending=True),
                x="Count",
                y="Cuisine",
                orientation="h",
                color="Count",
                color_continuous_scale="Teal",
                title=f"Top Cuisines in '{selected_cluster}'",
            )
            fig_c_dist.update_layout(template="plotly_white", height=360, margin=dict(l=20, r=20, t=48, b=20))
            st.plotly_chart(fig_c_dist, width="stretch")
        with cc2:
            fig_r_dist = px.histogram(
                sub_cluster,
                x="rating",
                nbins=25,
                color_discrete_sequence=["#2563EB"],
                title=f"Rating Distribution in '{selected_cluster}'",
                labels={"rating": "Rating", "count": "Restaurants"},
            )
            fig_r_dist.update_layout(template="plotly_white", height=360, margin=dict(l=20, r=20, t=48, b=20))
            st.plotly_chart(fig_r_dist, width="stretch")

        cluster_search = st.text_input("Search within segment", placeholder="Filter by restaurant name, city, or cuisine...")
        view_sub = sub_cluster
        if cluster_search.strip():
            q = cluster_search.strip().lower()
            view_sub = sub_cluster[
                sub_cluster["name"].astype(str).str.lower().str.contains(q, na=False)
                | sub_cluster["city"].astype(str).str.lower().str.contains(q, na=False)
                | sub_cluster["primary_cuisine"].astype(str).str.lower().str.contains(q, na=False)
            ]

        cols_show = ["name", "city", "primary_cuisine", "primary_rest_type", "approx_cost", "votes", "online_order", "book_table", "rating"]
        out_cluster = view_sub[cols_show].sort_values(by=["rating", "votes"], ascending=[False, False])
        st.dataframe(out_cluster.head(400), width="stretch", hide_index=True)
        st.download_button(
            label=f"Download Segment Restaurants ({len(out_cluster):,} rows CSV)",
            data=out_cluster.to_csv(index=False).encode("utf-8"),
            file_name="cluster_restaurants.csv",
            mime="text/csv",
        )

    with tab_hier:
        h1, h2 = st.columns([1, 1.3])
        with h1:
            st.markdown("**Hierarchical Linkage Comparison**")
            st.dataframe(linkage_df, width="stretch", hide_index=True)
        with h2:
            dendro_path = OUTPUTS_DIR / "figures" / "06_hierarchical_dendrogram.png"
            if dendro_path.exists():
                st.image(str(dendro_path), caption="Truncated Hierarchical Clustering Dendrogram", width="stretch")


# ===========================================================================
# PAGE 6: CUISINE AND MARKET PATTERNS (ASSOCIATION RULES)
# ===========================================================================
elif selected_page == "Cuisine & Market Patterns":
    st.markdown('<div class="section-title">Cuisine Combinations & Association Rules</div>', unsafe_allow_html=True)

    rules_df = load_csv_output("association_rules.csv")
    cuisine_combos = load_csv_output("cuisine_combinations.csv")
    cuisine_rules = load_csv_output("cuisine_association_rules.csv")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Multi-Cuisine Combos", f"{len(cuisine_combos)}")
    with k2:
        render_kpi_card("Discovered Rules", f"{len(rules_df)}")
    with k3:
        top_pair = cuisine_combos.iloc[0]["itemsets_str"] if not cuisine_combos.empty else "-"
        top_sup = cuisine_combos.iloc[0]["support"] if not cuisine_combos.empty else 0.0
        render_kpi_card("Top Cuisine Pair", top_pair, f"Support: {top_sup:.1%}")
    with k4:
        max_lift = rules_df["lift"].max() if not rules_df.empty else 0.0
        render_kpi_card("Highest Rule Lift", f"{max_lift:.2f}x")

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.3, 1, 1, 1])
        with f1:
            rule_search = st.text_input("Filter Rules by Cuisine or Attribute", placeholder="e.g., North Indian, Table Booking, Cafe...")
        with f2:
            min_sup = st.slider("Min Support", min_value=0.04, max_value=0.30, value=0.04, step=0.01)
        with f3:
            min_conf = st.slider("Min Confidence", min_value=0.45, max_value=0.95, value=0.50, step=0.05)
        with f4:
            min_lift = st.slider("Min Lift", min_value=1.15, max_value=8.0, value=1.50, step=0.25)

    filtered_rules = rules_df[
        (rules_df["support"] >= min_sup)
        & (rules_df["confidence"] >= min_conf)
        & (rules_df["lift"] >= min_lift)
    ]
    if rule_search.strip():
        q = rule_search.strip().lower()
        filtered_rules = filtered_rules[
            filtered_rules["antecedents"].astype(str).str.lower().str.contains(q, na=False)
            | filtered_rules["consequents"].astype(str).str.lower().str.contains(q, na=False)
        ]

    c1, c2 = st.columns(2)
    with c1:
        top_combos = cuisine_combos.head(12).sort_values(by="support", ascending=True)
        fig_combos = px.bar(
            top_combos,
            x="support",
            y="itemsets_str",
            orientation="h",
            color="support",
            color_continuous_scale="Blues",
            text="support",
            title="Most Frequent Multi-Cuisine Combinations",
            labels={"support": "Support", "itemsets_str": "Cuisine Combination"},
        )
        fig_combos.update_traces(texttemplate="%{text:.1%}", textposition="outside")
        fig_combos.update_layout(template="plotly_white", height=390, margin=dict(l=20, r=20, t=48, b=20))
        st.plotly_chart(fig_combos, width="stretch")

    with c2:
        if not filtered_rules.empty:
            fig_rules = px.scatter(
                filtered_rules,
                x="support",
                y="confidence",
                size="lift",
                color="lift",
                color_continuous_scale="Tealgrn",
                hover_data=["antecedents", "consequents"],
                title=f"Association Rules: Support vs. Confidence ({len(filtered_rules)} rules)",
            )
            fig_rules.update_layout(template="plotly_white", height=390, margin=dict(l=20, r=20, t=48, b=20))
            st.plotly_chart(fig_rules, width="stretch")
        else:
            st.info("No association rules match the active thresholds.")

    t_all, t_cuis = st.tabs(["Cross-Attribute Association Rules", "Pure Cuisine-to-Cuisine Rules"])
    with t_all:
        st.dataframe(filtered_rules.head(50), width="stretch", hide_index=True)
        st.download_button(
            label="Download Filtered Association Rules (CSV)",
            data=filtered_rules.to_csv(index=False).encode("utf-8"),
            file_name="association_rules_filtered.csv",
            mime="text/csv",
        )
    with t_cuis:
        st.dataframe(cuisine_rules.head(30), width="stretch", hide_index=True)


# ===========================================================================
# PAGE 7: MODEL PERFORMANCE
# ===========================================================================
elif selected_page == "Model Performance":
    st.markdown('<div class="section-title">Model Benchmarks, Residuals & Ensemble Analysis</div>', unsafe_allow_html=True)

    reg_results = load_csv_output("all_regression_results.csv").drop(columns=["Task"])
    clf_results = load_csv_output("all_classification_results.csv").drop(columns=["Task"])
    reg_preds = load_csv_output("regression_predictions.csv")
    all_cms = load_json_output("all_confusion_matrices.json")["matrices"]
    bv_df = load_csv_output("bias_variance_tradeoff.csv")
    fi_df = load_csv_output("feature_importances.csv")
    loss_df = load_csv_output("mlp_loss_curves.csv")

    best_reg = reg_results.iloc[0]
    best_clf = clf_results.iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Top Regressor", str(best_reg["Model"]), f"R²: {best_reg['R2']:.4f}")
    with k2:
        render_kpi_card("Best Reg RMSE / MAE", f"{best_reg['RMSE']:.4f} / {best_reg['MAE']:.4f}")
    with k3:
        render_kpi_card("Top Classifier", str(best_clf["Model"]), f"F1: {best_clf['F1_Score']:.4f}")
    with k4:
        render_kpi_card("Best Clf Acc / ROC-AUC", f"{best_clf['Accuracy']:.4f} / {best_clf['ROC_AUC']:.4f}")

    tab_reg, tab_clf, tab_ens = st.tabs(
        ["Regression & Residuals", "Classification & Confusion Matrices", "Bias-Variance, Ensembles & Feature Importance"]
    )

    with tab_reg:
        c1, c2 = st.columns([1.1, 1])
        with c1:
            fig_reg_r2 = px.bar(
                reg_results.sort_values(by="R2", ascending=True),
                x="R2",
                y="Model",
                orientation="h",
                color="RMSE",
                color_continuous_scale="Teal_r",
                text="R2",
                title="Regression Test R² (with Train R² in Table)",
            )
            fig_reg_r2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig_reg_r2.update_layout(template="plotly_white", height=370, margin=dict(l=20, r=20, t=48, b=20))
            st.plotly_chart(fig_reg_r2, width="stretch")
        with c2:
            fig_train_test_reg = px.bar(
                reg_results.melt(id_vars="Model", value_vars=["Train_R2", "R2"], var_name="Split", value_name="R2_Score"),
                x="R2_Score",
                y="Model",
                color="Split",
                barmode="group",
                orientation="h",
                title="Train vs. Test R² (Generalization Check)",
            )
            fig_train_test_reg.update_layout(template="plotly_white", height=370, margin=dict(l=20, r=20, t=48, b=20))
            st.plotly_chart(fig_train_test_reg, width="stretch")

        st.dataframe(reg_results, width="stretch", hide_index=True)

        pred_col_map = {
            "Gradient Boosting Regressor": "Gradient_Boosting_Regressor",
            "Random Forest Regressor": "Random_Forest_Regressor",
            "Bagging Regressor": "Bagging_Regressor",
            "Polynomial Regression (Degree 2)": "Polynomial_Regression",
            "Multiple Linear Regression": "Multiple_Linear_Regression",
            "MLP Regressor (64, 32)": "MLP_Regressor",
            "Simple Linear Regression (log_votes)": "Simple_Linear_Regression",
            "AdaBoost Regressor": "AdaBoost_Regressor",
        }
        chosen_diag = st.selectbox("Diagnostic Plots for Regression Model", options=list(pred_col_map.keys()))
        col_diag = pred_col_map[chosen_diag]
        d1, d2, d3 = st.columns(3)
        fig_res_scatter, fig_res_hist = plot_residuals_plotly(reg_preds, col_diag, chosen_diag)
        with d1:
            st.plotly_chart(plot_actual_vs_predicted(reg_preds, col_diag, chosen_diag), width="stretch")
        with d2:
            st.plotly_chart(fig_res_scatter, width="stretch")
        with d3:
            st.plotly_chart(fig_res_hist, width="stretch")

    with tab_clf:
        c1, c2 = st.columns([1.2, 1])
        with c1:
            fig_clf_bar = px.bar(
                clf_results.sort_values(by="F1_Score", ascending=True),
                x="F1_Score",
                y="Model",
                orientation="h",
                color="ROC_AUC",
                color_continuous_scale="Blues",
                text="F1_Score",
                title="Classification F1 Score & ROC-AUC",
            )
            fig_clf_bar.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig_clf_bar.update_xaxes(range=[0, 0.85])
            fig_clf_bar.update_layout(template="plotly_white", height=390, margin=dict(l=20, r=20, t=48, b=20))
            st.plotly_chart(fig_clf_bar, width="stretch")
        with c2:
            cm_choice = st.selectbox("Inspect Confusion Matrix", options=list(all_cms.keys()))
            st.plotly_chart(plot_confusion_matrix_plotly(all_cms[cm_choice], cm_choice), width="stretch")

        fig_tt_clf = px.bar(
            clf_results.melt(id_vars="Model", value_vars=["Train_Accuracy", "Accuracy"], var_name="Split", value_name="Acc"),
            x="Acc",
            y="Model",
            color="Split",
            barmode="group",
            orientation="h",
            title="Train vs. Test Accuracy (Overfitting Diagnostics)",
        )
        fig_tt_clf.update_layout(template="plotly_white", height=360, margin=dict(l=20, r=20, t=48, b=20))
        st.plotly_chart(fig_tt_clf, width="stretch")
        st.dataframe(clf_results, width="stretch", hide_index=True)

    with tab_ens:
        e1, e2 = st.columns(2)
        with e1:
            fig_bv = go.Figure()
            fig_bv.add_trace(
                go.Scatter(x=bv_df["max_depth"], y=bv_df["train_clf_error"], mode="lines+markers", name="Train Error", line=dict(color="#2563EB"))
            )
            fig_bv.add_trace(
                go.Scatter(x=bv_df["max_depth"], y=bv_df["test_clf_error"], mode="lines+markers", name="Test Error", line=dict(color="#EF4444"))
            )
            fig_bv.update_layout(
                template="plotly_white",
                height=360,
                title="Bias-Variance Trade-off (Decision Tree Depth — Classification)",
                xaxis_title="max_depth",
                yaxis_title="Error (1 - Accuracy)",
                margin=dict(l=20, r=20, t=48, b=20),
            )
            st.plotly_chart(fig_bv, width="stretch")
        with e2:
            fig_bv_reg = go.Figure()
            fig_bv_reg.add_trace(
                go.Scatter(x=bv_df["max_depth"], y=bv_df["train_rmse"], mode="lines+markers", name="Train RMSE", line=dict(color="#0EA5E9"))
            )
            fig_bv_reg.add_trace(
                go.Scatter(x=bv_df["max_depth"], y=bv_df["test_rmse"], mode="lines+markers", name="Test RMSE", line=dict(color="#F59E0B"))
            )
            fig_bv_reg.update_layout(
                template="plotly_white",
                height=360,
                title="Bias-Variance Trade-off (Decision Tree Depth — Regression RMSE)",
                xaxis_title="max_depth",
                yaxis_title="RMSE",
                margin=dict(l=20, r=20, t=48, b=20),
            )
            st.plotly_chart(fig_bv_reg, width="stretch")

        e3, e4 = st.columns(2)
        with e3:
            ens_names = ["Decision Tree", "Bagging Classifier", "AdaBoost Classifier", "Gradient Boosting Classifier", "Random Forest Classifier"]
            ens_df = clf_results[clf_results["Model"].isin(ens_names)]
            fig_ens = px.bar(
                ens_df.melt(id_vars="Model", value_vars=["Accuracy", "F1_Score", "ROC_AUC"], var_name="Metric", value_name="Score"),
                x="Model",
                y="Score",
                color="Metric",
                barmode="group",
                title="Single Tree vs. Bagging, Boosting & Random Forest",
            )
            fig_ens.update_layout(template="plotly_white", height=360, margin=dict(l=20, r=20, t=48, b=20))
            st.plotly_chart(fig_ens, width="stretch")
        with e4:
            fig_loss = px.line(
                loss_df,
                x="epoch",
                y=["mlp_regressor_loss", "mlp_classifier_loss"],
                title="MLP Neural Network Training Loss Convergence",
                labels={"epoch": "Epoch", "value": "Loss", "variable": "Model"},
            )
            fig_loss.update_layout(template="plotly_white", height=360, margin=dict(l=20, r=20, t=48, b=20))
            st.plotly_chart(fig_loss, width="stretch")

        top_fi = fi_df.head(15).sort_values(by="rf_regressor_importance", ascending=True)
        fig_fi = px.bar(
            top_fi,
            x="rf_regressor_importance",
            y="feature",
            orientation="h",
            color="rf_regressor_importance",
            color_continuous_scale="Blues",
            title="Top 15 Feature Importances (Random Forest Regressor)",
            labels={"rf_regressor_importance": "Importance", "feature": "Feature"},
        )
        fig_fi.update_layout(template="plotly_white", height=400, margin=dict(l=20, r=20, t=48, b=20))
        st.plotly_chart(fig_fi, width="stretch")
