"""Interactive Streamlit Dashboard for Restaurant Rating Prediction.

Covers all 7 required pages:
1. Project Overview
2. Exploratory Data Analysis
3. Regression Prediction
4. Classification Prediction
5. Restaurant Clustering & PCA
6. Association Rule Mining
7. Model Comparison & Ensemble Learning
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
    inject_custom_css,
    load_csv_output,
    load_json_output,
    load_predictor,
    plot_actual_vs_predicted,
    plot_confusion_matrix_plotly,
    render_kpi_card,
    render_page_banner,
    render_restaurant_input_form,
)
from src.config import OUTPUTS_DIR
from src.data_preprocessing import prepare_single_input
from src.eda import (
    plot_correlation_heatmap_plotly,
    plot_missing_values_plotly,
    plot_rating_counts_plotly,
    plot_rating_histogram_plotly,
    plot_scatter_feature_vs_rating_plotly,
    plot_top_group_bar_plotly,
)

st.set_page_config(
    page_title="Restaurant Rating Prediction | ML Dashboard",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

st.markdown(
    """
    <div class="main-header">
        <h1>🍽️ Restaurant Rating Prediction Using Machine Learning</h1>
        <p>Predictive Analytics & Machine Learning Dashboard | Zomato Bangalore Dataset</p>
    </div>
    """,
    unsafe_allow_html=True,
)

PAGES = [
    "1. Project Overview",
    "2. Exploratory Data Analysis",
    "3. Regression Prediction",
    "4. Classification Prediction",
    "5. Restaurant Clustering",
    "6. Association Rule Mining",
    "7. Model Comparison",
]

with st.sidebar:
    st.header("Navigation")
    selected_page = st.radio("Select Dashboard Page", PAGES, label_visibility="collapsed")
    st.divider()
    st.markdown("**Rating Category Thresholds**")
    st.markdown(
        """
        - 🔴 **Low Rated:** `< 3.5`
        - 🟠 **Average Rated:** `3.5 – 3.9`
        - 🟢 **Highly Rated:** `>= 4.0`
        """
    )
    st.divider()
    st.caption("Models are pre-trained and loaded via Joblib (`models/*.pkl`).")


# Load shared cached outputs
df = load_csv_output("cleaned_restaurants.csv")
missing_df = load_csv_output("missing_values_report.csv")
inspection_summary = load_json_output("data_inspection_summary.json")
predictor = load_predictor()


# ===========================================================================
# PAGE 1: PROJECT OVERVIEW
# ===========================================================================
if selected_page == PAGES[0]:
    render_page_banner(
        "Project Overview & Workflow",
        "End-to-end Predictive Analytics and Machine Learning pipeline for restaurant rating analysis.",
        "Predictive Analytics & Machine Learning",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Rated Restaurants (Unique)", f"{len(df):,}")
    with c2:
        render_kpi_card("Average Rating", f"{df['rating'].mean():.2f} / 5.0")
    with c3:
        render_kpi_card("Unique Primary Cuisines", f"{df['primary_cuisine'].nunique()}")
    with c4:
        render_kpi_card("Avg Cost for Two", f"₹{df['approx_cost'].mean():.0f}")

    left, right = st.columns([1.25, 1])
    with left:
        st.plotly_chart(plot_rating_histogram_plotly(df), use_container_width=True)
    with right:
        st.markdown("#### Dataset & Leakage-Free Preprocessing Summary")
        st.write(
            f"""
            - **Raw Dataset:** `{inspection_summary['raw_rows']:,}` listings × `{inspection_summary['raw_columns']}` columns (Zomato Bangalore).
            - **Deduplication:** Removed `{inspection_summary['duplicates_removed_name_address']:,}` repeated restaurant listings across category pages (`name + address`), leaving `{inspection_summary['unique_restaurants_total']:,}` unique restaurants and **`{len(df):,}`** rated restaurants.
            - **Leakage Prevention:** Excluded `reviews_list` (contains `'Rated X.X'` text), `url`, `phone`, `address`, and `dish_liked` (`54.29%` missing).
            - **Train / Test Split:** Stratified `80/20` split (`{inspection_summary['train_samples']:,}` train / `{inspection_summary['test_samples']:,}` test, `random_state=42`) yielding `{inspection_summary['encoded_feature_count']}` encoded features.
            """
        )

        cat_counts = (
            df["rating_category"]
            .value_counts()
            .reindex(["Low Rated", "Average Rated", "Highly Rated"])
            .reset_index()
        )
        cat_counts.columns = ["Category", "Restaurants"]
        st.dataframe(cat_counts, use_container_width=True, hide_index=True)

    st.markdown("#### End-to-End Machine Learning Workflow")
    workflow_df = pd.DataFrame(
        [
            {"Stage": "1. Data Preparation", "Techniques": "Missing value imputation, IQR outlier analysis, (name+address) deduplication, One-Hot Encoding, StandardScaler"},
            {"Stage": "2. Exploratory Analysis", "Techniques": "Rating distributions, cost/vote scatter plots, cuisine & city breakdowns, Pearson correlation heatmap"},
            {"Stage": "3. Regression", "Techniques": "Simple Linear, Multiple Linear, Polynomial (Deg 2), OLS diagnostics; MAE, MSE, RMSE, R²"},
            {"Stage": "4. Classification", "Techniques": "KNN, Naive Bayes, Decision Tree, SVM; Accuracy, Precision, Recall, F1, Log Loss, ROC-AUC, Confusion Matrix"},
            {"Stage": "5. Clustering & Rules", "Techniques": "K-Means (random init + Elbow), Hierarchical (Single/Complete/Average/Centroid), Apriori Market Basket Analysis"},
            {"Stage": "6. PCA & Neural Nets", "Techniques": "PCA dimensionality reduction & 2D visualization, Feedforward MLP Regressor & MLP Classifier"},
            {"Stage": "7. Model Performance", "Techniques": "Bias-Variance trade-off curve, Bagging, Boosting (AdaBoost/Gradient Boosting), Random Forest"},
        ]
    )
    st.dataframe(workflow_df, use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 2: EXPLORATORY DATA ANALYSIS
# ===========================================================================
elif selected_page == PAGES[1]:
    render_page_banner(
        "Exploratory Data Analysis",
        "Visual exploration of ratings, cost, votes, cuisines, Bangalore zones, correlations, and raw missingness.",
        "Exploratory Data Analysis & Correlation Analysis",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Rating Distributions", "Cost & Votes vs Rating", "Cuisines & Cities", "Correlations & Missingness"]
    )

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plot_rating_histogram_plotly(df), use_container_width=True)
        with col2:
            st.plotly_chart(plot_rating_counts_plotly(df), use_container_width=True)

        box_df = df.melt(
            id_vars="rating",
            value_vars=["online_order", "book_table"],
            var_name="Service",
            value_name="Available",
        )
        fig_box = px.box(
            box_df,
            x="Service",
            y="rating",
            color="Available",
            title="Impact of Online Delivery & Table Booking on Aggregate Rating",
            labels={"rating": "Aggregate Rating"},
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                plot_scatter_feature_vs_rating_plotly(
                    df,
                    "approx_cost",
                    "Approximate Cost for Two vs. Aggregate Rating",
                    "Cost for Two (INR)",
                ),
                use_container_width=True,
            )
        with col2:
            use_log = st.checkbox("Use log scale for Votes axis", value=True)
            st.plotly_chart(
                plot_scatter_feature_vs_rating_plotly(
                    df,
                    "votes",
                    "Number of Votes vs. Aggregate Rating",
                    "Votes",
                    log_x=use_log,
                ),
                use_container_width=True,
            )

    with tab3:
        top_n = st.slider("Number of Top Cuisines / Cities to Display", min_value=5, max_value=25, value=12)
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                plot_top_group_bar_plotly(
                    df,
                    "primary_cuisine",
                    top_n,
                    f"Top {top_n} Primary Cuisines (Count & Average Rating)",
                    "Primary Cuisine",
                ),
                use_container_width=True,
            )
        with col2:
            st.plotly_chart(
                plot_top_group_bar_plotly(
                    df,
                    "city",
                    top_n,
                    f"Top {top_n} Bangalore City Zones (Count & Average Rating)",
                    "City Zone",
                ),
                use_container_width=True,
            )

    with tab4:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plot_correlation_heatmap_plotly(df), use_container_width=True)
        with col2:
            st.plotly_chart(plot_missing_values_plotly(missing_df), use_container_width=True)


# ===========================================================================
# PAGE 3: REGRESSION PREDICTION
# ===========================================================================
elif selected_page == PAGES[2]:
    render_page_banner(
        "Numerical Rating Prediction (Regression)",
        "Predict exact restaurant ratings and compare Simple, Multiple, Polynomial, MLP, and Ensemble regressors.",
        "Supervised Learning – Regression",
    )

    reg_results = load_csv_output("all_regression_results.csv")
    reg_preds = load_csv_output("regression_predictions.csv")
    ols_coef = load_csv_output("ols_coefficients.csv")
    ols_stats = load_json_output("ols_summary.json")

    submitted, payload, chosen_reg_model = render_restaurant_input_form(
        df=df,
        form_key="reg_form",
        model_options=predictor.get_regression_model_names(),
        default_model=predictor.best_regression_name,
        model_label="Regression Model",
    )

    if submitted:
        input_df = prepare_single_input(**payload)
        res = predictor.predict_regression(input_df, model_name=chosen_reg_model)
        clf_res = predictor.predict_classification(input_df)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Predicted Rating", f"★ {res['predicted_rating']:.2f} / 5.0")
        with m2:
            render_kpi_card("Predicted Category", clf_res["predicted_category"])
        with m3:
            render_kpi_card("Test R² (Model)", f"{res['metrics']['R2']:.4f}")
        with m4:
            render_kpi_card("Test RMSE / MAE", f"{res['metrics']['RMSE']:.3f} / {res['metrics']['MAE']:.3f}")

        st.info(
            f"**Model Used:** `{res['model_used']}` | Derived Threshold Category from Numerical Rating: **{res['derived_category']}**"
        )

    st.divider()
    col1, col2 = st.columns([1.1, 1])
    with col1:
        pred_col_map = {
            "Simple Linear Regression (log_votes)": "Simple_Linear_Regression",
            "Multiple Linear Regression": "Multiple_Linear_Regression",
            "Polynomial Regression (Degree 2)": "Polynomial_Regression",
            "MLP Regressor (64, 32)": "MLP_Regressor",
            "Bagging Regressor": "Bagging_Regressor",
            "AdaBoost Regressor": "AdaBoost_Regressor",
            "Gradient Boosting Regressor": "Gradient_Boosting_Regressor",
            "Random Forest Regressor": "Random_Forest_Regressor",
        }
        plot_model = st.selectbox(
            "Inspect Test-Set Actual vs. Predicted Plot for:",
            options=list(pred_col_map.keys()),
            index=list(pred_col_map.keys()).index(predictor.best_regression_name)
            if predictor.best_regression_name in pred_col_map
            else 0,
        )
        st.plotly_chart(
            plot_actual_vs_predicted(reg_preds, pred_col_map[plot_model], plot_model),
            use_container_width=True,
        )
    with col2:
        melted_reg = reg_results.melt(
            id_vars="Model",
            value_vars=["MAE", "MSE", "RMSE", "R2"],
            var_name="Metric",
            value_name="Value",
        )
        fig_reg_bar = px.bar(
            melted_reg,
            x="Value",
            y="Model",
            color="Metric",
            barmode="group",
            orientation="h",
            title="Regression Model Metrics Comparison (MAE, MSE, RMSE, R²)",
        )
        st.plotly_chart(fig_reg_bar, use_container_width=True)

    with st.expander("View Full Regression Table & OLS Statistical Summary"):
        st.dataframe(reg_results, use_container_width=True, hide_index=True)
        st.markdown(
            f"**OLS Diagnostics (Numeric Predictors, n={ols_stats['n_observations']:,}):** "
            f"R² = `{ols_stats['r_squared']}`, Adjusted R² = `{ols_stats['adj_r_squared']}`, "
            f"F-stat = `{ols_stats['f_statistic']}` (`p = {ols_stats['f_pvalue']:.2e}`), AIC = `{ols_stats['aic']}`"
        )
        st.dataframe(ols_coef, use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 4: CLASSIFICATION PREDICTION
# ===========================================================================
elif selected_page == PAGES[3]:
    render_page_banner(
        "Rating Category Classification",
        "Classify restaurants into Low Rated (< 3.5), Average Rated (3.5–3.9), or Highly Rated (>= 4.0).",
        "Supervised Learning – Classification",
    )

    clf_results = load_csv_output("all_classification_results.csv")
    all_cms = load_json_output("all_confusion_matrices.json")["matrices"]

    submitted, payload, chosen_clf_model = render_restaurant_input_form(
        df=df,
        form_key="clf_form",
        model_options=predictor.get_classification_model_names(),
        default_model=predictor.best_classification_name,
        model_label="Classification Model",
    )

    if submitted:
        input_df = prepare_single_input(**payload)
        clf_res = predictor.predict_classification(input_df, model_name=chosen_clf_model)
        reg_res = predictor.predict_regression(input_df)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Predicted Category", clf_res["predicted_category"])
        with m2:
            render_kpi_card("Estimated Rating", f"★ {reg_res['predicted_rating']:.2f}")
        with m3:
            render_kpi_card("Test Accuracy", f"{clf_res['metrics']['Accuracy']:.4f}")
        with m4:
            render_kpi_card("Test F1 / ROC-AUC", f"{clf_res['metrics']['F1_Score']:.3f} / {clf_res['metrics']['ROC_AUC']:.3f}")

        if clf_res["probabilities_pct"]:
            prob_df = pd.DataFrame(
                {
                    "Category": list(clf_res["probabilities_pct"].keys()),
                    "Confidence (%)": list(clf_res["probabilities_pct"].values()),
                }
            )
            fig_prob = px.bar(
                prob_df,
                x="Category",
                y="Confidence (%)",
                color="Category",
                text="Confidence (%)",
                title=f"Prediction Confidence by Class ({clf_res['model_used']})",
                color_discrete_map={
                    "Low Rated": "#E74C3C",
                    "Average Rated": "#F39C12",
                    "Highly Rated": "#27AE60",
                },
            )
            fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_prob.update_yaxes(range=[0, 108])
            st.plotly_chart(fig_prob, use_container_width=True)

    st.divider()
    col1, col2 = st.columns([1, 1.2])
    with col1:
        cm_model = st.selectbox(
            "Select Classifier for Confusion Matrix:",
            options=list(all_cms.keys()),
            index=list(all_cms.keys()).index(predictor.best_classification_name)
            if predictor.best_classification_name in all_cms
            else 0,
        )
        st.plotly_chart(
            plot_confusion_matrix_plotly(all_cms[cm_model], cm_model),
            use_container_width=True,
        )
    with col2:
        melted_clf = clf_results.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_clf_comp = px.bar(
            melted_clf,
            x="Score",
            y="Model",
            color="Metric",
            barmode="group",
            orientation="h",
            title="Classification Performance Comparison (Test Set)",
        )
        fig_clf_comp.update_xaxes(range=[0, 1.0])
        st.plotly_chart(fig_clf_comp, use_container_width=True)

    st.dataframe(clf_results, use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 5: RESTAURANT CLUSTERING & PCA
# ===========================================================================
elif selected_page == PAGES[4]:
    render_page_banner(
        "Restaurant Clustering & Dimensionality Reduction (PCA)",
        "K-Means (random initialization + Elbow Method), Hierarchical Agglomerative Clustering (Single/Complete/Average/Centroid), and 2D PCA visualizations.",
        "Unsupervised Learning – Clustering & PCA",
    )

    elbow_df = load_csv_output("elbow_curve.csv")
    profiles_df = load_csv_output("cluster_profiles.csv")
    clustered_pca = load_csv_output("clustered_restaurants_pca.csv")
    linkage_df = load_csv_output("hierarchical_linkage_comparison.csv")
    pca_var_df = load_csv_output("pca_explained_variance.csv")
    pca_2d_df = load_csv_output("pca_2d_projection.csv")

    col1, col2 = st.columns(2)
    with col1:
        fig_elbow = px.line(
            elbow_df,
            x="k",
            y="inertia_wcss",
            markers=True,
            title="Elbow Method for Optimal K (K-Means, init='random')",
            labels={"k": "Number of Clusters (K)", "inertia_wcss": "Within-Cluster Sum of Squares (Inertia)"},
        )
        fig_elbow.add_vline(x=4, line_dash="dash", line_color="#E74C3C", annotation_text="Selected K=4")
        st.plotly_chart(fig_elbow, use_container_width=True)
    with col2:
        sample_cluster = clustered_pca.sample(n=min(3000, len(clustered_pca)), random_state=42)
        fig_pca_cluster = px.scatter(
            sample_cluster,
            x="PC1",
            y="PC2",
            color="cluster_label",
            opacity=0.65,
            hover_data=["name", "city", "primary_cuisine", "approx_cost", "votes", "rating"],
            title="2D PCA Visualization of K-Means Restaurant Clusters",
            labels={"cluster_label": "Business Cluster"},
        )
        st.plotly_chart(fig_pca_cluster, use_container_width=True)

    st.markdown("#### Business Cluster Profiles & Interpretation")
    st.dataframe(profiles_df, use_container_width=True, hide_index=True)

    st.divider()
    col3, col4 = st.columns([1, 1.3])
    with col3:
        st.markdown("#### Hierarchical Linkage Comparison")
        st.dataframe(linkage_df, use_container_width=True, hide_index=True)
        st.caption(
            "Average and Centroid linkage achieved the highest cophenetic correlation (~0.836), preserving pairwise distances best."
        )
    with col4:
        dendro_path = OUTPUTS_DIR / "figures" / "06_hierarchical_dendrogram.png"
        if dendro_path.exists():
            st.image(str(dendro_path), caption="Truncated Hierarchical Clustering Dendrogram", use_container_width=True)

    st.divider()
    st.markdown("#### High-Dimensional Restaurant PCA (95 Encoded Features)")
    col5, col6 = st.columns(2)
    with col5:
        fig_scree = px.line(
            pca_var_df.head(50),
            x="component",
            y="cumulative_variance_ratio",
            markers=True,
            title="PCA Cumulative Explained Variance (First 50 Components)",
            labels={"component": "Principal Component", "cumulative_variance_ratio": "Cumulative Variance Ratio"},
        )
        fig_scree.add_hline(y=0.90, line_dash="dash", line_color="#27AE60", annotation_text="90% Variance (29 PCs)")
        st.plotly_chart(fig_scree, use_container_width=True)
    with col6:
        fig_pca_2d = px.scatter(
            pca_2d_df,
            x="PC1",
            y="PC2",
            color="rating_category",
            opacity=0.6,
            color_discrete_map={
                "Low Rated": "#E74C3C",
                "Average Rated": "#F39C12",
                "Highly Rated": "#27AE60",
            },
            hover_data=["city", "primary_cuisine", "approx_cost", "votes", "rating"],
            title="2D PCA Projection of Test Restaurants by Rating Category",
        )
        st.plotly_chart(fig_pca_2d, use_container_width=True)


# ===========================================================================
# PAGE 6: ASSOCIATION RULE MINING
# ===========================================================================
elif selected_page == PAGES[5]:
    render_page_banner(
        "Association Rule Mining & Market Basket Analysis",
        "Discover frequent cuisine combinations and cross-attribute restaurant patterns using Apriori (Support, Confidence, Lift).",
        "Pattern Mining – Association Rules",
    )

    rules_df = load_csv_output("association_rules.csv")
    cuisine_combos = load_csv_output("cuisine_combinations.csv")
    cuisine_rules = load_csv_output("cuisine_association_rules.csv")

    f1, f2, f3 = st.columns(3)
    with f1:
        min_sup = st.slider("Minimum Support", min_value=0.04, max_value=0.30, value=0.04, step=0.01)
    with f2:
        min_conf = st.slider("Minimum Confidence", min_value=0.45, max_value=0.95, value=0.50, step=0.05)
    with f3:
        min_lift = st.slider("Minimum Lift", min_value=1.15, max_value=8.0, value=1.50, step=0.25)

    filtered_rules = rules_df[
        (rules_df["support"] >= min_sup)
        & (rules_df["confidence"] >= min_conf)
        & (rules_df["lift"] >= min_lift)
    ]

    col1, col2 = st.columns(2)
    with col1:
        top_combos = cuisine_combos.head(12).sort_values(by="support", ascending=True)
        fig_combos = px.bar(
            top_combos,
            x="support",
            y="itemsets_str",
            orientation="h",
            color="support",
            color_continuous_scale="Viridis",
            title="Top Frequently Occurring Multi-Cuisine Combinations",
            labels={"support": "Support (Proportion of Multi-Cuisine Restaurants)", "itemsets_str": "Cuisine Combination"},
        )
        st.plotly_chart(fig_combos, use_container_width=True)
    with col2:
        if not filtered_rules.empty:
            fig_rules = px.scatter(
                filtered_rules,
                x="support",
                y="confidence",
                size="lift",
                color="lift",
                color_continuous_scale="Turbo",
                hover_data=["antecedents", "consequents"],
                title=f"Association Rules: Support vs. Confidence (Sized by Lift, n={len(filtered_rules)})",
            )
            st.plotly_chart(fig_rules, use_container_width=True)
        else:
            st.warning("No rules match the current filter thresholds. Try lowering Support, Confidence, or Lift.")

    st.markdown("#### Discovered Cross-Attribute Association Rules")
    st.dataframe(filtered_rules.head(30), use_container_width=True, hide_index=True)

    with st.expander("View Pure Multi-Cuisine Association Rules (e.g., Chinese -> North Indian)"):
        st.dataframe(cuisine_rules.head(20), use_container_width=True, hide_index=True)

    st.info(
        "**Key Discovered Patterns:**\n"
        "- **Cuisine Pairing:** `Chinese + North Indian` appears in `33.7%` of multi-cuisine restaurants, followed by `North Indian + South Indian` (`14.2%`) and `Biryani + North Indian` (`11.8%`).\n"
        "- **Premium High-Rating Pattern:** `Table Booking: Yes` strongly associates with `Price: Premium (>700)` and `Highly Rated` (`Lift = 6.71`, `Confidence = 66.4%`).\n"
        "- **Format Alignment:** `Type: Cafe` predicts `Cuisine: Cafe` (`Lift = 13.99`, `Confidence = 99.5%`) and `Type: Dessert Parlor` predicts `Cuisine: Desserts` (`Lift = 7.80`, `Confidence = 81.7%`)."
    )


# ===========================================================================
# PAGE 7: MODEL COMPARISON & ENSEMBLE LEARNING
# ===========================================================================
elif selected_page == PAGES[6]:
    render_page_banner(
        "Comprehensive Model Comparison & Ensemble Analysis",
        "Side-by-side comparison of all Regression & Classification models, Bias-Variance Trade-off, Bagging, Boosting, Random Forest, and MLP convergence.",
        "Model Performance & Ensemble Learning",
    )

    reg_results = load_csv_output("all_regression_results.csv").drop(columns=["Task"])
    clf_results = load_csv_output("all_classification_results.csv").drop(columns=["Task"])
    bv_df = load_csv_output("bias_variance_tradeoff.csv")
    fi_df = load_csv_output("feature_importances.csv")
    loss_df = load_csv_output("mlp_loss_curves.csv")

    b1, b2, b3, b4 = st.columns(4)
    best_reg = reg_results.iloc[0]
    best_clf = clf_results.iloc[0]
    with b1:
        render_kpi_card("Best Regression Model", best_reg["Model"].replace(" Regressor", ""))
    with b2:
        render_kpi_card("Best Reg RMSE / R²", f"{best_reg['RMSE']:.4f} / {best_reg['R2']:.4f}")
    with b3:
        render_kpi_card("Best Classification Model", best_clf["Model"].replace(" Classifier", ""))
    with b4:
        render_kpi_card("Best Clf F1 / ROC-AUC", f"{best_clf['F1_Score']:.4f} / {best_clf['ROC_AUC']:.4f}")

    tab_comp, tab_bv, tab_imp = st.tabs(
        ["All Model Tables & Charts", "Bias-Variance & MLP Convergence", "Ensemble & Feature Importance"]
    )

    with tab_comp:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### All Regression Models (Ranked by RMSE)")
            fig_r2 = px.bar(
                reg_results.sort_values(by="R2", ascending=True),
                x="R2",
                y="Model",
                orientation="h",
                color="RMSE",
                color_continuous_scale="Teal_r",
                text="R2",
                title="Regression R² Comparison",
            )
            fig_r2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            st.plotly_chart(fig_r2, use_container_width=True)
            st.dataframe(reg_results, use_container_width=True, hide_index=True)

        with c2:
            st.markdown("#### All Classification Models (Ranked by F1 Score)")
            fig_f1 = px.bar(
                clf_results.sort_values(by="F1_Score", ascending=True),
                x="F1_Score",
                y="Model",
                orientation="h",
                color="ROC_AUC",
                color_continuous_scale="Blues",
                text="F1_Score",
                title="Classification F1-Score Comparison",
            )
            fig_f1.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            st.plotly_chart(fig_f1, use_container_width=True)
            st.dataframe(clf_results, use_container_width=True, hide_index=True)

    with tab_bv:
        c1, c2 = st.columns(2)
        with c1:
            fig_bv = go.Figure()
            fig_bv.add_trace(
                go.Scatter(
                    x=bv_df["max_depth"],
                    y=bv_df["train_clf_error"],
                    mode="lines+markers",
                    name="Train Error (Bias Indicator)",
                    line=dict(color="#2980B9"),
                )
            )
            fig_bv.add_trace(
                go.Scatter(
                    x=bv_df["max_depth"],
                    y=bv_df["test_clf_error"],
                    mode="lines+markers",
                    name="Test Error (Generalization Error)",
                    line=dict(color="#E74C3C"),
                )
            )
            fig_bv.update_layout(
                title="Empirical Bias-Variance Trade-off (Decision Tree Depth)",
                xaxis_title="Decision Tree max_depth",
                yaxis_title="Classification Error (1 - Accuracy)",
            )
            st.plotly_chart(fig_bv, use_container_width=True)
        with c2:
            fig_loss = px.line(
                loss_df,
                x="epoch",
                y=["mlp_regressor_loss", "mlp_classifier_loss"],
                title="Feedforward MLP Training Loss Curves",
                labels={"epoch": "Epoch", "value": "Training Loss", "variable": "Model"},
            )
            st.plotly_chart(fig_loss, use_container_width=True)

        st.markdown(
            """
            **Bias-Variance & Ensemble Interpretation:**
            - **High Bias (Underfitting):** Shallow trees (`max_depth = 2–4`) and `Simple Linear Regression` (`R² = 0.3406`) cannot capture multi-feature interactions, leaving high train and test error.
            - **High Variance (Overfitting):** Deep unconstrained trees (`max_depth = Unlimited`) and `KNN (distance)` (`Train Acc = 0.9996`, `Test Acc = 0.6283`) memorize training noise.
            - **Bagging & Random Forest:** Bootstrap aggregation (`Bagging`) and random feature subsampling (`Random Forest`) average decorrelated trees to reduce variance sharply (`Random Forest Acc = 0.6772`, `RMSE = 0.3252`).
            - **Boosting:** Sequential error correction (`Gradient Boosting`) reduces both bias and variance, achieving top overall performance (`Reg R² = 0.4497 / RMSE = 0.3220`, `Clf F1 = 0.6713 / ROC-AUC = 0.8194`).
            """
        )

    with tab_imp:
        top_fi = fi_df.head(15).sort_values(by="rf_regressor_importance", ascending=True)
        fig_fi = px.bar(
            top_fi,
            x="rf_regressor_importance",
            y="feature",
            orientation="h",
            title="Top 15 Feature Importances (Random Forest Regressor)",
            labels={"rf_regressor_importance": "Importance Score", "feature": "Feature"},
        )
        st.plotly_chart(fig_fi, use_container_width=True)
