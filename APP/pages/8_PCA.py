"""Page 8: Principal Component Analysis (PCA)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import utils

utils.render_page_header(
    "🧬 Principal Component Analysis (PCA)",
    "Dimensionality reduction, explained variance ratios, and principal component projections.",
)

pca_artifacts = utils.find_pca_artifacts()

if not pca_artifacts:
    st.markdown(
        """
        <div class="info-card" style="text-align:center; padding: 3rem 2rem; border-top: 4px solid #0F4C81;">
            <div style="font-size: 2.6rem; margin-bottom: 0.75rem;">🧬</div>
            <h3 style="font-size: 1.35rem; margin-bottom: 0.6rem;">PCA results will appear after implementation.</h3>
            <p style="max-width: 620px; margin: 0 auto;">
                No PCA output artifacts were detected in the project directory yet. Once the PCA phase is completed
                and its outputs (e.g. <code>pca_explained_variance.csv</code>, <code>pca_scores.csv</code>,
                <code>pca_loadings.csv</code>) are saved under <code>DATA/</code> or <code>PCA/</code>,
                this page will automatically render the Explained Variance plot, 2D Scatter Plot,
                Principal Component loadings, and automated interpretation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# Render PCA results when artifacts are present
if "variance" in pca_artifacts:
    var_df = pd.read_csv(pca_artifacts["variance"])
    st.markdown('<div class="section-title">📈 Explained Variance</div>', unsafe_allow_html=True)
    x_col = var_df.columns[0]
    y_col = var_df.columns[1]
    fig_var = px.bar(
        var_df,
        x=x_col,
        y=y_col,
        color_discrete_sequence=[utils.PRIMARY_COLOR],
        title="Explained Variance Ratio by Principal Component",
    )
    utils.style_plotly_figure(fig_var, height=390)
    st.plotly_chart(fig_var, use_container_width=True, config=utils.PLOTLY_CONFIG)

if "scores" in pca_artifacts:
    scores_df = pd.read_csv(pca_artifacts["scores"])
    st.markdown('<div class="section-title">🔵 Principal Component Scatter Plot</div>', unsafe_allow_html=True)
    num_cols = scores_df.select_dtypes(include="number").columns.tolist()
    if len(num_cols) >= 2:
        color_col = "response" if "response" in scores_df.columns else None
        fig_sc = px.scatter(
            scores_df,
            x=num_cols[0],
            y=num_cols[1],
            color=color_col,
            opacity=0.65,
            color_discrete_sequence=[utils.PRIMARY_COLOR, utils.ACCENT_COLOR],
            title=f"PCA Projection ({num_cols[0]} vs {num_cols[1]})",
        )
        utils.style_plotly_figure(fig_sc, height=440)
        st.plotly_chart(fig_sc, use_container_width=True, config=utils.PLOTLY_CONFIG)

if "loadings" in pca_artifacts:
    loadings_df = pd.read_csv(pca_artifacts["loadings"])
    st.markdown('<div class="section-title">📋 Principal Components Loadings</div>', unsafe_allow_html=True)
    st.dataframe(loadings_df, use_container_width=True)

st.markdown(
    """
    <div class="info-card">
        <h3>📝 PCA Interpretation</h3>
        <p>
            Principal Component Analysis compresses correlated banking and macroeconomic indicators into orthogonal
            components, isolating the primary axes of customer and campaign variance for downstream clustering and modeling.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
