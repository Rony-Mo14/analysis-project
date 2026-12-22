"""Page 7: Statistical Analysis & Hypothesis Testing."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

import utils

df = utils.require_dataset()

utils.render_page_header(
    "📐 Statistical Analysis",
    "Formal hypothesis testing (Welch's t-tests and Chi-Square independence tests) validating campaign drivers at α = 0.05.",
)

# Auto-detect saved statistical outputs, otherwise compute directly on the cleaned dataset
stats_file = utils.find_statistics_artifact()
if stats_file is not None:
    st.info(f"Loaded pre-computed statistical outputs from `{stats_file.name}`.")
    try:
        if stats_file.suffix.lower() == ".csv":
            results_df = pd.read_csv(stats_file)
        else:
            results_df = pd.DataFrame(json.loads(stats_file.read_text(encoding="utf-8")))
    except Exception:
        st.warning("Could not parse the detected statistical file; running live statistical tests instead.")
        results_df = utils.run_statistical_tests(df)
else:
    results_df = utils.run_statistical_tests(df)

# Summary KPIs
total_tests = len(results_df)
sig_tests = int((results_df["P-value"] < 0.05).sum()) if "P-value" in results_df.columns else 0

k1, k2, k3 = st.columns(3, gap="medium")
with k1:
    utils.render_kpi_card("Tests Executed", f"{total_tests}", "Numerical & categorical hypotheses")
with k2:
    utils.render_kpi_card("Statistically Significant", f"{sig_tests}", "p-value < 0.05 (Reject H₀)", accent=True)
with k3:
    utils.render_kpi_card("Significance Level (α)", "0.05", "95% confidence threshold")

# Filter by test type
st.markdown('<div class="section-title">📋 Hypothesis Test Results</div>', unsafe_allow_html=True)

test_types = ["All Tests"] + sorted(results_df["Test Used"].unique().tolist()) if "Test Used" in results_df.columns else ["All Tests"]
selected_test = st.selectbox("Filter by statistical test", options=test_types)

filtered = results_df if selected_test == "All Tests" else results_df[results_df["Test Used"] == selected_test]

display_df = filtered.copy()
if "P-value" in display_df.columns:
    display_df["P-value (Formatted)"] = display_df["P-value"].map(
        lambda p: "< 0.0001" if p < 0.0001 else f"{p:.4f}"
    )

cols_to_show = [
    c
    for c in ["Hypothesis", "Test Used", "Statistic", "P-value (Formatted)", "Decision", "Interpretation"]
    if c in display_df.columns
]
st.dataframe(display_df[cols_to_show], use_container_width=True, hide_index=True, height=450)

# Visual summary of significance (-log10 p-value)
if "P-value" in filtered.columns and "Feature" in filtered.columns:
    st.markdown('<div class="section-title">📊 Statistical Evidence Strength</div>', unsafe_allow_html=True)
    plot_df = filtered.copy()
    plot_df["Significance (-log10 p)"] = plot_df["P-value"].clip(lower=1e-300).apply(lambda p: -float(pd.np.log10(p)) if hasattr(pd, "np") else -float(__import__("numpy").log10(p)))
    plot_df["Significance (-log10 p)"] = plot_df["Significance (-log10 p)"].clip(upper=50).round(2)
    plot_df = plot_df.sort_values("Significance (-log10 p)", ascending=True)

    fig_sig = px.bar(
        plot_df,
        x="Significance (-log10 p)",
        y="Feature",
        color="Test Used",
        orientation="h",
        color_discrete_map={
            "Welch's t-test": utils.PRIMARY_COLOR,
            "Chi-Square Test": utils.ACCENT_COLOR,
        },
        title="Evidence Strength Against Null Hypothesis (capped at 50; threshold α=0.05 ≈ 1.30)",
    )
    fig_sig.add_vline(x=1.301, line_dash="dash", line_color=utils.DANGER_COLOR, annotation_text="α = 0.05")
    utils.style_plotly_figure(fig_sig, height=430)
    st.plotly_chart(fig_sig, use_container_width=True, config=utils.PLOTLY_CONFIG)
