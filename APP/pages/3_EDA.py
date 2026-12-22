"""Page 3: Interactive Exploratory Data Analysis (EDA)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import utils

df = utils.require_dataset()
target = utils.get_target_series(df)
df_eda = df.assign(ResponseLabel=target.map({0: "No", 1: "Yes"}))

utils.render_page_header(
    "📊 Exploratory Data Analysis (EDA)",
    "Interactively explore numerical distributions, outlier profiles, and categorical conversion rates.",
)

num_cols = utils.get_numeric_columns(df, exclude_binary=True)
cat_cols = [c for c in utils.get_categorical_columns(df) if c != "y"]

# Sidebar EDA Controls
with st.sidebar:
    st.markdown("### 🎛️ EDA Controls")
    selected_num = st.selectbox(
        "Numerical Feature",
        options=num_cols,
        index=num_cols.index("duration") if "duration" in num_cols else 0,
    )
    bins_count = st.slider("Histogram Bins", min_value=10, max_value=80, value=35, step=5)
    split_by_response = st.toggle("Split numerical plots by response", value=True)
    selected_cat = st.selectbox(
        "Categorical Feature",
        options=cat_cols,
        index=cat_cols.index("job") if "job" in cat_cols else 0,
    )

# ---------------------------------------------------------------------------
# Section 1: Numerical Feature Analysis
# ---------------------------------------------------------------------------
st.markdown(f'<div class="section-title">📈 Numerical Analysis — `{selected_num}`</div>', unsafe_allow_html=True)

series = df[selected_num].dropna()
mean_val = float(series.mean())
median_val = float(series.median())
mode_val = float(series.mode().iloc[0]) if not series.mode().empty else np.nan
std_val = float(series.std())
skew_val = float(series.skew())

s1, s2, s3, s4, s5 = st.columns(5, gap="medium")
with s1:
    utils.render_kpi_card("Mean", f"{mean_val:,.2f}", "Arithmetic average")
with s2:
    utils.render_kpi_card("Median", f"{median_val:,.2f}", "50th percentile")
with s3:
    utils.render_kpi_card("Mode", f"{mode_val:,.2f}", "Most frequent value")
with s4:
    utils.render_kpi_card("Std Dev", f"{std_val:,.2f}", "Spread / dispersion")
with s5:
    utils.render_kpi_card("Skewness", f"{skew_val:,.2f}", "Distribution symmetry", accent=abs(skew_val) < 0.5)

st.markdown("")
chart_col1, chart_col2 = st.columns(2, gap="large")

with chart_col1:
    fig_hist = px.histogram(
        df_eda,
        x=selected_num,
        nbins=bins_count,
        color="ResponseLabel" if split_by_response else None,
        barmode="overlay" if split_by_response else "relative",
        opacity=0.78 if split_by_response else 0.9,
        color_discrete_map={"No": utils.PRIMARY_COLOR, "Yes": utils.ACCENT_COLOR},
        title=f"Histogram of {selected_num}",
    )
    utils.style_plotly_figure(fig_hist, height=400)
    st.plotly_chart(fig_hist, use_container_width=True, config=utils.PLOTLY_CONFIG)

with chart_col2:
    fig_dist = px.violin(
        df_eda,
        y=selected_num,
        x="ResponseLabel" if split_by_response else None,
        color="ResponseLabel" if split_by_response else None,
        box=True,
        points=False,
        color_discrete_map={"No": utils.PRIMARY_COLOR, "Yes": utils.ACCENT_COLOR},
        title=f"Distribution Density of {selected_num}",
    )
    utils.style_plotly_figure(fig_dist, height=400)
    st.plotly_chart(fig_dist, use_container_width=True, config=utils.PLOTLY_CONFIG)

# Interactive Boxplot
fig_box = px.box(
    df_eda,
    x=selected_num,
    y="ResponseLabel" if split_by_response else None,
    color="ResponseLabel" if split_by_response else None,
    orientation="h",
    color_discrete_map={"No": utils.PRIMARY_COLOR, "Yes": utils.ACCENT_COLOR},
    title=f"Interactive Boxplot — {selected_num} (Outlier & Quartile Profile)",
)
utils.style_plotly_figure(fig_box, height=320)
st.plotly_chart(fig_box, use_container_width=True, config=utils.PLOTLY_CONFIG)

# Automatic Interpretation
q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
iqr = q3 - q1
n_outliers = int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())
skew_desc = (
    "right-skewed (positively skewed, with a long upper tail)"
    if skew_val > 0.5
    else "left-skewed (negatively skewed, with a long lower tail)"
    if skew_val < -0.5
    else "approximately symmetric"
)
yes_mean = float(df.loc[target == 1, selected_num].mean())
no_mean = float(df.loc[target == 0, selected_num].mean())

st.markdown(
    f"""
    <div class="info-card">
        <h3>📝 Automated Interpretation — <code>{selected_num}</code></h3>
        <p>
            • <strong>Distribution Shape:</strong> <code>{selected_num}</code> is <strong>{skew_desc}</strong> (skewness = <code>{skew_val:.2f}</code>), with an interquartile range (IQR) from <strong>{q1:,.2f}</strong> to <strong>{q3:,.2f}</strong>.<br/>
            • <strong>Outlier Footprint:</strong> Approximately <strong>{n_outliers:,}</strong> records ({n_outliers / len(series) * 100:.1f}%) fall outside the standard 1.5×IQR whiskers.<br/>
            • <strong>Subscriber Comparison:</strong> Term deposit subscribers average <strong>{yes_mean:,.2f}</strong> compared to <strong>{no_mean:,.2f}</strong> for non-subscribers.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Section 2: Categorical Feature Analysis
# ---------------------------------------------------------------------------
st.markdown(f'<div class="section-title">🏷️ Categorical Analysis — `{selected_cat}`</div>', unsafe_allow_html=True)

cat_summary = (
    df.assign(_resp=target)
    .groupby(selected_cat, as_index=False)
    .agg(Count=("_resp", "size"), Subscribers=("_resp", "sum"), ResponseRate=("_resp", "mean"))
)
cat_summary["Response Rate (%)"] = (cat_summary["ResponseRate"] * 100).round(2)
cat_summary["Share (%)"] = (cat_summary["Count"] / len(df) * 100).round(2)
cat_summary = cat_summary.sort_values("Count", ascending=False)

cat_col1, cat_col2 = st.columns(2, gap="large")

with cat_col1:
    fig_count = px.bar(
        cat_summary,
        x=selected_cat,
        y="Count",
        text="Count",
        color_discrete_sequence=[utils.PRIMARY_COLOR],
        title=f"Customer Count by {selected_cat}",
    )
    fig_count.update_traces(textposition="outside")
    utils.style_plotly_figure(fig_count, height=400)
    st.plotly_chart(fig_count, use_container_width=True, config=utils.PLOTLY_CONFIG)

with cat_col2:
    cat_rate_sorted = cat_summary.sort_values("Response Rate (%)", ascending=False)
    fig_rate = px.bar(
        cat_rate_sorted,
        x=selected_cat,
        y="Response Rate (%)",
        text=cat_rate_sorted["Response Rate (%)"].map(lambda v: f"{v:.1f}%"),
        color="Response Rate (%)",
        color_continuous_scale=["#93C5FD", utils.PRIMARY_COLOR, utils.ACCENT_COLOR],
        title=f"Subscription Response Rate (%) by {selected_cat}",
    )
    fig_rate.update_traces(textposition="outside")
    fig_rate.update_coloraxes(showscale=False)
    utils.style_plotly_figure(fig_rate, height=400)
    st.plotly_chart(fig_rate, use_container_width=True, config=utils.PLOTLY_CONFIG)

st.markdown(f"**Top Categories for `{selected_cat}`**")
st.dataframe(
    cat_summary[[selected_cat, "Count", "Share (%)", "Subscribers", "Response Rate (%)"]].head(10),
    use_container_width=True,
    hide_index=True,
)
