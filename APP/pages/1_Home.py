"""Page 1: Executive Home Dashboard."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

import utils

df = utils.require_dataset()
target = utils.get_target_series(df)

# Hero Banner
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title-row">
            {utils.svg_icon("bank", size=30, color="#FFFFFF")}
            <h1>Bank Marketing Analytics Dashboard</h1>
        </div>
        <p>
            Enterprise campaign intelligence platform analyzing customer demographics, contact channels,
            macroeconomic indicators, and term deposit subscription drivers across the retail banking portfolio.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# KPI Cards
n_customers = len(df)
n_features = df.shape[1]
n_missing = int(df.isnull().sum().sum())
n_duplicates = int(df.duplicated().sum())
response_rate = float(target.mean() * 100)
n_subscribers = int(target.sum())

k1, k2, k3, k4, k5 = st.columns(5, gap="medium")
with k1:
    utils.render_kpi_card("Number of Customers", f"{n_customers:,}", "Total campaign records")
with k2:
    utils.render_kpi_card("Number of Features", f"{n_features}", "Cleaned & engineered columns")
with k3:
    utils.render_kpi_card("Missing Values", f"{n_missing:,}", "100% complete dataset" if n_missing == 0 else "Null cells")
with k4:
    utils.render_kpi_card("Duplicate Records", f"{n_duplicates:,}", "Deduplicated portfolio" if n_duplicates == 0 else "Exact duplicates")
with k5:
    utils.render_kpi_card(
        "Response Rate %",
        f"{response_rate:.2f}%",
        f"{n_subscribers:,} term deposit subscribers",
        accent=True,
    )

# Quick Executive Snapshot Chart
st.markdown('<div class="section-title">📈 Campaign Response Snapshot</div>', unsafe_allow_html=True)
snap_col1, snap_col2 = st.columns([1, 1.5], gap="large")

with snap_col1:
    resp_counts = target.value_counts().rename(index={0: "No Subscription (0)", 1: "Subscribed (1)"}).reset_index()
    resp_counts.columns = ["Outcome", "Customers"]
    fig_donut = px.pie(
        resp_counts,
        names="Outcome",
        values="Customers",
        hole=0.58,
        color="Outcome",
        color_discrete_map={
            "No Subscription (0)": "#CBD5E1",
            "Subscribed (1)": utils.ACCENT_COLOR,
        },
        title="Overall Subscription Split",
    )
    fig_donut.update_traces(textposition="outside", textinfo="percent+label")
    utils.style_plotly_figure(fig_donut, height=340)
    st.plotly_chart(fig_donut, use_container_width=True, config=utils.PLOTLY_CONFIG)

with snap_col2:
    if "month" in df.columns:
        month_df = (
            df.assign(_resp=target)
            .groupby("month", as_index=False)
            .agg(customers=("_resp", "size"), rate=("_resp", "mean"))
        )
        month_df["rate_pct"] = month_df["rate"] * 100
        month_df["month"] = month_df["month"].str.lower()
        present_order = [m for m in utils.MONTH_ORDER if m in set(month_df["month"])]
        month_df = month_df.set_index("month").reindex(present_order).reset_index()

        fig_month = px.bar(
            month_df,
            x="month",
            y="rate_pct",
            text=month_df["rate_pct"].map(lambda v: f"{v:.1f}%"),
            color="rate_pct",
            color_continuous_scale=["#93C5FD", utils.PRIMARY_COLOR, utils.ACCENT_COLOR],
            labels={"month": "Campaign Month", "rate_pct": "Response Rate (%)"},
            title="Monthly Term Deposit Response Rate (%)",
        )
        fig_month.update_traces(textposition="outside")
        fig_month.update_coloraxes(showscale=False)
        utils.style_plotly_figure(fig_month, height=340)
        st.plotly_chart(fig_month, use_container_width=True, config=utils.PLOTLY_CONFIG)

# Project Objectives & Workflow
st.markdown('<div class="section-title">🎯 Project Objectives & Workflow</div>', unsafe_allow_html=True)
obj_col, wf_col = st.columns([1.05, 1.25], gap="large")

with obj_col:
    st.markdown(
        """
        <div class="info-card">
            <h3>🎯 Project Objectives</h3>
            <p>
                <strong>1. Campaign Effectiveness Analysis:</strong> Measure term deposit conversion rates across customer demographics, contact channels, and seasonal windows.<br/><br/>
                <strong>2. Driver Identification:</strong> Quantify the impact of call duration, prior campaign contact, occupation, and macroeconomic indicators (Euribor, employment rate) on subscription decisions.<br/><br/>
                <strong>3. Statistical Validation:</strong> Validate business hypotheses using formal t-tests and Chi-Square independence tests.<br/><br/>
                <strong>4. Actionable Banking Recommendations:</strong> Translate analytical findings into targeted outreach strategies that maximize conversion ROI while reducing unnecessary call volume.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with wf_col:
    st.markdown(
        """
        <div class="info-card">
            <h3>🔄 Project Workflow</h3>
            <p>
                <strong>Phase 1 — Data Cleaning:</strong> Handle <code>unknown</code> categories, validate data types, remove duplicates, inspect outliers, and export <code>DATA/bank_marketing_cleaned.csv</code>.<br/><br/>
                <strong>Phase 2 — Exploratory Data Analysis (EDA):</strong> Analyze numerical distributions, categorical response rates, boxplots, and correlation heatmaps.<br/><br/>
                <strong>Phase 3 — Feature Engineering &amp; Encoding:</strong> Create domain features (<code>response</code>, <code>previously_contacted</code>, age groups) and encode categorical variables.<br/><br/>
                <strong>Phase 4 — Feature Selection, Statistics &amp; PCA:</strong> Compare correlation, mutual information, and Lasso; validate with Chi-Square &amp; t-tests; reduce dimensionality via PCA.<br/><br/>
                <strong>Phase 5 — Executive Dashboard &amp; Presentation:</strong> Deliver an interactive Streamlit analytics platform for stakeholders.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Team Members (from Bank Marketing Project Plan)
st.markdown('<div class="section-title">👥 Project Team Members</div>', unsafe_allow_html=True)

team_members = [
    ("Shorouk", "Data Cleaning Lead", "Missing values, unknown handling, duplicates, outliers & cleaned dataset."),
    ("Rawan", "EDA Lead", "Distributions, response rates by demographics/month, heatmaps & boxplots."),
    ("Habiba", "Feature Engineering", "Age brackets and domain-specific engineered features."),
    ("Amna", "Feature Encoding", "Categorical encoding strategy across job, education, and campaign attributes."),
    ("Alaa", "Feature Selection", "Correlation, Mutual Information, and Lasso comparison for final feature set."),
    ("Jowiria", "Probability & Hypothesis Testing", "Conditional probabilities P(response | job), Chi-Square, and t-tests."),
    ("Ganna", "PCA & Insight Visualization", "Feature scaling, PCA, explained variance, and presentation coordination."),
]

cols = st.columns(4, gap="medium")
for idx, (name, role, desc) in enumerate(team_members):
    with cols[idx % 4]:
        st.markdown(
            f"""
            <div class="team-card">
                <div class="team-name">{name}</div>
                <div class="team-role">{role}</div>
                <div class="team-desc">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
