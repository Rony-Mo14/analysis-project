"""Page 6: Feature Engineering."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import utils

df = utils.require_dataset()

utils.render_page_header(
    "⚙️ Feature Engineering",
    "Review domain-driven features engineered during preprocessing and inspect before/after transformations.",
)

# Feature documentation cards
st.markdown('<div class="section-title">🧩 Engineered Features Summary</div>', unsafe_allow_html=True)

c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown(
        """
        <div class="insight-card">
            <div class="insight-icon">🎯</div>
            <div class="insight-title"><code>response</code> (Binary Target Encoding)</div>
            <div class="insight-metric">Derived from: y ("yes" / "no")</div>
            <div class="insight-desc">
                Converts the raw categorical target <code>y</code> into a numeric binary indicator
                (<code>1</code> = subscribed to term deposit, <code>0</code> = did not subscribe).
                Enables direct aggregation of conversion rates, correlation analysis, and ML modeling.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        """
        <div class="insight-card navy">
            <div class="insight-icon">🔁</div>
            <div class="insight-title"><code>previously_contacted</code> (Prior Outreach Flag)</div>
            <div class="insight-metric">Derived from: pdays / previous</div>
            <div class="insight-desc">
                Replaces the sentinel-coded <code>pdays = 999</code> (meaning never contacted) with a clean binary
                indicator: <code>1</code> if the customer was contacted in a prior campaign, <code>0</code> otherwise.
                Eliminates artificial numeric distortion while preserving a high-signal business feature.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Before / After Examples
st.markdown('<div class="section-title">🔄 Before & After Transformation Examples</div>', unsafe_allow_html=True)

sample_cols = [c for c in ["y", "response", "previous", "poutcome", "previously_contacted"] if c in df.columns]
if sample_cols:
    # Pick a balanced sample showing both 0 and 1 values
    part_yes = df[df["previously_contacted"] == 1].head(5) if "previously_contacted" in df.columns else df.head(5)
    part_no = df[df["previously_contacted"] == 0].head(5) if "previously_contacted" in df.columns else df.tail(5)
    sample_df = pd.concat([part_yes, part_no], ignore_index=True)[sample_cols]

    st.dataframe(sample_df, use_container_width=True, hide_index=True)

# Visual Impact of Engineered Features
st.markdown('<div class="section-title">📊 Impact of Engineered Features on Conversion</div>', unsafe_allow_html=True)

v1, v2 = st.columns(2, gap="large")

with v1:
    if "previously_contacted" in df.columns and "response" in df.columns:
        prev_df = (
            df.groupby("previously_contacted", as_index=False)
            .agg(Customers=("response", "size"), ResponseRate=("response", "mean"))
        )
        prev_df["Label"] = prev_df["previously_contacted"].map({0: "Not Previously Contacted (0)", 1: "Previously Contacted (1)"})
        prev_df["Response Rate (%)"] = (prev_df["ResponseRate"] * 100).round(2)

        fig_prev = px.bar(
            prev_df,
            x="Label",
            y="Response Rate (%)",
            text=prev_df["Response Rate (%)"].map(lambda v: f"{v:.1f}%"),
            color="Label",
            color_discrete_map={
                "Not Previously Contacted (0)": utils.PRIMARY_COLOR,
                "Previously Contacted (1)": utils.ACCENT_COLOR,
            },
            title="Response Rate by previously_contacted",
        )
        fig_prev.update_traces(textposition="outside")
        fig_prev.update_layout(showlegend=False)
        utils.style_plotly_figure(fig_prev, height=380)
        st.plotly_chart(fig_prev, use_container_width=True, config=utils.PLOTLY_CONFIG)

with v2:
    if "response" in df.columns:
        resp_df = df["response"].value_counts().reset_index()
        resp_df.columns = ["response", "Count"]
        resp_df["Label"] = resp_df["response"].map({0: "0 — No Subscription", 1: "1 — Subscribed"})
        fig_resp = px.bar(
            resp_df,
            x="Label",
            y="Count",
            text="Count",
            color="Label",
            color_discrete_map={
                "0 — No Subscription": utils.PRIMARY_COLOR,
                "1 — Subscribed": utils.ACCENT_COLOR,
            },
            title="Class Balance of Engineered Target (response)",
        )
        fig_resp.update_traces(textposition="outside")
        fig_resp.update_layout(showlegend=False)
        utils.style_plotly_figure(fig_resp, height=380)
        st.plotly_chart(fig_resp, use_container_width=True, config=utils.PLOTLY_CONFIG)
