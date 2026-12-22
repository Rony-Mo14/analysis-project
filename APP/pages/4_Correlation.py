"""Page 4: Correlation Analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import utils

df = utils.require_dataset()

utils.render_page_header(
    "🔗 Correlation Analysis",
    "Explore linear relationships among numerical features and identify the strongest positive and negative drivers.",
)

corr_matrix = utils.compute_correlation_matrix(df)

# Interactive Heatmap
fig_heat = px.imshow(
    corr_matrix.round(2),
    text_auto=True,
    aspect="auto",
    color_continuous_scale=["#0F4C81", "#F8FAFC", "#00B894"],
    zmin=-1,
    zmax=1,
    title="Interactive Pearson Correlation Heatmap",
)
utils.style_plotly_figure(fig_heat, height=560)
fig_heat.update_layout(coloraxis_colorbar=dict(title="r"))
st.plotly_chart(fig_heat, use_container_width=True, config=utils.PLOTLY_CONFIG)

# Extract unique feature pairs
pairs = []
cols = corr_matrix.columns.tolist()
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        val = float(corr_matrix.iloc[i, j])
        if not np.isnan(val):
            pairs.append({"Feature A": cols[i], "Feature B": cols[j], "Correlation (r)": round(val, 4)})

pairs_df = pd.DataFrame(pairs)
top_pos = pairs_df[pairs_df["Correlation (r)"] > 0].sort_values("Correlation (r)", ascending=False).head(6)
top_neg = pairs_df[pairs_df["Correlation (r)"] < 0].sort_values("Correlation (r)", ascending=True).head(6)

st.markdown('<div class="section-title">📌 Strongest Feature Pairs</div>', unsafe_allow_html=True)
c_pos, c_neg = st.columns(2, gap="large")

with c_pos:
    st.markdown("#### 🟢 Top Positive Correlations")
    st.dataframe(top_pos, use_container_width=True, hide_index=True)

with c_neg:
    st.markdown("#### 🔵 Top Negative Correlations")
    st.dataframe(top_neg, use_container_width=True, hide_index=True)

# Target-specific correlation bar chart
if "response" in corr_matrix.columns:
    st.markdown('<div class="section-title">🎯 Correlation with Campaign Response (`response`)</div>', unsafe_allow_html=True)
    target_corr = (
        corr_matrix["response"]
        .drop(labels=["response"])
        .sort_values(ascending=True)
        .reset_index()
    )
    target_corr.columns = ["Feature", "Correlation"]
    target_corr["Direction"] = np.where(target_corr["Correlation"] >= 0, "Positive", "Negative")

    fig_tcorr = px.bar(
        target_corr,
        x="Correlation",
        y="Feature",
        orientation="h",
        color="Direction",
        color_discrete_map={"Positive": utils.ACCENT_COLOR, "Negative": utils.PRIMARY_COLOR},
        text=target_corr["Correlation"].map(lambda v: f"{v:+.3f}"),
        title="Feature Correlation with Term Deposit Subscription",
    )
    fig_tcorr.update_traces(textposition="outside")
    utils.style_plotly_figure(fig_tcorr, height=430)
    st.plotly_chart(fig_tcorr, use_container_width=True, config=utils.PLOTLY_CONFIG)

# Natural-language explanation
strongest_pos = top_pos.iloc[0] if not top_pos.empty else None
strongest_neg = top_neg.iloc[0] if not top_neg.empty else None

st.markdown('<div class="section-title">🗣️ Natural Language Explanation</div>', unsafe_allow_html=True)
st.markdown(
    f"""
    <div class="info-card">
        <h3>Key Correlation Takeaways</h3>
        <p>
            • <strong>Strongest Positive Pair:</strong> <code>{strongest_pos['Feature A']}</code> and <code>{strongest_pos['Feature B']}</code> move tightly together (<code>r = {strongest_pos['Correlation (r)']:+.3f}</code>), reflecting shared macroeconomic or campaign dynamics.<br/><br/>
            • <strong>Strongest Negative Pair:</strong> <code>{strongest_neg['Feature A']}</code> and <code>{strongest_neg['Feature B']}</code> show the strongest inverse relationship (<code>r = {strongest_neg['Correlation (r)']:+.3f}</code>).<br/><br/>
            • <strong>Macroeconomic Multicollinearity:</strong> Indicators such as <code>euribor3m</code>, <code>emp.var.rate</code>, and <code>nr.employed</code> are highly inter-correlated. Downstream modeling should apply regularization (Lasso/Ridge) or PCA to avoid redundant variance.<br/><br/>
            • <strong>Response Drivers:</strong> Longer call <code>duration</code> and prior contact history (<code>previously_contacted</code>, <code>previous</code>) correlate positively with subscription, whereas higher interest/employment regimes (<code>nr.employed</code>, <code>euribor3m</code>) correlate negatively.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
