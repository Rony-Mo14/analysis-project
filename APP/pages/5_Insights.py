"""Page 5: Executive Business Insights & Recommendations."""

from __future__ import annotations

import streamlit as st

import utils

df = utils.require_dataset()
target = utils.get_target_series(df)

utils.render_page_header(
    "💡 Business Insights & Strategic Recommendations",
    "Data-backed findings translated into actionable commercial strategies for retail banking campaign teams.",
)

# Compute live data-driven metrics for the insight cards
prev_yes_rate = float(target[df["previously_contacted"] == 1].mean() * 100) if "previously_contacted" in df.columns else 0.0
prev_no_rate = float(target[df["previously_contacted"] == 0].mean() * 100) if "previously_contacted" in df.columns else 0.0
dur_yes = float(df.loc[target == 1, "duration"].mean()) if "duration" in df.columns else 0.0
dur_no = float(df.loc[target == 0, "duration"].mean()) if "duration" in df.columns else 0.0

job_rates = df.assign(_r=target).groupby("job")["_r"].mean().sort_values(ascending=False) * 100
top_job_1, top_job_2 = job_rates.index[0], job_rates.index[1]
top_job_1_rate, top_job_2_rate = job_rates.iloc[0], job_rates.iloc[1]

cell_rate = float(target[df["contact"] == "cellular"].mean() * 100) if "contact" in df.columns else 0.0
tel_rate = float(target[df["contact"] == "telephone"].mean() * 100) if "contact" in df.columns else 0.0

pout_succ = float(target[df["poutcome"] == "success"].mean() * 100) if "poutcome" in df.columns else 0.0
camp_low = float(target[df["campaign"] <= 3].mean() * 100) if "campaign" in df.columns else 0.0
camp_high = float(target[df["campaign"] > 5].mean() * 100) if "campaign" in df.columns else 0.0

insights = [
    (
        "repeat",
        "Previous Contact Dramatically Boosts Acceptance",
        f"{prev_yes_rate:.1f}% vs {prev_no_rate:.1f}% Response Rate",
        "Customers who were contacted in an earlier campaign convert at a dramatically higher rate than cold leads. Warm follow-ups build trust and familiarity with the bank's term deposit offerings.",
        False,
    ),
    (
        "clock",
        "Longer Call Duration Signals Strong Buying Intent",
        f"{dur_yes:.0f}s vs {dur_no:.0f}s Avg Call Length",
        "Subscribers stay on the phone more than twice as long as non-subscribers. While duration is only known after a call ends, it confirms that consultative, unhurried conversations drive conversions.",
        True,
    ),
    (
        "briefcase",
        "High-Responding Customer Occupations",
        f"{top_job_1.title()} ({top_job_1_rate:.1f}%) & {top_job_2.title()} ({top_job_2_rate:.1f}%)",
        "Subscription rates vary sharply by occupation. Students and retired customers exhibit the highest acceptance rates, indicating strong appetite for low-risk, fixed-return savings products.",
        False,
    ),
    (
        "phone",
        "Cellular Outreach Outperforms Landline Telephone",
        f"{cell_rate:.1f}% vs {tel_rate:.1f}% Conversion",
        "Direct mobile/cellular outreach yields nearly triple the conversion rate of traditional landline calls, making channel prioritization an immediate quick win for call centers.",
        True,
    ),
    (
        "award",
        "Prior Campaign Success Is the Strongest Loyalty Signal",
        f"{pout_succ:.1f}% Repeat Conversion",
        "Customers whose previous campaign outcome was marked 'success' convert at an exceptional rate. Retaining and cross-selling to proven responders is far more cost-effective than cold acquisition.",
        False,
    ),
    (
        "shield",
        "Contact Fatigue Erodes Conversion After 3–5 Calls",
        f"{camp_low:.1f}% (≤3 calls) vs {camp_high:.1f}% (>5 calls)",
        "Repeatedly calling the same prospect produces diminishing returns and risks customer frustration. Capping outreach attempts frees agent capacity for higher-propensity leads.",
        True,
    ),
]

st.markdown(
    f'<div class="section-title">{utils.svg_icon("trend", 20)} Core Analytical Insights</div>',
    unsafe_allow_html=True,
)

for row_start in range(0, len(insights), 2):
    c1, c2 = st.columns(2, gap="large")
    for col, item in zip((c1, c2), insights[row_start : row_start + 2]):
        icon_name, title, metric, desc, is_navy = item
        card_cls = "insight-card navy" if is_navy else "insight-card"
        with col:
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div class="insight-icon-badge">{utils.svg_icon(icon_name, size=18)}</div>
                    <div class="insight-title">{title}</div>
                    <div class="insight-metric">{metric}</div>
                    <div class="insight-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# Business Recommendations
st.markdown('<div class="section-title">🚀 Actionable Business Recommendations</div>', unsafe_allow_html=True)

r1, r2, r3 = st.columns(3, gap="medium")
with r1:
    st.markdown(
        """
        <div class="info-card">
            <h3>1️⃣ Prioritize Warm &amp; High-Yield Segments</h3>
            <p>
                Route outbound capacity first to previously contacted customers, prior campaign successes,
                and high-converting segments such as <strong>retired</strong> and <strong>student</strong> accounts
                with tailored term-deposit messaging.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with r2:
    st.markdown(
        """
        <div class="info-card">
            <h3>2️⃣ Enforce Smart Contact Caps &amp; Mobile-First</h3>
            <p>
                Shift outreach budgets toward <strong>cellular</strong> channels and enforce a soft cap of
                <strong>3–4 attempts per campaign</strong> to eliminate call fatigue and reduce cost per acquisition.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with r3:
    st.markdown(
        """
        <div class="info-card">
            <h3>3️⃣ Align Campaigns with Macro &amp; Seasonal Windows</h3>
            <p>
                Schedule high-value deposit campaigns during favorable interest-rate and seasonal windows
                (e.g., March, September, October, December) when customer liquidity and receptiveness peak.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
