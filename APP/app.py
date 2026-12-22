"""Main entry point for the Bank Marketing Analytics Dashboard."""

from __future__ import annotations

import streamlit as st

import utils

st.set_page_config(
    page_title="Bank Marketing Analytics Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

utils.inject_custom_css()

# Load dataset once for sidebar metadata
df = utils.load_dataset()

# Build dynamic navigation (automatically hides Prediction page if no ML model exists)
pages = [
    st.Page("pages/1_Home.py", title="Home", icon="🏠", default=True),
    st.Page("pages/2_Dataset.py", title="Dataset Overview", icon="🗂️"),
    st.Page("pages/3_EDA.py", title="Exploratory Analysis", icon="📊"),
    st.Page("pages/4_Correlation.py", title="Correlation Analysis", icon="🔗"),
    st.Page("pages/5_Insights.py", title="Business Insights", icon="💡"),
    st.Page("pages/6_Feature_Engineering.py", title="Feature Engineering", icon="⚙️"),
    st.Page("pages/7_Statistics.py", title="Statistical Analysis", icon="📐"),
    st.Page("pages/8_PCA.py", title="PCA Analysis", icon="🧬"),
]

if utils.find_trained_model() is not None:
    pages.append(st.Page("pages/9_Prediction.py", title="Prediction", icon="🎯"))

nav = st.navigation(pages, position="sidebar")

# Render corporate sidebar branding, dataset info, and footer
utils.render_sidebar_shell(df)

# Run selected page
nav.run()
