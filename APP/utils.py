"""Shared utilities, data loading, styling, and analytics helpers for the Bank Marketing Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
DATA_PATH = REPO_ROOT / "DATA" / "bank_marketing_cleaned.csv"
LOGO_PATH = APP_DIR / "assets" / "logo.png"

PRIMARY_COLOR = "#0F4C81"
ACCENT_COLOR = "#00B894"
SECONDARY_COLOR = "#1E6BA8"
WARNING_COLOR = "#F39C12"
DANGER_COLOR = "#E74C3C"
NEUTRAL_COLOR = "#64748B"
BG_CARD = "#FFFFFF"
BG_SOFT = "#F7F9FC"

PLOTLY_CONFIG = {
    "displayModeBar": True,
    "displaylogo": False,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "bank_marketing_chart",
        "height": 600,
        "width": 1000,
        "scale": 2,
    },
}

MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DAY_ORDER = ["mon", "tue", "wed", "thu", "fri"]


# ---------------------------------------------------------------------------
# Custom CSS & Theme Helpers
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Inject modern corporate banking dashboard CSS into the Streamlit app."""
    st.markdown(
        """
        <style>
        /* Global layout & typography */
        .stApp {
            background-color: #FFFFFF;
            color: #1A2530;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1380px;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #F7F9FC;
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] .stMarkdown h1,
        section[data-testid="stSidebar"] .stMarkdown h2,
        section[data-testid="stSidebar"] .stMarkdown h3 {
            color: #0F4C81;
        }

        /* Hero banner */
        .hero-banner {
            background: linear-gradient(135deg, #0F4C81 0%, #1565A0 65%, #00B894 100%);
            color: #FFFFFF;
            padding: 2rem 2.4rem;
            border-radius: 16px;
            margin-bottom: 1.8rem;
            box-shadow: 0 8px 24px rgba(15, 76, 129, 0.16);
        }
        .hero-banner h1 {
            color: #FFFFFF !important;
            font-size: 2.2rem;
            font-weight: 700;
            margin: 0 0 0.4rem 0;
            letter-spacing: -0.02em;
        }
        .hero-banner p {
            color: rgba(255, 255, 255, 0.92);
            font-size: 1.05rem;
            margin: 0;
            line-height: 1.5;
        }

        /* Page header */
        .page-header {
            border-left: 5px solid #0F4C81;
            padding: 0.35rem 0 0.35rem 1rem;
            margin-bottom: 1.5rem;
        }
        .page-header h1 {
            color: #0F4C81;
            font-size: 1.9rem;
            font-weight: 700;
            margin: 0;
        }
        .page-header p {
            color: #64748B;
            font-size: 0.98rem;
            margin: 0.25rem 0 0 0;
        }

        /* KPI cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #0F4C81;
            border-radius: 14px;
            padding: 1.2rem 1.3rem;
            box-shadow: 0 4px 14px rgba(15, 76, 129, 0.06);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
            height: 100%;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(15, 76, 129, 0.12);
        }
        .kpi-card.accent {
            border-top-color: #00B894;
        }
        .kpi-label {
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 0.45rem;
        }
        .kpi-value {
            font-size: 1.85rem;
            font-weight: 700;
            color: #0F4C81;
            line-height: 1.15;
        }
        .kpi-card.accent .kpi-value {
            color: #00B894;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #64748B;
            margin-top: 0.35rem;
        }

        /* Content & insight cards */
        .info-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 3px 12px rgba(15, 76, 129, 0.06);
            margin-bottom: 1rem;
            height: 100%;
        }
        .info-card h3 {
            color: #0F4C81;
            font-size: 1.12rem;
            font-weight: 700;
            margin-top: 0;
            margin-bottom: 0.55rem;
        }
        .info-card p {
            color: #334155;
            font-size: 0.94rem;
            line-height: 1.6;
            margin-bottom: 0;
        }

        .insight-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #00B894;
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 4px 14px rgba(15, 76, 129, 0.06);
            margin-bottom: 1rem;
            height: 100%;
        }
        .insight-card.navy {
            border-left-color: #0F4C81;
        }
        .insight-icon {
            font-size: 1.65rem;
            margin-bottom: 0.45rem;
        }
        .insight-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F4C81;
            margin-bottom: 0.45rem;
        }
        .insight-metric {
            display: inline-block;
            background: #E6F8F3;
            color: #00876C;
            font-size: 0.82rem;
            font-weight: 700;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }
        .insight-desc {
            font-size: 0.92rem;
            color: #334155;
            line-height: 1.58;
        }

        /* Sidebar info card */
        .sidebar-meta-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-top: 0.75rem;
            box-shadow: 0 2px 8px rgba(15, 76, 129, 0.05);
            font-size: 0.85rem;
        }
        .sidebar-meta-row {
            display: flex;
            justify-content: space-between;
            padding: 0.25rem 0;
            border-bottom: 1px dashed #EDF2F7;
        }
        .sidebar-meta-row:last-child {
            border-bottom: none;
        }
        .sidebar-footer {
            font-size: 0.78rem;
            color: #64748B;
            text-align: center;
            margin-top: 1.2rem;
            padding-top: 0.8rem;
            border-top: 1px solid #E2E8F0;
        }

        /* Team member badge */
        .team-card {
            background: #F7F9FC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        .team-name {
            font-weight: 700;
            color: #0F4C81;
            font-size: 1rem;
        }
        .team-role {
            font-size: 0.84rem;
            color: #00876C;
            font-weight: 600;
            margin-top: 0.15rem;
        }
        .team-desc {
            font-size: 0.82rem;
            color: #64748B;
            margin-top: 0.25rem;
        }

        /* Section title */
        .section-title {
            color: #0F4C81;
            font-size: 1.25rem;
            font-weight: 700;
            margin: 1.5rem 0 0.85rem 0;
            padding-bottom: 0.4rem;
            border-bottom: 2px solid #EDF2F7;
        }

        /* Pill badge */
        .status-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .badge-sig {
            background: #E6F8F3;
            color: #00876C;
        }
        .badge-ns {
            background: #F1F5F9;
            color: #475569;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent corporate header block at the top of each page."""
    st.markdown(
        f"""
        <div class="page-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "", accent: bool = False) -> None:
    """Render a styled KPI card."""
    cls = "kpi-card accent" if accent else "kpi-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(fig: go.Figure, height: int = 430) -> go.Figure:
    """Apply consistent white-theme corporate styling to a Plotly figure."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#1A2530", size=12),
        title_font=dict(color=PRIMARY_COLOR, size=16),
        margin=dict(l=40, r=25, t=55, b=45),
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=12, bordercolor=PRIMARY_COLOR),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#EEF2F6", linecolor="#CBD5E1")
    return fig


# ---------------------------------------------------------------------------
# Data Loading & Feature Helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading cleaned Bank Marketing dataset...")
def _read_csv_cached(path_str: str, mtime: float) -> pd.DataFrame:
    """Read and cache the cleaned CSV keyed by path and modification time."""
    return pd.read_csv(path_str)


def load_dataset(path: str | Path = DATA_PATH) -> pd.DataFrame | None:
    """Load the pre-cleaned Bank Marketing dataset without duplicating preprocessing."""
    csv_path = Path(path)
    if not csv_path.exists():
        return None
    try:
        return _read_csv_cached(str(csv_path), csv_path.stat().st_mtime)
    except Exception:
        return None


def require_dataset() -> pd.DataFrame:
    """Return the loaded dataset or display a friendly error and stop page execution."""
    df = load_dataset()
    if df is None or df.empty:
        st.error(
            f"Unable to load the cleaned dataset at `{DATA_PATH.relative_to(REPO_ROOT)}`. "
            "Please verify that `DATA/bank_marketing_cleaned.csv` exists and is readable."
        )
        st.stop()
    return df


def get_target_series(df: pd.DataFrame) -> pd.Series:
    """Return a binary 0/1 target series for campaign response."""
    if "response" in df.columns:
        return pd.to_numeric(df["response"], errors="coerce").fillna(0).astype(int)
    if "y" in df.columns:
        return (df["y"].astype(str).str.lower() == "yes").astype(int)
    return pd.Series(0, index=df.index, dtype=int)


def get_numeric_columns(df: pd.DataFrame, exclude_binary: bool = False) -> list[str]:
    """Return numerical column names from the dataframe."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if exclude_binary:
        num_cols = [c for c in num_cols if df[c].nunique(dropna=True) > 2]
    return num_cols


def get_categorical_columns(df: pd.DataFrame) -> list[str]:
    """Return categorical/object column names from the dataframe."""
    return df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()


@st.cache_data
def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix for all numerical columns."""
    num_df = df.select_dtypes(include=[np.number])
    return num_df.corr(method="pearson")


# ---------------------------------------------------------------------------
# Artifact Auto-Detection (PCA, Statistics, Trained ML Model)
# ---------------------------------------------------------------------------
def find_trained_model() -> Path | None:
    """Search standard project directories for a trained scikit-learn model file."""
    search_dirs = [
        REPO_ROOT / "MODELS",
        REPO_ROOT / "models",
        APP_DIR / "models",
        REPO_ROOT / "DATA",
        REPO_ROOT,
    ]
    extensions = (".joblib", ".pkl", ".pickle")
    for directory in search_dirs:
        if not directory.exists():
            continue
        for ext in extensions:
            matches = sorted(directory.glob(f"*{ext}"))
            for m in matches:
                if "scaler" not in m.name.lower() and "encoder" not in m.name.lower():
                    return m
    return None


def find_pca_artifacts() -> dict[str, Path]:
    """Detect any saved PCA output files in the repository."""
    found: dict[str, Path] = {}
    search_dirs = [
        REPO_ROOT / "DATA",
        REPO_ROOT / "PCA",
        REPO_ROOT / "pca",
        REPO_ROOT / "OUTPUTS",
        REPO_ROOT / "outputs",
        APP_DIR / "data",
    ]
    for directory in search_dirs:
        if not directory.exists():
            continue
        for file_path in directory.iterdir():
            name = file_path.name.lower()
            if "pca" in name and file_path.suffix.lower() in {".csv", ".json", ".parquet"}:
                if "variance" in name or "explained" in name:
                    found["variance"] = file_path
                elif "loading" in name or "component" in name:
                    found["loadings"] = file_path
                else:
                    found["scores"] = file_path
    return found


def find_statistics_artifact() -> Path | None:
    """Detect any saved statistical test results file in the repository."""
    search_dirs = [
        REPO_ROOT / "DATA",
        REPO_ROOT / "STATISTICS",
        REPO_ROOT / "OUTPUTS",
        REPO_ROOT / "outputs",
        APP_DIR / "data",
    ]
    for directory in search_dirs:
        if not directory.exists():
            continue
        for file_path in directory.iterdir():
            name = file_path.name.lower()
            if any(k in name for k in ("stat", "hypothesis", "test_results")) and file_path.suffix.lower() in {
                ".csv",
                ".json",
            }:
                return file_path
    return None


@st.cache_data
def run_statistical_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run core hypothesis tests on the cleaned dataset when no external stats file exists."""
    target = get_target_series(df)
    results: list[dict[str, Any]] = []

    # 1. Welch's t-test for key numerical features vs response
    num_tests = [
        ("duration", "Call duration differs between subscribers and non-subscribers"),
        ("age", "Customer age differs between subscribers and non-subscribers"),
        ("campaign", "Number of campaign contacts differs between subscribers and non-subscribers"),
        ("previous", "Number of previous contacts differs between subscribers and non-subscribers"),
        ("euribor3m", "Euribor 3-month rate differs between subscribers and non-subscribers"),
        ("nr.employed", "Employment level (nr.employed) differs between subscribers and non-subscribers"),
    ]
    for col, hypothesis in num_tests:
        if col not in df.columns:
            continue
        g1 = df.loc[target == 1, col].dropna()
        g0 = df.loc[target == 0, col].dropna()
        if len(g1) > 1 and len(g0) > 1:
            stat_val, p_val = stats.ttest_ind(g1, g0, equal_var=False)
            decision = "Reject H₀ (Significant)" if p_val < 0.05 else "Fail to Reject H₀"
            direction = "higher" if g1.mean() > g0.mean() else "lower"
            interp = (
                f"Subscribers have a significantly {direction} mean {col} "
                f"({g1.mean():.2f} vs {g0.mean():.2f})."
                if p_val < 0.05
                else f"No statistically significant difference in mean {col} ({g1.mean():.2f} vs {g0.mean():.2f})."
            )
            results.append(
                {
                    "Feature": col,
                    "Hypothesis": hypothesis,
                    "Test Used": "Welch's t-test",
                    "Statistic": round(float(stat_val), 4),
                    "P-value": float(p_val),
                    "Decision": decision,
                    "Interpretation": interp,
                }
            )

    # 2. Chi-square test of independence for key categorical features vs response
    cat_tests = [
        ("job", "Subscription response is associated with customer occupation (job)"),
        ("education", "Subscription response is associated with education level"),
        ("marital", "Subscription response is associated with marital status"),
        ("contact", "Subscription response is associated with contact channel"),
        ("poutcome", "Subscription response is associated with previous campaign outcome"),
        ("previously_contacted", "Subscription response is associated with prior contact status"),
        ("housing", "Subscription response is associated with housing loan status"),
        ("loan", "Subscription response is associated with personal loan status"),
    ]
    for col, hypothesis in cat_tests:
        if col not in df.columns:
            continue
        contingency = pd.crosstab(df[col], target)
        if contingency.shape[0] >= 2 and contingency.shape[1] >= 2:
            chi2_val, p_val, dof, _ = stats.chi2_contingency(contingency)
            decision = "Reject H₀ (Significant)" if p_val < 0.05 else "Fail to Reject H₀"
            interp = (
                f"Strong statistical association between {col} and term deposit subscription (df={dof})."
                if p_val < 0.05
                else f"No statistically significant association found between {col} and subscription (df={dof})."
            )
            results.append(
                {
                    "Feature": col,
                    "Hypothesis": hypothesis,
                    "Test Used": "Chi-Square Test",
                    "Statistic": round(float(chi2_val), 4),
                    "P-value": float(p_val),
                    "Decision": decision,
                    "Interpretation": interp,
                }
            )

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Sidebar Renderer
# ---------------------------------------------------------------------------
def render_sidebar_shell(df: pd.DataFrame | None, pages: list[Any] | None = None) -> None:
    """Render the corporate sidebar branding at the top, followed by navigation, dataset info, and footer."""
    with st.sidebar:
        col_logo, col_title = st.columns([1, 2.6], vertical_alignment="center")
        with col_logo:
            if LOGO_PATH.exists():
                st.image(str(LOGO_PATH), width=58)
            else:
                st.markdown("<div style='font-size:2.2rem;'>🏦</div>", unsafe_allow_html=True)
        with col_title:
            st.markdown(
                """
                <div style="line-height:1.2;">
                    <div style="font-weight:800; color:#0F4C81; font-size:1.05rem;">Bank Marketing</div>
                    <div style="font-weight:600; color:#00B894; font-size:0.82rem;">Analytics Platform</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")

        if pages:
            for page in pages:
                st.page_link(page, label=page.title, icon=page.icon)
            st.markdown("---")

        if df is not None and not df.empty:
            target = get_target_series(df)
            resp_rate = target.mean() * 100
            st.markdown(
                f"""
                <div class="sidebar-meta-card">
                    <div style="font-weight:700; color:#0F4C81; margin-bottom:0.45rem;">📊 Dataset Information</div>
                    <div class="sidebar-meta-row"><span>Source</span><strong>Cleaned CSV</strong></div>
                    <div class="sidebar-meta-row"><span>Customers</span><strong>{len(df):,}</strong></div>
                    <div class="sidebar-meta-row"><span>Features</span><strong>{df.shape[1]}</strong></div>
                    <div class="sidebar-meta-row"><span>Response Rate</span><strong style="color:#00876C;">{resp_rate:.2f}%</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning("Dataset not found at `DATA/bank_marketing_cleaned.csv`.")

        st.markdown(
            """
            <div class="sidebar-footer">
                <strong>Bank Marketing Campaign Analysis</strong><br/>
                Internal Analytics &amp; Insights Suite<br/>
                Built with Streamlit &amp; Plotly
            </div>
            """,
            unsafe_allow_html=True,
        )
