"""Page 9: Term Deposit Subscription Prediction (auto-hidden when no trained model exists)."""

from __future__ import annotations

import pickle
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import utils

model_path = utils.find_trained_model()
if model_path is None:
    st.info("No trained ML model was detected. This page is automatically hidden from navigation.")
    st.stop()

df = utils.require_dataset()

utils.render_page_header(
    "🎯 Term Deposit Subscription Prediction",
    f"Interactive customer scoring powered by `{model_path.name}`.",
)


@st.cache_resource
def load_model(path: Path):
    """Load a trained scikit-learn model or pipeline."""
    if path.suffix.lower() == ".joblib":
        return joblib.load(path)
    with open(path, "rb") as f:
        return pickle.load(f)


try:
    model = load_model(model_path)
except Exception as exc:
    st.error(f"Failed to load trained model `{model_path.name}`: {exc}")
    st.stop()


def _options(col: str, fallback: list[str]) -> list[str]:
    if col in df.columns:
        return sorted(df[col].dropna().astype(str).unique().tolist())
    return fallback


with st.form("prediction_form"):
    st.markdown("### 👤 Customer & Campaign Profile")
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        age = st.number_input("Age", min_value=18, max_value=95, value=38, step=1)
        job = st.selectbox("Job", options=_options("job", ["admin.", "technician", "services"]))
        education = st.selectbox("Education", options=_options("education", ["university.degree", "high.school"]))
        marital = st.selectbox("Marital Status", options=_options("marital", ["married", "single", "divorced"]))

    with c2:
        housing = st.selectbox("Housing Loan", options=_options("housing", ["yes", "no", "unknown"]))
        loan = st.selectbox("Personal Loan", options=_options("loan", ["no", "yes", "unknown"]))
        default = st.selectbox("Credit in Default", options=_options("default", ["no", "unknown", "yes"]))
        contact = st.selectbox("Contact Channel", options=_options("contact", ["cellular", "telephone"]))

    with c3:
        month = st.selectbox("Campaign Month", options=_options("month", ["may", "jul", "aug"]))
        day_of_week = st.selectbox("Day of Week", options=_options("day_of_week", ["mon", "tue", "wed", "thu", "fri"]))
        campaign = st.number_input("Campaign Contacts", min_value=1, max_value=50, value=2, step=1)
        previous = st.number_input("Previous Contacts", min_value=0, max_value=20, value=0, step=1)

    poutcome = st.selectbox("Previous Campaign Outcome", options=_options("poutcome", ["nonexistent", "failure", "success"]))
    submitted = st.form_submit_button("🔮 Predict Subscription", type="primary", use_container_width=True)

if submitted:
    input_row = pd.DataFrame(
        [
            {
                "age": age,
                "job": job,
                "marital": marital,
                "education": education,
                "default": default,
                "housing": housing,
                "loan": loan,
                "contact": contact,
                "month": month,
                "day_of_week": day_of_week,
                "campaign": campaign,
                "previous": previous,
                "poutcome": poutcome,
                "previously_contacted": int(previous > 0),
                "emp.var.rate": float(df["emp.var.rate"].median()) if "emp.var.rate" in df.columns else 0.0,
                "cons.price.idx": float(df["cons.price.idx"].median()) if "cons.price.idx" in df.columns else 93.5,
                "cons.conf.idx": float(df["cons.conf.idx"].median()) if "cons.conf.idx" in df.columns else -40.0,
                "euribor3m": float(df["euribor3m"].median()) if "euribor3m" in df.columns else 3.5,
                "nr.employed": float(df["nr.employed"].median()) if "nr.employed" in df.columns else 5191.0,
            }
        ]
    )

    try:
        pred = int(model.predict(input_row)[0])
        proba = float(model.predict_proba(input_row)[0][1]) if hasattr(model, "predict_proba") else float(pred)
        confidence = max(proba, 1.0 - proba) * 100

        label = "Likely to Subscribe ✅" if pred == 1 else "Unlikely to Subscribe ❌"
        rec = (
            "Prioritize this customer for immediate cellular follow-up with a tailored term deposit offer."
            if proba >= 0.5
            else "Avoid excessive outbound calls; nurture via low-cost digital channels instead."
        )

        st.markdown('<div class="section-title">📊 Prediction Results</div>', unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3, gap="medium")
        with r1:
            utils.render_kpi_card("Prediction", label, "Model classification", accent=(pred == 1))
        with r2:
            utils.render_kpi_card("Subscription Probability", f"{proba * 100:.1f}%", "Estimated P(response = 1)", accent=(proba >= 0.5))
        with r3:
            utils.render_kpi_card("Model Confidence", f"{confidence:.1f}%", "Decision certainty")

        st.markdown(
            f"""
            <div class="info-card" style="margin-top:1rem;">
                <h3>💼 Commercial Recommendation</h3>
                <p>{rec}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    except Exception as exc:
        st.error(
            f"The loaded model could not score the raw input schema directly ({exc}). "
            "Ensure the saved model is a scikit-learn Pipeline including preprocessing."
        )
