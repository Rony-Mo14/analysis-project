"""Page 2: Interactive Dataset Overview."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import utils

df = utils.require_dataset()

utils.render_page_header(
    "🗂️ Dataset Overview",
    "Inspect the cleaned Bank Marketing dataset structure, data types, descriptive statistics, and data quality checks.",
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📋 Dataset Preview",
        "🧬 Data Types",
        "📊 Descriptive Statistics",
        "🔍 Missing Values",
        "📑 Duplicate Records",
    ]
)

# Tab 1: Dataset Preview
with tab1:
    c1, c2, c3 = st.columns([1.2, 1.5, 1])
    with c1:
        n_rows = st.slider("Rows to display", min_value=10, max_value=min(500, len(df)), value=50, step=10)
    with c2:
        selected_cols = st.multiselect(
            "Filter columns",
            options=df.columns.tolist(),
            default=df.columns.tolist(),
        )
    with c3:
        response_filter = st.selectbox(
            "Filter by campaign response",
            options=["All Customers", "Subscribed Only (1)", "Non-Subscribers Only (0)"],
        )

    filtered_df = df.copy()
    target = utils.get_target_series(filtered_df)
    if response_filter == "Subscribed Only (1)":
        filtered_df = filtered_df[target == 1]
    elif response_filter == "Non-Subscribers Only (0)":
        filtered_df = filtered_df[target == 0]

    display_cols = selected_cols if selected_cols else df.columns.tolist()
    st.caption(f"Showing top {min(n_rows, len(filtered_df)):,} of {len(filtered_df):,} matching records.")
    st.dataframe(filtered_df[display_cols].head(n_rows), use_container_width=True, height=420)

    csv_bytes = filtered_df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Filtered Dataset (CSV)",
        data=csv_bytes,
        file_name="bank_marketing_filtered.csv",
        mime="text/csv",
    )

# Tab 2: Data Types
with tab2:
    dtype_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Category": [
                "Numerical" if pd.api.types.is_numeric_dtype(df[c]) else "Categorical" for c in df.columns
            ],
            "Unique Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
            "Sample Value": [str(df[c].dropna().iloc[0]) if not df[c].dropna().empty else "N/A" for c in df.columns],
        }
    )

    col_left, col_right = st.columns([1.5, 1], gap="large")
    with col_left:
        st.dataframe(dtype_df, use_container_width=True, height=450)
    with col_right:
        type_counts = dtype_df["Category"].value_counts().reset_index()
        type_counts.columns = ["Feature Type", "Count"]
        fig_types = px.pie(
            type_counts,
            names="Feature Type",
            values="Count",
            hole=0.55,
            color="Feature Type",
            color_discrete_map={"Numerical": utils.PRIMARY_COLOR, "Categorical": utils.ACCENT_COLOR},
            title="Feature Composition",
        )
        utils.style_plotly_figure(fig_types, height=360)
        st.plotly_chart(fig_types, use_container_width=True, config=utils.PLOTLY_CONFIG)

# Tab 3: Descriptive Statistics
with tab3:
    stat_mode = st.radio(
        "Select feature group",
        options=["Numerical Features", "Categorical Features"],
        horizontal=True,
    )
    if stat_mode == "Numerical Features":
        num_df = df.select_dtypes(include="number")
        desc = num_df.describe().T
        desc["median"] = num_df.median()
        desc["skewness"] = num_df.skew()
        desc = desc[["count", "mean", "std", "min", "25%", "median", "75%", "max", "skewness"]].round(3)
        st.dataframe(desc, use_container_width=True, height=430)
    else:
        cat_df = df.select_dtypes(exclude="number")
        if cat_df.empty:
            st.info("No categorical columns detected.")
        else:
            cat_desc = cat_df.describe().T
            cat_desc["top_share_%"] = (cat_desc["freq"].astype(float) / len(df) * 100).round(2)
            st.dataframe(cat_desc, use_container_width=True, height=430)

# Tab 4: Missing Values
with tab4:
    missing_counts = df.isnull().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2)
    unknown_counts = pd.Series(
        {
            c: int((df[c].astype(str).str.lower() == "unknown").sum()) if df[c].dtype == "object" else 0
            for c in df.columns
        }
    )
    missing_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Missing (Null) Count": missing_counts.values,
            "Missing (%)": missing_pct.values,
            "'unknown' Label Count": unknown_counts.values,
            "'unknown' (%)": (unknown_counts.values / len(df) * 100).round(2),
        }
    )

    if int(missing_counts.sum()) == 0:
        st.success("✅ Zero null/missing values detected in `DATA/bank_marketing_cleaned.csv`.")
    else:
        st.warning(f"⚠️ Found {int(missing_counts.sum()):,} missing cells across the dataset.")

    st.dataframe(missing_df, use_container_width=True, height=420)

    unk_nonzero = missing_df[missing_df["'unknown' Label Count"] > 0].sort_values("'unknown' (%)", ascending=True)
    if not unk_nonzero.empty:
        fig_unk = px.bar(
            unk_nonzero,
            x="'unknown' (%)",
            y="Column",
            orientation="h",
            text=unk_nonzero["'unknown' (%)"].map(lambda v: f"{v:.2f}%"),
            color_discrete_sequence=[utils.PRIMARY_COLOR],
            title="Retained 'unknown' Category Share by Feature (%)",
        )
        fig_unk.update_traces(textposition="outside")
        utils.style_plotly_figure(fig_unk, height=340)
        st.plotly_chart(fig_unk, use_container_width=True, config=utils.PLOTLY_CONFIG)

# Tab 5: Duplicate Records
with tab5:
    dup_mask = df.duplicated(keep=False)
    n_dup_rows = int(df.duplicated().sum())

    m1, m2, m3 = st.columns(3)
    with m1:
        utils.render_kpi_card("Total Rows", f"{len(df):,}", "Cleaned records")
    with m2:
        utils.render_kpi_card("Duplicate Rows", f"{n_dup_rows:,}", "Exact row duplicates", accent=(n_dup_rows == 0))
    with m3:
        utils.render_kpi_card("Unique Rows", f"{len(df) - n_dup_rows:,}", f"{(1 - n_dup_rows / len(df)) * 100:.2f}% unique")

    st.markdown("")
    if n_dup_rows == 0:
        st.success("✅ No duplicate records found. Deduplication was successfully completed in the cleaning pipeline.")
    else:
        st.warning(f"Showing {int(dup_mask.sum()):,} rows involved in exact duplicates:")
        st.dataframe(df[dup_mask].head(100), use_container_width=True)
