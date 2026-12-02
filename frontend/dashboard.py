"""Interactive Streamlit Dashboard for Vantara Customer Behavior Prediction Platform (PRD Section 12.2)."""
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from api.database import CustomerPredictionRecord, SessionLocal, init_db
from api.main import MODEL_STATE, _load_artifacts, _upsert_predictions, score_dataframe
from src.utils.config import load_config

st.set_page_config(
    page_title="Vantara Customer Intelligence Platform",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def bootstrap_backend() -> None:
    """Initialize DB, load ML/DL/XAI artifacts once, and ensure predictions table is populated."""
    init_db()
    if not MODEL_STATE:
        _load_artifacts()
    db = SessionLocal()
    try:
        if db.query(CustomerPredictionRecord).count() == 0:
            feat_path = Path(load_config()["paths"]["processed_features"])
            df_all = pd.read_parquet(feat_path)
            scored = score_dataframe(df_all)
            _upsert_predictions(db, scored)
    finally:
        db.close()


@st.cache_data(ttl=60)
def load_predictions_df() -> pd.DataFrame:
    """Load persisted customer predictions from SQLAlchemy DB."""
    db = SessionLocal()
    try:
        rows = db.query(CustomerPredictionRecord).all()
        data = [
            {
                "customer_id": r.customer_id,
                "country": r.country,
                "recency_days": r.recency_days,
                "frequency": r.frequency,
                "monetary_total": r.monetary_total,
                "engagement_score": r.engagement_score,
                "churn_probability": r.churn_probability,
                "churn_predicted": r.churn_predicted,
                "risk_tier": r.risk_tier,
                "predicted_clv_90d": r.predicted_clv_90d,
                "segment_id": r.segment_id,
                "segment_label": r.segment_label,
                "anomaly_score": r.anomaly_score,
                "is_anomaly": r.is_anomaly,
                "plain_language_explanation": r.plain_language_explanation,
            }
            for r in rows
        ]
        df = pd.DataFrame(data)
        if not df.empty:
            df["value_tier"] = pd.qcut(
                df["monetary_total"].rank(method="first"),
                q=3,
                labels=["Low Value", "Mid Value", "High Value"],
            )
        return df
    finally:
        db.close()


@st.cache_data
def load_monthly_revenue() -> pd.DataFrame:
    """Aggregate monthly historical revenue."""
    interim_path = Path(load_config()["paths"]["interim_parquet"])
    tx = pd.read_parquet(interim_path, columns=["InvoiceDate", "LineTotal", "is_non_product"])
    tx = tx[~tx["is_non_product"]].copy()
    tx["month"] = tx["InvoiceDate"].dt.to_period("M").dt.to_timestamp()
    monthly = tx.groupby("month", as_index=False)["LineTotal"].sum().rename(columns={"LineTotal": "revenue"})
    return monthly.sort_values("month").reset_index(drop=True)


bootstrap_backend()
df_preds = load_predictions_df()

st.title("📊 Vantara Retail Solutions — Customer Behavior Prediction Platform")
st.caption("Churn Risk Scoring • 90-Day Lifetime Value • Behavioral Segmentation • SHAP Explainability")

st.sidebar.header("Segment & Portfolio Filters")
segments = ["All"] + sorted(df_preds["segment_label"].unique().tolist())
selected_seg = st.sidebar.selectbox("Customer Segment", segments)

top_countries = ["All"] + df_preds["country"].value_counts().head(12).index.tolist()
selected_country = st.sidebar.selectbox("Country", top_countries)

value_tiers = ["All", "High Value", "Mid Value", "Low Value"]
selected_tier = st.sidebar.selectbox("Value Tier", value_tiers)

filtered = df_preds.copy()
if selected_seg != "All":
    filtered = filtered[filtered["segment_label"] == selected_seg]
if selected_country != "All":
    filtered = filtered[filtered["country"] == selected_country]
if selected_tier != "All":
    filtered = filtered[filtered["value_tier"] == selected_tier]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Customers in View", f"{len(filtered):,}")
c2.metric("Predicted Churn Rate", f"{filtered['churn_predicted'].mean():.1%}" if len(filtered) else "0.0%")
c3.metric("Avg Churn Probability", f"{filtered['churn_probability'].mean():.1%}" if len(filtered) else "0.0%")
c4.metric("Projected 90d CLV Total", f"£{filtered['predicted_clv_90d'].sum():,.0f}")
c5.metric("Anomalous Accounts", f"{int(filtered['is_anomaly'].sum()):,}")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Customer Segmentation",
    "2. Churn Risk Leaderboard",
    "3. Revenue & Forecast",
    "4. Customer SHAP Explorer",
    "5. Batch CSV Scoring",
])

with tab1:
    st.subheader("Behavioral Customer Segments")
    col_a, col_b = st.columns(2)
    with col_a:
        seg_counts = filtered.groupby("segment_label", as_index=False).agg(
            customers=("customer_id", "count"),
            avg_churn=("churn_probability", "mean"),
            avg_clv=("predicted_clv_90d", "mean"),
        )
        fig_bar = px.bar(
            seg_counts,
            x="segment_label",
            y="customers",
            color="avg_churn",
            color_continuous_scale="RdYlGn_r",
            title="Customer Count & Churn Risk by Segment",
            labels={"segment_label": "Segment", "customers": "Customers", "avg_churn": "Avg Churn Prob"},
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_b:
        fig_scatter = px.scatter(
            filtered.sample(min(len(filtered), 1500), random_state=42) if len(filtered) else filtered,
            x="recency_days",
            y="monetary_total",
            color="segment_label",
            size="frequency",
            hover_data=["customer_id", "churn_probability", "predicted_clv_90d"],
            log_y=True,
            title="Recency vs. Historical Spend (Log Scale) by Segment",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.dataframe(seg_counts.round(3), use_container_width=True)

with tab2:
    st.subheader("Priority Retention Leaderboard (High-Value, High-Risk First)")
    leaderboard = filtered.copy()
    leaderboard["priority_score"] = (leaderboard["churn_probability"] * leaderboard["monetary_total"]).round(2)
    leaderboard = leaderboard.sort_values(["churn_predicted", "priority_score"], ascending=[False, False])

    display_cols = [
        "customer_id", "country", "segment_label", "risk_tier", "churn_probability",
        "monetary_total", "predicted_clv_90d", "recency_days", "frequency",
        "is_anomaly", "plain_language_explanation",
    ]
    st.dataframe(leaderboard[display_cols].head(100), use_container_width=True)

    csv_export = leaderboard[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Filtered Leaderboard (CSV)",
        data=csv_export,
        file_name="vantara_churn_leaderboard.csv",
        mime="text/csv",
    )

with tab3:
    st.subheader("Historical Monthly Revenue & 3-Month Linear Forecast")
    monthly = load_monthly_revenue()
    full_months = monthly.iloc[:-1].copy()
    x_idx = np.arange(len(full_months))
    slope, intercept = np.polyfit(x_idx, full_months["revenue"].values, 1)

    future_dates = pd.date_range(full_months["month"].max() + pd.offsets.MonthBegin(1), periods=3, freq="MS")
    future_x = np.arange(len(full_months), len(full_months) + 3)
    forecast_vals = intercept + slope * future_x

    fig_rev = go.Figure()
    fig_rev.add_trace(go.Scatter(
        x=full_months["month"], y=full_months["revenue"], mode="lines+markers", name="Historical Monthly Revenue"
    ))
    fig_rev.add_trace(go.Scatter(
        x=future_dates, y=forecast_vals, mode="lines+markers", line=dict(dash="dash", color="orange"), name="3-Month Forecast"
    ))
    fig_rev.update_layout(xaxis_title="Month", yaxis_title="Revenue (£)", height=450)
    st.plotly_chart(fig_rev, use_container_width=True)

with tab4:
    st.subheader("Individual Customer Explainability (SHAP)")
    cust_ids = sorted(df_preds["customer_id"].unique().tolist())
    selected_cid = st.selectbox("Search or Select Customer ID", cust_ids, index=0)

    feat_df = pd.read_parquet(load_config()["paths"]["processed_features"])
    row_df = feat_df[feat_df["Customer ID"] == selected_cid].iloc[[0]]
    exp_detail = MODEL_STATE["explainer"].explain_row(row_df)
    cust_row = df_preds[df_preds["customer_id"] == selected_cid].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Churn Probability", f"{exp_detail['churn_probability']:.1%}", delta=exp_detail["risk_tier"])
    m2.metric("Predicted 90d CLV", f"£{cust_row['predicted_clv_90d']:,.2f}")
    m3.metric("Segment", cust_row["segment_label"])
    m4.metric("Anomaly Flag", "⚠️ Anomaly" if cust_row["is_anomaly"] else "Normal")

    st.info(f"**Marketing Explanation:** {exp_detail['plain_language_explanation']}")

    drivers_df = pd.DataFrame(exp_detail["top_drivers"])
    fig_shap = px.bar(
        drivers_df,
        x="shap_value",
        y="label",
        orientation="h",
        color="direction",
        color_discrete_map={"increases_risk": "#d9534f", "decreases_risk": "#5cb85c"},
        title=f"Top SHAP Feature Contributions for Customer {selected_cid}",
    )
    st.plotly_chart(fig_shap, use_container_width=True)

with tab5:
    st.subheader("Ad-Hoc Batch CSV Scoring")
    st.write("Upload a CSV containing customer feature columns (`Customer ID`, `recency_days`, `frequency`, `monetary_total`, `engagement_score`, etc.).")
    uploaded = st.file_uploader("Upload Customer Features CSV", type=["csv"])
    if uploaded is not None:
        batch_in = pd.read_csv(uploaded)
        if "customer_id" in batch_in.columns and "Customer ID" not in batch_in.columns:
            batch_in = batch_in.rename(columns={"customer_id": "Customer ID"})
        scored_list = score_dataframe(batch_in)
        scored_out = pd.DataFrame(scored_list).drop(columns=["top_drivers"])
        st.success(f"Successfully scored {len(scored_out)} customer records!")
        st.dataframe(scored_out, use_container_width=True)
        st.download_button(
            "Download Batch Scoring Report (CSV)",
            data=scored_out.to_csv(index=False).encode("utf-8"),
            file_name="vantara_batch_predictions.csv",
            mime="text/csv",
        )