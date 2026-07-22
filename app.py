"""
app.py
------
Streamlit dashboard for the Retail Sales Intelligence Platform.

Run: streamlit run app.py
"""
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from src.anomaly_detection import run as run_anomaly_detection
from src.cohort_analysis import build_cohort_retention
from src.forecasting import load_daily_revenue, run_prophet
from src.rfm_segmentation import build_rfm_table, segment_customers

DB_PATH = Path(__file__).resolve().parent / "data" / "warehouse.db"

st.set_page_config(page_title="Retail Sales Intelligence Platform", layout="wide")


@st.cache_data
def get_conn_data(query: str) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(query, conn, parse_dates=["order_date"] if "order_date" in query else None)
    conn.close()
    return df


@st.cache_data
def cached_daily_revenue():
    return load_daily_revenue()


@st.cache_data
def cached_rfm():
    rfm = build_rfm_table()
    rfm, meta = segment_customers(rfm)
    return rfm, meta


@st.cache_data
def cached_cohort():
    return build_cohort_retention()


@st.cache_data
def cached_anomalies():
    return run_anomaly_detection()


@st.cache_resource
def cached_forecast(_daily):
    forecast, _ = run_prophet(_daily, periods=30)
    return forecast


st.title("📊 Retail Sales Intelligence Platform")
st.caption(
    "End-to-end analytics on 55K+ synthetic retail transactions — ETL, advanced SQL, "
    "RFM segmentation, cohort retention, revenue forecasting, and anomaly detection."
)

txns = get_conn_data("SELECT * FROM fact_transactions")

# ---- KPI row ----
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Revenue", f"${txns['revenue'].sum():,.0f}")
col2.metric("Total Orders", f"{txns['order_id'].nunique():,}")
col3.metric("Active Customers", f"{txns['customer_id'].nunique():,}")
col4.metric("Avg Order Value", f"${txns['revenue'].sum() / txns['order_id'].nunique():,.2f}")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs(
    ["📈 Revenue & Forecast", "🎯 Customer Segments (RFM)", "🔁 Cohort Retention", "⚠️ Anomalies"]
)

with tab1:
    daily = cached_daily_revenue()
    forecast = cached_forecast(daily)

    hist = daily.rename(columns={"ds": "date", "y": "revenue"})
    fut = forecast.tail(30).rename(columns={"ds": "date", "yhat": "revenue"})
    fut["type"] = "Forecast"
    hist["type"] = "Actual"

    chart_df = pd.concat([
        hist[["date", "revenue", "type"]],
        fut[["date", "revenue", "type"]],
    ])
    st.subheader("Daily Revenue — History + 30-Day Forecast")
    st.line_chart(chart_df.pivot(index="date", columns="type", values="revenue"))
    st.caption(
        "Forecast generated with Prophet (yearly + weekly seasonality). "
        "See README for the Prophet vs. Holt-Winters benchmark and why Prophet was/wasn't the final choice."
    )

with tab2:
    rfm, meta = cached_rfm()
    st.subheader(f"Customer Segments — K-Means (k={meta['k']}, chosen via elbow method)")

    seg_summary = rfm.groupby("segment").agg(
        customers=("customer_id", "count"),
        avg_recency_days=("recency_days", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
    ).round(1).sort_values("avg_monetary", ascending=False)
    st.dataframe(seg_summary, use_container_width=True)

    st.bar_chart(rfm["segment"].value_counts())

with tab3:
    st.subheader("Monthly Cohort Retention (%)")
    retention = cached_cohort()
    st.dataframe(
        retention.style.background_gradient(cmap="Blues", axis=None).format("{:.0f}"),
        use_container_width=True,
    )
    st.caption("Rows = signup cohort month. Columns = months since first purchase.")

with tab4:
    st.subheader("Revenue Anomalies")
    daily_flagged = cached_anomalies()
    st.line_chart(daily_flagged.set_index("date")["revenue"])
    anomalies = daily_flagged[daily_flagged["anomaly"]]
    st.write(f"**{len(anomalies)} confirmed anomalies** (both z-score and Isolation Forest agree):")
    st.dataframe(anomalies[["date", "revenue"]], use_container_width=True)
    st.caption(
        "Note: the injected March 2025 supply-chain outage was caught by Isolation Forest but "
        "missed by the rolling z-score method — its 14-day window self-contaminates during a "
        "sustained dip, dragging the rolling mean down with it. See README for detail."
    )
