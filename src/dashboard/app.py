"""
src/dashboard/app.py
Streamlit dashboard with 4 tabs:
  1. Forecast & Actuals
  2. Analytics (DOW, monthly, rolling)
  3. Model Performance (evaluation table + feature importance)
  4. Alerts (z-score anomaly detection)
"""

import os
import numpy as np
import pandas as pd
import requests
import yaml
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px


st.set_page_config(page_title="Demand Intelligence Dashboard", page_icon="📈", layout="wide")


@st.cache_resource
def _load_config():
    with open("config.yaml", "r") as fh:
        return yaml.safe_load(fh)


config = _load_config()
API_URL = os.getenv("API_URL", f"http://{config['api']['host']}:{config['api']['port']}")


# --- Sidebar ---
st.sidebar.title("Controls")
store = st.sidebar.number_input("Store Number", min_value=1, max_value=54, value=1)
family = st.sidebar.text_input("Product Family", value="GROCERY I").strip().upper()
horizon = st.sidebar.slider("Forecast Horizon (days)", 1, 60, 14)
model_choice = st.sidebar.selectbox("Model", ["lgbm", "prophet", "lstm", "ensemble"])
date_range = st.sidebar.date_input("Start Date", value=pd.Timestamp.now().date())
include_ci = st.sidebar.checkbox("Show Confidence Intervals", value=True)
actuals_days = st.sidebar.slider("Actuals lookback (days)", 7, 180, 60)


def fetch_forecast(store_nbr, fam, model, horizon_days, start, intervals):
    payload = {
        "store_nbr": store_nbr,
        "family": fam,
        "start_date": str(start),
        "horizon_days": horizon_days,
        "model": model,
        "include_intervals": intervals,
    }
    try:
        r = requests.post(f"{API_URL}/forecast", json=payload, timeout=30)
        if r.status_code == 200:
            return pd.DataFrame(r.json()["forecast"])
        st.error(f"API {r.status_code}: {r.text}")
    except Exception as e:
        st.error(f"Connection error: {e}")
    return pd.DataFrame()


def fetch_actuals(store_nbr, fam, days):
    try:
        r = requests.get(
            f"{API_URL}/actuals",
            params={"store_nbr": store_nbr, "family": fam, "days": days},
            timeout=15,
        )
        if r.status_code == 200:
            return pd.DataFrame(r.json())
    except Exception as e:
        st.warning(f"Could not fetch actuals: {e}")
    return pd.DataFrame()


def fetch_health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


# --- Header ---
st.title(f"Demand Forecast: Store {store} / {family}")

health = fetch_health()
if health.get("status") == "ok":
    st.sidebar.success(f"API connected. Models: {', '.join(health.get('loaded_models', []))}")
else:
    st.sidebar.warning("API not reachable")

actuals_df = fetch_actuals(store, family, actuals_days)
forecast_df = fetch_forecast(store, family, model_choice, horizon, date_range, include_ci)

if not forecast_df.empty:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Avg Forecast", f"{forecast_df['predicted_sales'].mean():.1f}")
    col2.metric("Max Forecast", f"{forecast_df['predicted_sales'].max():.1f}")
    col3.metric("Min Forecast", f"{forecast_df['predicted_sales'].min():.1f}")
    if not actuals_df.empty:
        col4.metric("Last Actual", f"{actuals_df['sales'].iloc[-1]:.1f}")


# --- Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(["Forecast", "Analytics", "Model Perf", "Alerts"])

with tab1:
    fig = go.Figure()
    if not actuals_df.empty:
        fig.add_trace(go.Scatter(
            x=actuals_df["date"], y=actuals_df["sales"],
            name="Actuals", line=dict(color="#3b82f6", width=2),
        ))
    if not forecast_df.empty:
        fig.add_trace(go.Scatter(
            x=forecast_df["date"], y=forecast_df["predicted_sales"],
            name="Forecast", line=dict(color="#f59e0b", width=2, dash="dash"),
        ))
        if include_ci and "upper_bound" in forecast_df.columns and forecast_df["upper_bound"].notna().any():
            fig.add_trace(go.Scatter(
                x=forecast_df["date"].tolist() + forecast_df["date"].tolist()[::-1],
                y=forecast_df["upper_bound"].tolist() + forecast_df["lower_bound"].tolist()[::-1],
                fill="toself", fillcolor="rgba(245,158,11,0.15)",
                line=dict(color="rgba(0,0,0,0)"), showlegend=True, name="95% CI",
            ))
    fig.update_layout(title="Sales Forecast Timeline", xaxis_title="Date",
                      yaxis_title="Sales", hovermode="x unified", template="plotly_white", height=500)
    st.plotly_chart(fig, use_container_width=True)

    if not forecast_df.empty:
        csv = forecast_df.to_csv(index=False)
        st.download_button("Download Forecast CSV", data=csv, file_name="forecast.csv", mime="text/csv")

with tab2:
    if actuals_df.empty:
        st.info("No actuals data available for analytics.")
    else:
        adf = actuals_df.copy()
        adf["date"] = pd.to_datetime(adf["date"])

        st.subheader("Day-of-Week Average Sales")
        adf["dow"] = adf["date"].dt.day_name()
        dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        dow_avg = adf.groupby("dow")["sales"].mean().reindex(dow_order).dropna()
        st.plotly_chart(
            px.bar(dow_avg, x=dow_avg.index, y="sales", color="sales",
                   color_continuous_scale="Viridis", title="Avg Sales by Day of Week"),
            use_container_width=True,
        )

        st.subheader("Monthly Average Sales")
        adf["month"] = adf["date"].dt.to_period("M").astype(str)
        monthly = adf.groupby("month")["sales"].mean()
        st.plotly_chart(px.line(monthly, x=monthly.index, y="sales", title="Monthly Trend"),
                        use_container_width=True)

        st.subheader("7-Day Rolling Average")
        adf = adf.sort_values("date")
        adf["rolling_7"] = adf["sales"].rolling(7, min_periods=1).mean()
        fig_roll = go.Figure()
        fig_roll.add_trace(go.Scatter(x=adf["date"], y=adf["sales"], name="Daily", opacity=0.4))
        fig_roll.add_trace(go.Scatter(x=adf["date"], y=adf["rolling_7"], name="7d Avg", line=dict(width=3)))
        fig_roll.update_layout(title="Rolling Average", template="plotly_white")
        st.plotly_chart(fig_roll, use_container_width=True)

with tab3:
    st.subheader("Evaluation Summary")
    eval_path = "evaluation/evaluation_summary.csv"
    if os.path.exists(eval_path):
        eval_df = pd.read_csv(eval_path)
        st.dataframe(
            eval_df.style.highlight_min(subset=["wape", "rmse", "mae"], color="#d4edda"),
            use_container_width=True,
        )
    else:
        st.info("No evaluation_summary.csv found. Train models with 'make train-all' first.")

    st.subheader("Feature Importance (LightGBM)")
    st.info("Feature importance is logged in MLflow. View it with 'make mlflow-ui'.")

with tab4:
    if actuals_df.empty:
        st.info("No actuals data for anomaly detection.")
    else:
        st.subheader("Z-Score Anomaly Detection")
        anom = actuals_df.copy()
        anom["date"] = pd.to_datetime(anom["date"])
        mean_s = anom["sales"].mean()
        std_s = anom["sales"].std()
        threshold = config.get("monitoring", {}).get("anomaly_zscore", 2.0)

        if std_s > 0:
            anom["zscore"] = (anom["sales"] - mean_s) / std_s
        else:
            anom["zscore"] = 0.0

        anom["is_anomaly"] = anom["zscore"].abs() > threshold

        fig_anom = go.Figure()
        normal = anom[~anom["is_anomaly"]]
        outliers = anom[anom["is_anomaly"]]

        fig_anom.add_trace(go.Scatter(
            x=normal["date"], y=normal["sales"], mode="markers",
            name="Normal", marker=dict(color="#3b82f6", size=5),
        ))
        fig_anom.add_trace(go.Scatter(
            x=outliers["date"], y=outliers["sales"], mode="markers",
            name="Anomaly", marker=dict(color="#ef4444", size=10, symbol="x"),
        ))
        fig_anom.update_layout(title=f"Anomalies (|z| > {threshold})", template="plotly_white")
        st.plotly_chart(fig_anom, use_container_width=True)

        if not outliers.empty:
            st.warning(f"{len(outliers)} anomalous data points detected")
            st.dataframe(outliers[["date", "sales", "zscore"]])
        else:
            st.success("No anomalies detected in the selected window.")
