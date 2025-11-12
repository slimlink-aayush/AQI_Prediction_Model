#streamlit run C:\Programs\AQI Forecast\Frontend\Frontend.py
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# ======================
# Paths
# ======================
output_path = Path(r"C:\Programs\AQI Forecast\Dashboard\outputs")
ensemble_file = output_path / "forecast_ensemble_stacked.csv"

# ======================
# Load Data
# ======================
@st.cache_data
def load_data():
    df = pd.read_csv(ensemble_file, parse_dates=["Date"])
    return df

df = load_data()

# ======================
# Sidebar
# ======================
st.sidebar.title("AQI Forecast Dashboard")
city = st.sidebar.selectbox("Select City", sorted(df["City"].unique()))
date_range = st.sidebar.date_input(
    "Select Date Range",
    [df["Date"].min(), df["Date"].max()]
)

# ======================
# Filtered Data
# ======================
filtered_df = df[(df["City"] == city) &
                 (df["Date"] >= pd.to_datetime(date_range[0])) &
                 (df["Date"] <= pd.to_datetime(date_range[-1]))]

# ======================
# Dashboard Title
# ======================
st.title("🌍 Air Quality Index (AQI) Forecast Dashboard")
st.markdown(f"### City: **{city}**")

# ======================
# AQI Trend Plot
# ======================
fig = px.line(
    filtered_df,
    x="Date",
    y="AQI Value",
    color="AQI Category",
    title=f"AQI Forecast Trend for {city}",
    markers=True
)
st.plotly_chart(fig, use_container_width=True)

# ======================
# Latest AQI
# ======================
latest = filtered_df.sort_values("Date").iloc[-1]
st.metric("Latest Forecasted AQI", f"{latest['AQI Value']:.0f}", latest["AQI Category"])

# ======================
# Data Table
# ======================
st.subheader("📊 Forecast Data")
st.dataframe(filtered_df)

# ======================
# Download Option
# ======================
st.download_button(
    "Download Forecast Data",
    filtered_df.to_csv(index=False).encode("utf-8"),
    file_name=f"{city}_forecast.csv",
    mime="text/csv"
)
