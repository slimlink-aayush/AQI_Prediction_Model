# streamlit run "C:\Projects\Python\AQI Forecast\Frontend\New.py"
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import subprocess

# ======================
# Paths
# ======================
output_path = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\outputs")
ensemble_file = output_path / "forecast_ensemble_stacked.csv"
citywise_path = output_path / "citywise"

# ======================
# Helpers
# ======================
@st.cache_data
def load_ensemble():
    df = pd.read_csv(ensemble_file, parse_dates=["Date"])
    return df

@st.cache_data
def load_citywise(city_file: Path):
    df = pd.read_csv(city_file, parse_dates=["Date"])
    df["AQI"] = pd.to_numeric(df["AQI"], errors="coerce")
    return df

def clean_table(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate index/S.No and add fresh serial numbering."""
    df = df.copy()
    if "S.No" in df.columns:
        df = df.drop(columns=["S.No"])
    df = df.reset_index(drop=True)
    df.insert(0, "S.No", df.index + 1)
    return df

# ======================
# Retrain Button (top-right corner)
# ======================
st.markdown(
    """
    <style>
    .stButton>button {
        float: right;
        margin-top: -50px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

if st.button("🔄 Retrain Models with Live Data"):
    with st.spinner("Downloading, cleaning, and retraining models... Please wait ⏳"):
        try:
            scripts = [
                r"C:\Programs\AQI Forecast\Backend\Download and Data cleaning.py",
                r"C:\Programs\AQI Forecast\Backend\XGB.py",
                r"C:\Programs\AQI Forecast\Backend\Catboost.py",
                r"C:\Programs\AQI Forecast\Backend\HGBM.py",
                r"C:\Programs\AQI Forecast\Backend\LGBM.py",
                r"C:\Programs\AQI Forecast\Backend\RandomForestRegressor.py",
                r"C:\Programs\AQI Forecast\Backend\Ensemble(Stack).py",
            ]
            for script in scripts:
                st.info(f"Running {script} ...")
                subprocess.run(["python", script], check=True)

            st.cache_data.clear()
            st.success("✅ Retraining complete! Models and ensemble updated.")
            st.toast("Refreshing dashboard with updated forecasts...", icon="🔄")
            st.rerun()

        except subprocess.CalledProcessError as e:
            st.error(f"❌ Error while running {script}: {e}")

# ======================
# Sidebar Navigation
# ======================
st.sidebar.title("🌍 AQI Forecast Dashboard")
page = st.sidebar.radio("Go to", ["Forecast Dashboard", "Citywise Data", "Daily Change Analysis"])

# ======================
# Page 1 - Forecast Dashboard
# ======================
if page == "Forecast Dashboard":
    df = load_ensemble()

    city = st.sidebar.selectbox("Select City", sorted(df["City"].unique()))
    date_range = st.sidebar.date_input("Select Date Range", [df["Date"].min(), df["Date"].max()])

    filtered_df = df[
        (df["City"] == city)
        & (df["Date"] >= pd.to_datetime(date_range[0]))
        & (df["Date"] <= pd.to_datetime(date_range[-1]))
    ].sort_values("Date")

    st.title("📈 AQI Forecast Dashboard")
    st.markdown(f"### City: **{city}**")

    # AQI Trend Plot
    fig = px.line(
        filtered_df,
        x="Date",
        y="AQI Value",
        color="AQI Category",
        title=f"AQI Forecast Trend for {city}",
        markers=True,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Latest AQI
    latest = filtered_df.sort_values("Date").iloc[-1]
    st.metric("Latest Forecasted AQI", f"{latest['AQI Value']:.0f}", latest["AQI Category"])

    # Table
    st.subheader("📊 Forecast Data")
    st.dataframe(clean_table(filtered_df))

    # Download Option
    st.download_button(
        "Download Forecast Data",
        filtered_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{city}_forecast.csv",
        mime="text/csv",
    )

# ======================
# Page 2 - Citywise Data
# ======================
elif page == "Citywise Data":
    st.title("🏙️ Citywise Historical + Predicted AQI")

    city_files = sorted(citywise_path.glob("*_AQI.csv"))
    city_map = {f.stem.replace("_AQI", ""): f for f in city_files}

    city_choice = st.selectbox("Select City", list(city_map.keys()))
    df_city = load_citywise(city_map[city_choice]).sort_values("Date")

    # Graph
    fig = px.line(
        df_city,
        x="Date",
        y="AQI",
        title=f"Historical AQI Data for {city_choice}",
        markers=True,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Show last 7 days and next 14 days if available
    today = df_city["Date"].max()
    last_week = df_city[df_city["Date"] >= (today - pd.Timedelta(days=7))]
    next_two_weeks = df_city[df_city["Date"] > today]

    display_df = pd.concat([last_week, next_two_weeks]).sort_values("Date")

    st.subheader("📊 Last 1 Week + Next 2 Weeks")
    st.dataframe(clean_table(display_df))

# ======================
# Page 3 - Daily Change Analysis
# ======================
elif page == "Daily Change Analysis":
    st.title("📊 Daily AQI Change Analysis")

    city_files = sorted(citywise_path.glob("*_AQI.csv"))
    city_map = {f.stem.replace("_AQI", ""): f for f in city_files}

    city_choice = st.selectbox("Select City", list(city_map.keys()))
    df_city = load_citywise(city_map[city_choice]).sort_values("Date")

    date_range = st.date_input("Select Date Range", [df_city["Date"].min(), df_city["Date"].max()])

    filtered_df = df_city[
        (df_city["Date"] >= pd.to_datetime(date_range[0]))
        & (df_city["Date"] <= pd.to_datetime(date_range[-1]))
    ].sort_values("Date")

    # Calculate % change vs previous day
    filtered_df["% Change"] = filtered_df["AQI"].pct_change() * 100
    filtered_df["% Change"] = filtered_df["% Change"].round(2)

    st.subheader("📊 AQI with Daily Change (%)")
    st.dataframe(clean_table(filtered_df))
