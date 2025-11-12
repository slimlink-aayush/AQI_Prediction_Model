"""
AQI Forecast Dashboard
----------------------
Displays:
1. 14-day predicted AQI (city-wise)
2. Historical AQI trends with date-range selection
"""

import re
from pathlib import Path
import pandas as pd
from datetime import datetime

from dash import Dash, dcc, html, Input, Output
import plotly.express as px

# -------------------------------------------------------------------
# 🔧 Paths (update these if needed)
# -------------------------------------------------------------------
DATA_PROCESSED = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\Dashboard CSV")
DATA_FORECASTS = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\outputs")

# -------------------------------------------------------------------
# 🧠 Data Loading Functions
# -------------------------------------------------------------------

def load_forecast_data():
    """Load the latest 14-day forecast CSV."""
    files = sorted(DATA_FORECASTS.glob("AQI_14day_forecast_*.csv"))
    if not files:
        raise FileNotFoundError("No forecast files found!")

    latest = files[-1]
    print(f"📈 Using forecast file: {latest.name}")
    df = pd.read_csv(latest)

    # Ensure Date is datetime
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Keep only relevant columns
    df = df[["City", "Date", "AQI Value", "AQI Category"]].dropna()
    return df


def load_historical_data():
    """Load all cleaned daily AQI CSVs and extract date from filenames."""
    files = sorted(DATA_PROCESSED.glob("AQI_Bulletin_*_clean.csv"))
    if not files:
        raise FileNotFoundError("No historical AQI files found!")

    all_data = []
    for f in files:
        # Extract YYYYMMDD from filename
        match = re.search(r"(\d{8})", f.name)
        if not match:
            print(f"⚠️ Skipping {f.name}: no date in filename.")
            continue
        file_date = pd.to_datetime(match.group(1), format="%Y%m%d")

        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"⚠️ Skipping {f.name}: {e}")
            continue

        # Must contain these columns
        if not {"City", "AQI Value"}.issubset(df.columns):
            print(f"⚠️ Skipping {f.name}: missing required columns.")
            continue

        df["Date"] = file_date
        all_data.append(df[["City", "AQI Value", "Date"]])

    if not all_data:
        raise RuntimeError("No valid historical CSVs found.")

    df_all = pd.concat(all_data, ignore_index=True)
    df_all["Date"] = pd.to_datetime(df_all["Date"])
    print(f"✅ Loaded {len(files)} historical files.")
    return df_all


# -------------------------------------------------------------------
# 📥 Load data at startup
# -------------------------------------------------------------------
df_forecast = load_forecast_data()
df_hist = load_historical_data()

cities = sorted(df_forecast["City"].unique())

# -------------------------------------------------------------------
# 🖥️ Dash App Layout
# -------------------------------------------------------------------
app = Dash(__name__, title="AQI Forecast Dashboard")

app.layout = html.Div(
    style={"fontFamily": "Segoe UI, sans-serif", "margin": "20px"},
    children=[
        html.H1("🌤️ Air Quality Index (AQI) Dashboard", style={"textAlign": "center"}),

        html.Hr(),

        # ---------------- Forecast Section ----------------
        html.Div([
            html.H2("🔮 14-Day AQI Forecast"),
            html.Label("Select City:", style={"fontWeight": "bold"}),
            dcc.Dropdown(
                id="forecast-city",
                options=[{"label": c, "value": c} for c in cities],
                value=cities[0],
                clearable=False,
                style={"width": "300px"}
            ),
            dcc.Graph(id="forecast-graph")
        ], style={"marginBottom": "50px"}),

        html.Hr(),

        # ---------------- Historical Section ----------------
        html.Div([
            html.H2("📊 Historical AQI Trends"),
            html.Label("Select City:", style={"fontWeight": "bold"}),
            dcc.Dropdown(
                id="hist-city",
                options=[{"label": c, "value": c} for c in sorted(df_hist["City"].unique())],
                value=sorted(df_hist["City"].unique())[0],
                clearable=False,
                style={"width": "300px"}
            ),
            html.Label("Select Date Range:", style={"fontWeight": "bold", "marginTop": "10px"}),
            dcc.DatePickerRange(
                id="hist-date-range",
                start_date=df_hist["Date"].min().date(),
                end_date=df_hist["Date"].max().date(),
                display_format="YYYY-MM-DD",
                style={"marginBottom": "20px"}
            ),
            dcc.Graph(id="hist-graph")
        ])
    ]
)

# -------------------------------------------------------------------
# 🔁 Callbacks
# -------------------------------------------------------------------

@app.callback(
    Output("forecast-graph", "figure"),
    Input("forecast-city", "value")
)
def update_forecast_graph(city):
    """Update 14-day forecast chart for selected city."""
    dff = df_forecast[df_forecast["City"] == city]
    fig = px.line(
        dff,
        x="Date",
        y="AQI Value",
        title=f"14-Day Predicted AQI for {city}",
        markers=True,
        color_discrete_sequence=["#1f77b4"]
    )
    fig.update_traces(mode="lines+markers")
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="AQI Value",
        template="plotly_white"
    )
    return fig


@app.callback(
    Output("hist-graph", "figure"),
    Input("hist-city", "value"),
    Input("hist-date-range", "start_date"),
    Input("hist-date-range", "end_date")
)
def update_hist_graph(city, start_date, end_date):
    """Update historical AQI trend chart."""
    dff = df_hist[(df_hist["City"] == city)]
    dff = dff[(dff["Date"] >= pd.to_datetime(start_date)) &
              (dff["Date"] <= pd.to_datetime(end_date))]

    fig = px.line(
        dff,
        x="Date",
        y="AQI Value",
        title=f"AQI Trend for {city}",
        color_discrete_sequence=["#ff7f0e"]
    )
    fig.update_traces(mode="lines+markers")
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="AQI Value",
        template="plotly_white"
    )
    return fig

# -------------------------------------------------------------------
# 🚀 Run App
# -------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
