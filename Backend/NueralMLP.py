import os
import re
import glob
import pandas as pd
from pathlib import Path
from sklearn.neural_network import MLPRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# ======================
# Paths
# ======================
input_path = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\Dashboard CSV")
output_path = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\outputs")
output_path.mkdir(parents=True, exist_ok=True)

# ======================
# Step 1: Load all daily CSVs
# ======================
files = glob.glob(str(input_path / "*.csv"))

all_data = []
for file in files:
    # Extract date from filename (expects AQI_Bulletin_YYYYMMDD_clean.csv)
    match = re.search(r"(\d{8})", os.path.basename(file))
    if match:
        date = pd.to_datetime(match.group(1), format="%Y%m%d").date()
    else:
        continue

    df = pd.read_csv(file)
    df["Date"] = date
    all_data.append(df)

df_all = pd.concat(all_data, ignore_index=True)

# ======================
# Step 2: Cleaning
# ======================
df_all = df_all[["City", "AQI Category", "AQI Value", "Prominent Pollutant", "Stations", "Date"]]
df_all["AQI Value"] = pd.to_numeric(df_all["AQI Value"], errors="coerce")

# If AQI missing → fill with median per city, else global median
df_all["AQI Value"] = df_all.groupby("City")["AQI Value"].transform(
    lambda x: x.fillna(x.median())
).fillna(df_all["AQI Value"].median())

# Sort for lag features
df_all = df_all.sort_values(["City", "Date"]).reset_index(drop=True)

# ======================
# Step 3: Encode + Lag Features
# ======================
df_all["City_enc"] = df_all["City"].astype("category").cat.codes
df_all["Pollutant_enc"] = df_all["Prominent Pollutant"].astype("category").cat.codes

df_all["lag1"] = df_all.groupby("City")["AQI Value"].shift(1)
df_all["lag7"] = df_all.groupby("City")["AQI Value"].shift(7)
df_all["roll7"] = df_all.groupby("City")["AQI Value"].transform(lambda x: x.rolling(7, min_periods=1).mean())

# ======================
# Step 4: Prepare Features (with Imputation)
# ======================
features = ["City_enc", "Pollutant_enc", "Stations", "lag1", "lag7", "roll7"]
target = "AQI Value"

# Imputer for missing values
imputer = SimpleImputer(strategy="mean")
X = imputer.fit_transform(df_all[features])
y = df_all[target].values

# ======================
# Step 5: Train Neural Net
# ======================
model = MLPRegressor(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    max_iter=500,
    random_state=42
)
model.fit(X, y)

# ======================
# Step 5b: Model Performance on Training Data
# ======================
y_pred_train = model.predict(X)
mae = mean_absolute_error(y, y_pred_train)
rmse = np.sqrt(mean_squared_error(y, y_pred_train))

print(f"📊 Training MAE: {mae:.2f}")
print(f"📊 Training RMSE: {rmse:.2f}")

# ======================
# Step 6: Forecast Next 14 Days Iteratively
# ======================
last_date = df_all["Date"].max()
future_forecasts = []

# Get last known day per city
latest = df_all[df_all["Date"] == last_date].copy()

for step in range(1, 15):  # 1 to 14
    forecast_date = last_date + pd.Timedelta(days=step)

    # Build feature set for prediction
    X_future = imputer.transform(latest[features])
    y_future = model.predict(X_future)

    # Save forecast
    forecast_df = latest[["City", "Prominent Pollutant", "Stations"]].copy()
    forecast_df["AQI Value"] = y_future
    forecast_df["Date"] = forecast_date
    future_forecasts.append(forecast_df)

    # Update lags for next iteration
    latest["lag1"] = y_future
    latest["roll7"] = (latest["roll7"] * 6 + y_future) / 7
    latest["lag7"] = y_future  # simplified shift for iterative forecast

# Combine all forecasts
latest_forecasts = pd.concat(future_forecasts, ignore_index=True)

# ======================
# Step 7: Add Categories + Final Format
# ======================
def categorize_aqi(value):
    if value <= 50: return "Good"
    elif value <= 100: return "Satisfactory"
    elif value <= 200: return "Moderate"
    elif value <= 300: return "Poor"
    elif value <= 400: return "Very Poor"
    else: return "Severe"

latest_forecasts["AQI Category"] = latest_forecasts["AQI Value"].apply(categorize_aqi)

df_output = latest_forecasts[["City", "AQI Category", "AQI Value", "Prominent Pollutant", "Stations", "Date"]].copy()
df_output.reset_index(drop=True, inplace=True)
df_output.insert(0, "S.No", df_output.index + 1)

# Save
output_file = output_path / "forecast_mlp_14days.csv"
df_output.to_csv(output_file, index=False)

print(f"✅ 14-day forecast saved at: {output_file}")
print(df_output.head())
