import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import joblib
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb

# ======================
# Paths
# ======================
base_dir = Path(r"C:\Projects\Python\AQI Forecast")
data_file = base_dir / "Dashboard\Dashboard CSV\combined_data.csv"
model_file = base_dir / "Backend\Models\model_lgbm.pkl"
output_file = base_dir / "Dashboard\outputs\forecast_lgbm.csv"

# ======================
# Load Data
# ======================
df_all = pd.read_csv(data_file)
df_all["Date"] = pd.to_datetime(df_all["Date"], errors="coerce")
features = [c for c in df_all.columns if c not in ["City", "AQI Value", "AQI Category", "Prominent Pollutant", "Stations", "Date"]]
target = "AQI Value"

# ======================
# Train/Test Split
# ======================
train_df = df_all[df_all["Date"] < df_all["Date"].max() - pd.Timedelta(days=14)]
test_df = df_all[df_all["Date"] >= df_all["Date"].max() - pd.Timedelta(days=14)]

X_train, y_train = train_df[features], train_df[target]
X_test, y_test = test_df[features], test_df[target]

imputer = SimpleImputer(strategy="mean")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# ======================
# Model Training / Load
# ======================
if model_file.exists():
    model = joblib.load(model_file)
    print("ℹ️ Using existing LGBM model trained earlier")
else:
    model = lgb.LGBMRegressor(random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, model_file)
    print("✅ LGBM model trained and saved")

# ======================
# Validation (optional)
# ======================
val_pred = model.predict(X_test)
print(f"📊 Validation MAE: {mean_absolute_error(y_test, val_pred):.2f}")
print(f"📊 Validation RMSE: {mean_squared_error(y_test, val_pred, squared=False):.2f}")

# ======================
# Step 5.5: Backcast (Last 30 Days for Stack)
# ======================
backcast_days = 30
latest_date = df_all["Date"].max()
recent_mask = df_all["Date"] >= (latest_date - pd.Timedelta(days=backcast_days))
recent_df = df_all[recent_mask].copy()

X_recent = imputer.transform(recent_df[features])
y_recent_pred = model.predict(X_recent)

recent_forecasts = recent_df[["City", "Prominent Pollutant", "Stations", "Date"]].copy()
recent_forecasts["AQI Value"] = y_recent_pred

# ======================
# Step 6: Forecast Next 14 Days
# ======================
future_dates = [latest_date + timedelta(days=i) for i in range(1, 15)]
future_df = pd.DataFrame({
    "City": df_all["City"].unique().repeat(len(future_dates)),
    "Date": np.tile(future_dates, len(df_all["City"].unique()))
})
X_future = np.tile(imputer.transform(df_all[features].iloc[-len(future_dates):]), (len(df_all["City"].unique()), 1))
future_df["AQI Value"] = model.predict(X_future)

# ======================
# Combine Backcast + Forecast
# ======================
def categorize_aqi(aqi):
    if aqi <= 50: return "Good"
    if aqi <= 100: return "Satisfactory"
    if aqi <= 200: return "Moderate"
    if aqi <= 300: return "Poor"
    if aqi <= 400: return "Very Poor"
    return "Severe"

recent_forecasts["AQI Category"] = recent_forecasts["AQI Value"].apply(categorize_aqi)
future_df["AQI Category"] = future_df["AQI Value"].apply(categorize_aqi)

all_forecasts = pd.concat([recent_forecasts, future_df], ignore_index=True)
all_forecasts = all_forecasts[["City", "AQI Category", "AQI Value", "Prominent Pollutant", "Stations", "Date"]]
all_forecasts.insert(0, "S.No", all_forecasts.index + 1)
all_forecasts.to_csv(output_file, index=False)

print(f"✅ Forecast (past {backcast_days} + next 14 days) saved → {output_file}")
