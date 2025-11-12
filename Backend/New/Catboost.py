from catboost import CatBoostRegressor
import pandas as pd, numpy as np
from datetime import timedelta
from pathlib import Path
from sklearn.impute import SimpleImputer
import joblib

base_dir = Path(r"C:\Projects\Python\AQI Forecast")
data_file = base_dir / "Dashboard\Dashboard CSV\combined_data.csv"
model_file = base_dir / "Backend\Models\model_catboost.pkl"
output_file = base_dir / "Dashboard\outputs\forecast_catboost_14days.csv"

df_all = pd.read_csv(data_file)
df_all["Date"] = pd.to_datetime(df_all["Date"], errors="coerce")
features = [c for c in df_all.columns if c not in ["City", "AQI Value", "AQI Category", "Prominent Pollutant", "Stations", "Date"]]
target = "AQI Value"

imputer = SimpleImputer(strategy="mean")
X = imputer.fit_transform(df_all[features])
y = df_all[target]

if model_file.exists():
    model = joblib.load(model_file)
    print("ℹ️ Using existing CatBoost model")
else:
    model = CatBoostRegressor(verbose=False, random_state=42)
    model.fit(X, y)
    joblib.dump(model, model_file)
    print("✅ CatBoost trained")

backcast_days = 30
latest_date = df_all["Date"].max()
recent_df = df_all[df_all["Date"] >= (latest_date - pd.Timedelta(days=backcast_days))].copy()
X_recent = imputer.transform(recent_df[features])
recent_df["AQI Value"] = model.predict(X_recent)

future_dates = [latest_date + timedelta(days=i) for i in range(1, 15)]
future_df = pd.DataFrame({
    "City": df_all["City"].unique().repeat(len(future_dates)),
    "Date": np.tile(future_dates, len(df_all["City"].unique()))
})
X_future = np.tile(imputer.transform(df_all[features].iloc[-len(future_dates):]), (len(df_all["City"].unique()), 1))
future_df["AQI Value"] = model.predict(X_future)

def categorize_aqi(aqi):
    if aqi <= 50: return "Good"
    if aqi <= 100: return "Satisfactory"
    if aqi <= 200: return "Moderate"
    if aqi <= 300: return "Poor"
    if aqi <= 400: return "Very Poor"
    return "Severe"

recent_df["AQI Category"] = recent_df["AQI Value"].apply(categorize_aqi)
future_df["AQI Category"] = future_df["AQI Value"].apply(categorize_aqi)

all_forecasts = pd.concat([recent_df, future_df], ignore_index=True)
all_forecasts = all_forecasts[["City","AQI Category","AQI Value","Prominent Pollutant","Stations","Date"]]
all_forecasts.insert(0,"S.No",all_forecasts.index+1)
all_forecasts.to_csv(output_file,index=False)
print(f"✅ Forecast (past {backcast_days} + next 14 days) saved → {output_file}")
