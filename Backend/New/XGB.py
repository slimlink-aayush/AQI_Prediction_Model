import pandas as pd
import numpy as np
from datetime import timedelta
from pathlib import Path
from xgboost import XGBRegressor
from sklearn.impute import SimpleImputer
import joblib
import warnings
warnings.filterwarnings("ignore")

# =========================
# PATHS
# =========================
base_dir = Path(r"C:/Projects/Python/AQI Forecast")
data_dir = base_dir / "Dashboard/Dashboard CSV"
combined_file = data_dir / "combined_data.csv"

output_dir = base_dir / "Backend/New/outputs"
model_folder = base_dir / "Backend/New/models"
output_dir.mkdir(parents=True, exist_ok=True)
model_folder.mkdir(parents=True, exist_ok=True)

forecast_output = output_dir / "forecast_xgb_14days.csv"

# =========================
# LOAD DATASET
# =========================
print("📥 Loading combined_data.csv ...")
if not combined_file.exists():
    raise FileNotFoundError("❌ combined_data.csv not found. Please generate it first.")

df = pd.read_csv(combined_file)
if "Date" not in df.columns:
    raise ValueError("❌ 'Date' column missing in dataset.")

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df['City'] = df['City'].astype(str).str.strip().str.replace(r'[\r\n]+', '', regex=True)

if "AQI Value" not in df.columns:
    raise ValueError("❌ Missing 'AQI Value' column in dataset")

# =========================
# FORECAST PER CITY
# =========================
results = []
city_list = sorted(df["City"].unique())

for city in city_list:
    print(f"\n🏙️ Processing city: {city}")

    city_df = df[df["City"] == city].sort_values("Date").copy()

    # Skip if insufficient data
    if city_df.shape[0] < 30:
        print(f"⚠️ Skipping {city} — not enough data.")
        continue

    # Clean and sanitize city name for filenames
    clean_city = (
        str(city)
        .replace("\r", "")
        .replace("\n", "")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(" ", "_")
        .strip()
    )

    # Create lag features
    for lag in range(1, 8):
        city_df[f"lag_{lag}"] = city_df["AQI Value"].shift(lag)
    city_df.dropna(inplace=True)

    if city_df.shape[0] < 30:
        print(f"⚠️ Skipping {city} — insufficient lag data.")
        continue

    # Prepare training and forecasting data
    X = city_df[[f"lag_{i}" for i in range(1, 8)]]
    y = city_df["AQI Value"]

    imputer = SimpleImputer(strategy="mean")
    X = imputer.fit_transform(X)

    X_train, y_train = X[:-14], y[:-14]
    X_test, y_test = X[-14:], y[-14:]

    # Train model
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, model_folder / f"{clean_city}_xgb_model.pkl")

    # Generate next 14-day forecast
    last_known = city_df["AQI Value"].values[-7:].tolist()
    latest_date = city_df["Date"].max()
    future_dates = [latest_date + timedelta(days=i) for i in range(1, 15)]

    preds = []
    for _ in range(14):
        X_input = np.array(last_known[-7:]).reshape(1, -1)
        pred = model.predict(X_input)[0]
        preds.append(pred)
        last_known.append(pred)

    # Collect forecast results
    city_forecast = pd.DataFrame({
        "City": city,
        "Date": future_dates,
        "AQI Value": preds
    })
    results.append(city_forecast)

# =========================
# FINAL OUTPUT
# =========================
if results:
    forecast_df = pd.concat(results, ignore_index=True)
    forecast_df.insert(0, "S.No", range(1, len(forecast_df) + 1))
    forecast_df = forecast_df[["S.No", "City", "AQI Value", "Date"]]
    forecast_df.to_csv(forecast_output, index=False)
    print(f"\n✅ Forecast saved → {forecast_output}")
else:
    print("\n⚠️ No forecasts generated.")
