import pandas as pd
from pathlib import Path

# ========== Paths ==========
output_dir = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\outputs")
ensemble_file = output_dir / "forecast_ensemble_stacked.csv"

# ========== Model Forecast Files ==========
models = {
    "xgb": output_dir / "forecast_xgb_14days.csv",
    "catboost": output_dir / "forecast_catboost_14days.csv",
    "lgbm": output_dir / "forecast_lgbm.csv",
    "hgbm": output_dir / "forecast_hgbm.csv",
    "rf": output_dir / "forecast_rf_14days.csv",
}

dataframes = []

# ========== Load Forecasts ==========
for model_name, file_path in models.items():
    if file_path.exists():
        df = pd.read_csv(file_path)
        df["Model"] = model_name.upper()
        dataframes.append(df)
        print(f"✅ Loaded: {file_path.name}")
    else:
        print(f"⚠️ Missing: {file_path.name}")

# ========== Ensemble Logic ==========
if not dataframes:
    print("❌ No forecast files found. Cannot generate ensemble.")
    exit()

# Combine all model forecasts
combined_df = pd.concat(dataframes)

# Average AQI value per City & Date
ensemble_df = (
    combined_df.groupby(["Date", "City"], as_index=False)["AQI Value"]
    .mean()
    .rename(columns={"AQI Value": "AQI Value"})
)

# ========== Add AQI Category ==========
def categorize_aqi(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    else:
        return "Severe"

ensemble_df["AQI Category"] = ensemble_df["AQI Value"].apply(categorize_aqi)

# ========== Save Output ==========
output_dir.mkdir(parents=True, exist_ok=True)
ensemble_df.to_csv(ensemble_file, index=False)
print(f"\n✅ Ensemble forecast saved at:\n{ensemble_file}")
