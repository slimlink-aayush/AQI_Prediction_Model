import os
import re
import glob
import warnings
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import tabula
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
import optuna

warnings.filterwarnings("ignore")

# ---------------- Paths ---------------- #
pdf_folder = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\Dashboard PDF")
csv_folder = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\Dashboard CSV")
output_path = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\outputs")

for p in [pdf_folder, csv_folder, output_path]:
    p.mkdir(parents=True, exist_ok=True)

# ---------------- PDF Downloader ---------------- #
def download_pdf(pdf_url, save_path):
    try:
        response = requests.get(pdf_url, timeout=15, verify=False)
        if response.status_code == 200 and response.headers.get("Content-Type") == "application/pdf":
            with open(save_path, 'wb') as f:
                f.write(response.content)
            print(f"✅ Downloaded: {save_path}")
            return True
        else:
            print(f"⚠️ No PDF for {os.path.basename(save_path)} (status {response.status_code})")
            return False
    except Exception as e:
        print(f"❌ Error downloading {pdf_url}: {e}")
        return False

# ---------------- Data Cleaner ---------------- #
def clean_aqi_df(df_raw, output_clean_path, file_date):
    try:
        expected_cols = ["S.No", "City", "AQI Category", "AQI Value", "Prominent Pollutant", "Stations"]
        df_raw.columns = expected_cols[:len(df_raw.columns)]
        df_raw = df_raw.dropna(how="all").reset_index(drop=True)
        df_raw = df_raw[df_raw["City"] != "City"]

        cleaned_rows = []
        i = 0
        while i < len(df_raw):
            row = df_raw.iloc[i].copy()
            if pd.isna(row["City"]) and pd.isna(row["AQI Value"]):
                i += 1
                continue
            if i + 1 < len(df_raw) and pd.isna(df_raw.iloc[i + 1]["S.No"]):
                row["Prominent Pollutant"] = str(row["Prominent Pollutant"]) + str(df_raw.iloc[i + 1]["Prominent Pollutant"])
                if not pd.isna(df_raw.iloc[i + 1]["Stations"]):
                    row["Stations"] = df_raw.iloc[i + 1]["Stations"]
                i += 2
            else:
                i += 1
            cleaned_rows.append(row)

        df_clean = pd.DataFrame(cleaned_rows).reset_index(drop=True)
        df_clean["S.No"] = pd.to_numeric(df_clean["S.No"], errors="coerce").astype("Int64")
        df_clean["AQI Value"] = pd.to_numeric(df_clean["AQI Value"], errors="coerce")
        df_clean["Stations"] = pd.to_numeric(df_clean["Stations"], errors="coerce").astype("Int64")
        df_clean = df_clean.dropna(subset=["City", "AQI Category", "AQI Value"])
        df_clean["City"] = df_clean["City"].str.strip()
        df_clean["AQI Category"] = df_clean["AQI Category"].str.strip()
        df_clean["Prominent Pollutant"] = df_clean["Prominent Pollutant"].astype(str).str.replace(" ", "", regex=False)

        formatted_date = datetime.strptime(file_date, "%Y%m%d").strftime("%d-%m-%Y")
        df_clean["Date"] = formatted_date

        df_clean.to_csv(output_clean_path, index=False)
        print(f"   ✅ Cleaned data saved: {output_clean_path}")
    except Exception as e:
        print(f"   ❌ Error cleaning {output_clean_path}: {e}")

# ---------------- Download & Clean PDFs ---------------- #
start_date = datetime(2025, 11, 1)
end_date = datetime.today()
current_date = start_date

while current_date <= end_date:
    date_str = current_date.strftime("%Y%m%d")
    pdf_url = f"https://cpcb.nic.in/upload/Downloads/AQI_Bulletin_{date_str}.pdf"
    pdf_path = pdf_folder / f"AQI_Bulletin_{date_str}.pdf"
    csv_path = csv_folder / f"AQI_Bulletin_{date_str}_clean.csv"

    print(f"\n📅 Processing date: {date_str}")
    if not pdf_path.exists():
        download_pdf(pdf_url, pdf_path)
    if pdf_path.exists() and not csv_path.exists():
        try:
            tables = tabula.read_pdf(str(pdf_path), pages="all", multiple_tables=False)
            if tables:
                clean_aqi_df(tables[0], csv_path, date_str)
            else:
                print(f"   ❌ No table found in {pdf_path}")
        except Exception as e:
            print(f"❌ Error processing {pdf_path}: {e}")
    current_date += timedelta(days=1)

# ---------------- Load & Prepare Data ---------------- #
files = glob.glob(str(csv_folder / "*.csv"))
all_data = []
for file in files:
    match = re.search(r"(\d{8})", os.path.basename(file))
    if match:
        date = pd.to_datetime(match.group(1), format="%Y%m%d").date()
        df = pd.read_csv(file)
        df["Date"] = date
        all_data.append(df)

if not all_data:
    raise FileNotFoundError("❌ No CSV files found!")

df_all = pd.concat(all_data, ignore_index=True)
df_all = df_all[["City", "AQI Category", "AQI Value", "Prominent Pollutant", "Stations", "Date"]]
df_all["AQI Value"] = pd.to_numeric(df_all["AQI Value"], errors="coerce")
df_all["AQI Value"] = df_all.groupby("City")["AQI Value"].transform(lambda x: x.fillna(x.median())).fillna(df_all["AQI Value"].median())
df_all = df_all.sort_values(["City", "Date"]).reset_index(drop=True)

# ---------------- Features ---------------- #
df_all["City_enc"] = df_all["City"].astype("category").cat.codes
df_all["Pollutant_enc"] = df_all["Prominent Pollutant"].astype("category").cat.codes
df_all["lag1"] = df_all.groupby("City")["AQI Value"].shift(1)
df_all["lag7"] = df_all.groupby("City")["AQI Value"].shift(7)
df_all["roll7"] = df_all.groupby("City")["AQI Value"].transform(lambda x: x.rolling(7, min_periods=1).mean())

features = ["City_enc", "Pollutant_enc", "Stations", "lag1", "lag7", "roll7"]
target = "AQI Value"

imputer = SimpleImputer(strategy="mean")
X_all = imputer.fit_transform(df_all[features])
y_all = df_all[target].values

# Validation split (last 30 days per city)
val_mask = df_all.groupby("City")["Date"].transform(lambda x: x >= x.max() - pd.Timedelta(days=30))
X_train, y_train = X_all[~val_mask], y_all[~val_mask]
X_val, y_val     = X_all[val_mask],   y_all[val_mask]
df_val = df_all[val_mask].reset_index(drop=True)  # for city-specific MAE

# ---------------- AQI Categorization ---------------- #
def categorize_aqi(v):
    if v <= 50: return "Good"
    elif v <= 100: return "Satisfactory"
    elif v <= 200: return "Moderate"
    elif v <= 300: return "Poor"
    elif v <= 400: return "Very Poor"
    else: return "Severe"

# ---------------- Hyperparameter Tuning ---------------- #
def tune_model(model_name):
    def objective(trial):
        if model_name == "xgb":
            params = {
                "n_estimators": 300,
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "random_state": 42,
                "n_jobs": -1
            }
            model = XGBRegressor(**params)
        elif model_name == "lgbm":
            params = {
                "n_estimators": 400,
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "random_state": 42,
                "n_jobs": -1
            }
            model = LGBMRegressor(**params)
        elif model_name == "catboost":
            params = {
                "iterations": 500,
                "depth": trial.suggest_int("depth", 4, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
                "loss_function": 'RMSE',
                "verbose": 0,
                "random_seed": 42
            }
            model = CatBoostRegressor(**params)
        elif model_name == "rf":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 5, 20),
                "random_state": 42,
                "n_jobs": -1
            }
            model = RandomForestRegressor(**params)
        elif model_name == "hgbm":
            params = {
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
                "max_iter": 300,
                "random_state": 42
            }
            model = HistGradientBoostingRegressor(**params)
        else:
            raise ValueError(f"Unknown model: {model_name}")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        return mean_absolute_error(y_val, y_pred)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=10, show_progress_bar=True)
    print(f"🎯 Best params for {model_name}: {study.best_params}")
    return study.best_params

# ---------------- Train Models ---------------- #
trained_models = []
model_names = ["xgb","catboost","lgbm","hgbm","rf"]

for name in model_names:
    print(f"\n🔧 Tuning {name}...")
    best_params = tune_model(name)
    if name == "xgb":
        model = XGBRegressor(**best_params, n_estimators=300, random_state=42, n_jobs=-1)
    elif name == "lgbm":
        model = LGBMRegressor(**best_params, n_estimators=400, random_state=42, n_jobs=-1)
    elif name == "catboost":
        model = CatBoostRegressor(**best_params, iterations=500, loss_function='RMSE', verbose=0, random_seed=42)
    elif name == "rf":
        model = RandomForestRegressor(**best_params, random_state=42, n_jobs=-1)
    elif name == "hgbm":
        model = HistGradientBoostingRegressor(**best_params, max_iter=300, random_state=42)

    model.fit(X_train, y_train)
    trained_models.append(model)

# ---------------- Calculate City-Specific Weights ---------------- #
city_weights = {}
for city in df_val["City"].unique():
    city_mask = df_val["City"] == city
    city_X_val = X_val[city_mask]
    city_y_val = y_val[city_mask]
    maes = []
    for model in trained_models:
        y_pred = model.predict(city_X_val)
        maes.append(mean_absolute_error(city_y_val, y_pred))
    weights = 1 / np.array(maes)
    weights /= weights.sum()
    city_weights[city] = weights
print("\n✅ Calculated city-specific weights.")

# ---------------- Forecast 14 Days ---------------- #
def forecast_14_days(df, features, target, models, city_weights):
    forecasts = []
    total_cities = len(df["City"].unique())
    for idx, city in enumerate(df["City"].unique(), start=1):
        city_data = df[df["City"]==city].sort_values("Date").copy()
        weights = city_weights[city]
        print(f"🌆 Forecasting for city {idx}/{total_cities}: {city}")
        for day in range(1, 15):
            row = city_data.iloc[-1].copy()
            row["lag1"] = city_data.iloc[-1][target]
            row["lag7"] = city_data[target].iloc[-7] if len(city_data) >= 7 else np.nan
            row["roll7"] = city_data[target].tail(7).mean()
            X_pred = imputer.transform(row[features].values.reshape(1,-1))
            preds = np.array([m.predict(X_pred)[0] for m in models])
            row[target] = np.sum(preds * weights)
            row["Date"] = row["Date"] + pd.Timedelta(days=1)
            row["AQI Category"] = categorize_aqi(row[target])
            city_data = pd.concat([city_data, pd.DataFrame([row])], ignore_index=True)
            print(f"   🗓 Day {day}/14 for {city} predicted")
        forecasts.append(city_data.tail(14))
    return pd.concat(forecasts, ignore_index=True)

forecast_df = forecast_14_days(df_all, features, target, trained_models, city_weights)
forecast_csv = output_path / f"AQI_14day_forecast_{datetime.today().strftime('%Y%m%d')}.csv"
forecast_df.to_csv(forecast_csv, index=False)
print(f"\n✅ 14-day city-specific weighted forecast saved: {forecast_csv}")