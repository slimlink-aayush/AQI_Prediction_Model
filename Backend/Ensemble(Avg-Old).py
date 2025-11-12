import os
import re
import subprocess
import requests
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime, timedelta
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tabula

# ======================
# Paths
# ======================
backend_path = Path(r"C:\Projects\Python\AQI Forecast\Backend")    # folder with model scripts
pdf_folder = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\Dashboard PDF")
csv_folder = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\Dashboard CSV")
output_path = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\outputs")

for p in [pdf_folder, csv_folder, output_path]:
    p.mkdir(parents=True, exist_ok=True)

# ======================
# Step 1: PDF Downloader
# ======================
def download_pdf(pdf_url, save_path):
    try:
        response = requests.get(pdf_url, timeout=15, verify=False)  # ⚠️ SSL verify disabled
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

# ======================
# Step 2: Data Cleaner
# ======================
def clean_aqi_df(df_raw, output_clean_path):
    """Clean AQI dataframe and save as clean CSV."""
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
            if i+1 < len(df_raw) and pd.isna(df_raw.iloc[i+1]["S.No"]):
                row["Prominent Pollutant"] = str(row["Prominent Pollutant"]) + str(df_raw.iloc[i+1]["Prominent Pollutant"])
                if not pd.isna(df_raw.iloc[i+1]["Stations"]):
                    row["Stations"] = df_raw.iloc[i+1]["Stations"]
                i += 2
            else:
                i += 1
            cleaned_rows.append(row)

        df_clean = pd.DataFrame(cleaned_rows).reset_index(drop=True)
        df_clean["S.No"] = pd.to_numeric(df_clean["S.No"], errors="coerce").astype("Int64")
        df_clean["AQI Value"] = pd.to_numeric(df_clean["AQI Value"], errors="coerce")
        df_clean["Stations"] = pd.to_numeric(df_clean["Stations"], errors="coerce").astype("Int64")
        df_clean = df_clean.dropna(subset=["City", "AQI Category", "AQI Value"])
        df_clean = df_clean[df_clean["City"].str.strip() != ""]
        df_clean["City"] = df_clean["City"].str.strip()
        df_clean["AQI Category"] = df_clean["AQI Category"].str.strip()
        df_clean["Prominent Pollutant"] = df_clean["Prominent Pollutant"].astype(str).str.replace(" ", "", regex=False)
        df_clean = df_clean.reset_index(drop=True)

        df_clean.to_csv(output_clean_path, index=False)
        print(f"   ✅ Cleaned data saved: {output_clean_path}")
    except Exception as e:
        print(f"   ❌ Error cleaning {output_clean_path}: {e}")

# ======================
# Step 3: Download + Clean PDFs to CSVs
# ======================
start_date = datetime(2025, 1, 1)
end_date = datetime.today()
current_date = start_date
download_count = 0

while current_date <= end_date:
    date_str = current_date.strftime("%Y%m%d")
    pdf_url = f"https://cpcb.nic.in/upload/Downloads/AQI_Bulletin_{date_str}.pdf"
    pdf_path = pdf_folder / f"AQI_Bulletin_{date_str}.pdf"
    csv_path = csv_folder / f"AQI_Bulletin_{date_str}_clean.csv"

    if not pdf_path.exists():
        if download_pdf(pdf_url, pdf_path):
            download_count += 1
    else:
        print(f"⏩ Skipped (already exists): {pdf_path}")

    if pdf_path.exists() and not csv_path.exists():
        print(f"📄 Processing: {pdf_path}")
        try:
            tables = tabula.read_pdf(str(pdf_path), pages="all", multiple_tables=False)
            if tables:
                clean_aqi_df(tables[0], csv_path)
            else:
                print(f"   ❌ No table found in {pdf_path}")
        except Exception as e:
            print(f"❌ Error processing {pdf_path}: {e}")
    else:
        if csv_path.exists():
            print(f"⏩ Skipped (already exists): {csv_path}")

    current_date += timedelta(days=1)

print("\n📊 Data Preparation Summary")
print(f"Total new PDFs downloaded: {download_count}")
print(f"CSV files stored in: {csv_folder}")

# ======================
# Step 4: Run Model Scripts
# ======================
scripts = [
    "HGBM.py",
    "LGBM.py",
    "XGB.py",
    "Catboost.py",
    "RandomForestRegressor.py"
]

print("\n⏳ Running individual model scripts...")
for script in scripts:
    print(f"▶️ Running {script} ...")
    subprocess.run(["python", str(backend_path / script)], check=True)
print("✅ All model forecasts generated.")

# ======================
# Step 5: Build Ensemble
# ======================
forecast_files = {
    "HGBM": output_path / "forecast_hgbm.csv",
    "LGBM": output_path / "forecast_lgbm.csv",
    "XGB": output_path / "forecast_xgb_14days.csv",
    "CatBoost": output_path / "forecast_catboost_14days.csv",
    "RF": output_path / "forecast_rf_14days.csv"
}

dfs = []
for name, file in forecast_files.items():
    if not file.exists():
        raise FileNotFoundError(f"Forecast file for {name} not found: {file}")
    df = pd.read_csv(file)
    df = df[["City", "Date", "AQI Value"]]
    df.rename(columns={"AQI Value": f"AQI_{name}"}, inplace=True)
    dfs.append(df)

ensemble_df = dfs[0]
for df in dfs[1:]:
    ensemble_df = ensemble_df.merge(df, on=["City", "Date"], how="inner")

aqi_cols = [c for c in ensemble_df.columns if c.startswith("AQI_")]
ensemble_df["AQI Value"] = ensemble_df[aqi_cols].mean(axis=1)

# Get extra cols from LGBM
base = pd.read_csv(forecast_files["LGBM"])
final_df = ensemble_df.merge(
    base[["City", "Date", "Prominent Pollutant", "Stations"]],
    on=["City", "Date"],
    how="left"
)

def categorize_aqi(v):
    if v <= 50: return "Good"
    elif v <= 100: return "Satisfactory"
    elif v <= 200: return "Moderate"
    elif v <= 300: return "Poor"
    elif v <= 400: return "Very Poor"
    else: return "Severe"

final_df["AQI Category"] = final_df["AQI Value"].apply(categorize_aqi)
final_df = final_df[["City", "AQI Category", "AQI Value", "Prominent Pollutant", "Stations", "Date"]]
final_df.reset_index(drop=True, inplace=True)
final_df.insert(0, "S.No", final_df.index + 1)

output_file = output_path / "forecast_ensemble.csv"
final_df.to_csv(output_file, index=False)

print(f"✅ Ensemble forecast saved at: {output_file}")
print(final_df.head())

# ======================
# Step 6: Evaluate Ensemble Accuracy
# ======================
print("\n📊 Evaluating ensemble forecast...")
files = list(csv_folder.glob("*.csv"))
all_data = []
for file in files:
    try:
        date = pd.to_datetime(re.search(r"(\d{8})", file.stem).group(1), format="%Y%m%d").date()
    except:
        continue
    df = pd.read_csv(file)
    df["Date"] = date
    all_data.append(df)

df_all = pd.concat(all_data, ignore_index=True)
df_all["AQI Value"] = pd.to_numeric(df_all["AQI Value"], errors="coerce")

last_date = df_all["Date"].max()
val_df = df_all[df_all["Date"] >= (last_date - pd.Timedelta(days=30))]

merged = val_df.merge(final_df, on=["City", "Date"], suffixes=("_actual", "_pred"), how="inner")

if len(merged) > 0:
    mae = mean_absolute_error(merged["AQI Value_actual"], merged["AQI Value_pred"])
    rmse = np.sqrt(mean_squared_error(merged["AQI Value_actual"], merged["AQI Value_pred"]))
    print(f"📊 Ensemble MAE: {mae:.2f}")
    print(f"📊 Ensemble RMSE: {rmse:.2f}")
else:
    print("⚠️ No overlapping validation data found for Ensemble.")
