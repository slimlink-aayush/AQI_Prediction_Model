"""
Full pipeline:
1) Retrain base models by calling existing scripts (subprocess)
2) Load fresh model forecast CSVs
3) Load historical actuals (date parsed from filename)
4) Train a stacking meta-model (Ridge)
5) Produce stacked ensemble forecast CSV
6) Save meta-model and print evaluation (MAE / RMSE)
"""

import sys
import subprocess
import joblib
from pathlib import Path
import re
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

# -------------------------
# Paths & config
# -------------------------
backend_scripts = [
    Path(r"C:\Projects\Python\AQI Forecast\Backend\New\LGBM.py"),
    Path(r"C:\Projects\Python\AQI Forecast\Backend\New\RandomForestRegressor.py"),
    Path(r"C:\Projects\Python\AQI Forecast\Backend\New\XGB.py"),
    Path(r"C:\Projects\Python\AQI Forecast\Backend\New\Catboost.py"),
    Path(r"C:\Projects\Python\AQI Forecast\Backend\New\HGBM.py"),
]

output_dir = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\outputs")
output_dir.mkdir(parents=True, exist_ok=True)

# Forecast files that the model scripts are expected to write
forecast_files = {
    "LGBM": output_dir / "forecast_lgbm.csv",
    "RF": output_dir / "forecast_rf_14days.csv",
    "XGB": output_dir / "forecast_xgb_14days.csv",
    "CATBOOST": output_dir / "forecast_catboost_14days.csv",
    "HGBM": output_dir / "forecast_hgbm.csv",
}

# Historical cleaned actual AQI CSV folder (filename contains the date)
csv_folder = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\Dashboard CSV")

# Output filenames
stacked_output_file = output_dir / "forecast_ensemble_stacked.csv"
meta_model_file = output_dir / "stack_meta_model_ridge.pkl"

# Model training run timeout (seconds) — you can adjust if your scripts take long
SCRIPT_TIMEOUT = 600

# -------------------------
# Step 1: Retrain / regenerate forecasts by calling scripts
# -------------------------
print("\n⏳ Running base-model training/prediction scripts (subprocess)...")
for script in backend_scripts:
    if not script.exists():
        print(f"⚠️ Script not found, skipping: {script}")
        continue
    try:
        print(f"▶️ Running: {script.name}")
        # Use same python interpreter that runs this script
        subprocess.run([sys.executable, str(script)], check=True, timeout=SCRIPT_TIMEOUT)
        print(f"   ✅ Completed: {script.name}")
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Script failed: {script} -> {e}")
        raise
    except subprocess.TimeoutExpired:
        print(f"   ❌ Script timed out: {script}")
        raise

# -------------------------
# Step 2: Read freshly generated forecast CSVs
# -------------------------
print("\n📥 Loading forecast CSVs...")
dfs = {}
for model_name, path in forecast_files.items():
    if not path.exists():
        raise FileNotFoundError(f"Forecast file missing for {model_name}: {path}")
    df = pd.read_csv(path)
    # Standardize column names to expected ones
    df = df.rename(columns=lambda c: c.strip())
    # Ensure required columns exist and are present in expected types
    if "City" not in df.columns or "Date" not in df.columns or "AQI Value" not in df.columns:
        raise ValueError(f"{path.name} does not contain required columns (City, Date, AQI Value). Columns: {df.columns.tolist()}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    # Keep only needed columns
    df = df[["City", "Date", "AQI Value"]].copy()
    # Rename AQI Value to a model-specific column
    col_name = f"AQI_{model_name.upper()}"
    df.rename(columns={"AQI Value": col_name}, inplace=True)
    dfs[model_name] = df
    print(f"   ✅ Loaded {path.name} -> {col_name} ({df.shape[0]} rows)")

# Merge model forecasts on City + Date (inner join to get rows predicted by all models)
print("\n🔗 Merging model forecasts on City + Date...")
model_names = list(dfs.keys())
ensemble_df = dfs[model_names[0]]
for name in model_names[1:]:
    ensemble_df = ensemble_df.merge(dfs[name], on=["City", "Date"], how="inner")

if ensemble_df.empty:
    raise RuntimeError("Merged forecast dataframe is empty after joining model outputs. Check forecast files for matching City/Date rows.")

print(f"   ✅ Combined forecast shape: {ensemble_df.shape}")

# -------------------------
# Step 3: Load historical actual AQI CSVs (date from filename)
# -------------------------
print("\n📥 Loading historical actual AQI CSVs from:", str(csv_folder))
actual_files = list(csv_folder.glob("*.csv"))
if not actual_files:
    raise FileNotFoundError(f"No CSV files found in historical folder: {csv_folder}")

actual_list = []
for f in actual_files:
    m = re.search(r"(\d{8})", f.stem)
    if not m:
        print(f"   ⚠️ Skipping (no date in filename): {f.name}")
        continue
    file_date = pd.to_datetime(m.group(1), format="%Y%m%d", errors="coerce")
    try:
        dfi = pd.read_csv(f)
    except Exception as e:
        print(f"   ⚠️ Could not read {f.name}: {e}")
        continue

    # Normalize column names
    dfi.rename(columns=lambda c: c.strip(), inplace=True)
    # Identify AQI column (we expect 'AQI Value' based on sample file)
    possible_aqi_cols = [c for c in dfi.columns if "AQI" in c.upper()]
    if not possible_aqi_cols:
        print(f"   ⚠️ No AQI column found in {f.name}, skipping")
        continue
    aqi_col = possible_aqi_cols[0]
    if "City" not in dfi.columns:
        print(f"   ⚠️ No City column in {f.name}, skipping")
        continue

    # Keep City + AQI + Date
    dfi_sub = dfi[["City", aqi_col]].copy()
    dfi_sub = dfi_sub.rename(columns={aqi_col: "AQI_Actual"})
    dfi_sub["Date"] = file_date
    actual_list.append(dfi_sub)

if not actual_list:
    raise RuntimeError("No valid historical actuals loaded. Check your cleaned CSVs for City and AQI columns and date naming.")

actual_df = pd.concat(actual_list, ignore_index=True)
actual_df["Date"] = pd.to_datetime(actual_df["Date"], errors="coerce")
print(f"   ✅ Loaded historical actuals: {actual_df.shape[0]} records across {len(actual_files)} files")

# -------------------------
# Step 4: Merge forecasts with actuals for stacking training
# -------------------------
print("\n🔁 Merging forecasts with actuals for training the meta-model...")
# Merge on City + Date
train_df = ensemble_df.merge(actual_df, on=["City", "Date"], how="inner")

if train_df.empty:
    raise RuntimeError("No overlapping City+Date between forecasts and historical actuals. Cannot train stacker.")

print(f"   ✅ Matching records for meta-model training: {train_df.shape[0]}")

# Prepare X and y
feature_cols = [c for c in ensemble_df.columns if c.startswith("AQI_")]
X = train_df[feature_cols].astype(float)
y = train_df["AQI_Actual"].astype(float)

# -------------------------
# Step 5: Train meta-model (Ridge)
# -------------------------
print("\n⚙️ Training stacking meta-model (Ridge)...")
# Use all historical data available (you said "all historical data")
if len(X) < 10:
    # If extremely small, fallback to simple averaging
    print("   ⚠️ Too few samples for reliable meta-model (<10). Will use simple average instead of stacking.")
    ensemble_df["AQI Value"] = ensemble_df[feature_cols].mean(axis=1)
    meta_model = None
else:
    meta_model = Ridge(alpha=1.0)
    meta_model.fit(X, y)
    coefs = dict(zip(feature_cols, meta_model.coef_))
    print("   ✅ Meta-model trained. Weights:")
    total_abs = sum(abs(v) for v in meta_model.coef_) or 1.0
    for k, v in coefs.items():
        print(f"      {k}: {v:.6f} (relative: {100*abs(v)/total_abs:.1f}%)")

    # Predict stacked AQI for merged forecast rows
    ensemble_df["AQI Value"] = meta_model.predict(ensemble_df[feature_cols])

# -------------------------
# Step 6: Add AQI Category
# -------------------------
def categorize_aqi(aqi: float) -> str:
    if pd.isna(aqi):
        return "Unknown"
    a = float(aqi)
    if a <= 50: return "Good"
    if a <= 100: return "Satisfactory"
    if a <= 200: return "Moderate"
    if a <= 300: return "Poor"
    if a <= 400: return "Very Poor"
    return "Severe"

ensemble_df["AQI Category"] = ensemble_df["AQI Value"].apply(categorize_aqi)

# Reorder/save final columns to match your earlier format: City, AQI Category, AQI Value, Prominent Pollutant (NA), Stations (NA), Date
final_cols = ["City", "AQI Category", "AQI Value", "Date"]
final_df = ensemble_df[final_cols].copy()
final_df.reset_index(drop=True, inplace=True)
final_df.insert(0, "S.No", final_df.index + 1)

final_df.to_csv(stacked_output_file, index=False)
print(f"\n✅ Stacked ensemble saved to: {stacked_output_file} (rows: {final_df.shape[0]})")

# Save meta-model for reuse if trained
if meta_model is not None:
    joblib.dump(meta_model, meta_model_file)
    print(f"💾 Meta-model saved to: {meta_model_file}")

# -------------------------
# Step 7: Quick evaluation (MAE/RMSE) on last 30 days overlap
# -------------------------
print("\n📊 Evaluating stacked ensemble (if overlapping actuals exist)...")
# Prepare actuals merged with final predictions to evaluate recent accuracy
# Note: actual_df contains historical daily actuals (each file is a day)
# We'll compute metrics for dates that exist in both final_df and actual_df (last 30 days)
if not actual_df.empty:
    # Merge final_df with actuals
    eval_merge = final_df.merge(actual_df.rename(columns={"AQI_Actual": "AQI Value_actual"}),
                                left_on=["City", "Date"], right_on=["City", "Date"], how="inner")
    if eval_merge.empty:
        print("   ⚠️ No overlapping (City,Date) found between final predictions and historical actuals for evaluation.")
    else:
        # restrict to last 30 days by date in eval_merge
        latest_date = eval_merge["Date"].max()
        cutoff = latest_date - pd.Timedelta(days=30)
        recent = eval_merge[eval_merge["Date"] >= cutoff]
        if recent.empty:
            subset = eval_merge
        else:
            subset = recent

        mae = mean_absolute_error(subset["AQI Value_actual"], subset["AQI Value"])
        rmse = mean_squared_error(subset["AQI Value_actual"], subset["AQI Value"], squared=False)
        print(f"   ✅ Evaluation on {len(subset)} overlapping rows -> MAE: {mae:.2f}, RMSE: {rmse:.2f}")

print("\n🎉 Pipeline finished.")
