import pandas as pd
from pathlib import Path
import re

# ======================
# Paths
# ======================
input_path = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\Dashboard CSV")   # folder with daily CSVs
output_path = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\outputs\citywise")
output_path.mkdir(parents=True, exist_ok=True)

# ======================
# Read all CSVs
# ======================
all_data = []

for file in input_path.glob("*.csv"):
    try:
        df = pd.read_csv(file)

        # Select correct columns
        if "City" in df.columns and "AQI Value" in df.columns:
            temp = df[["City", "AQI Value"]].copy()
            temp.rename(columns={"AQI Value": "AQI"}, inplace=True)
        else:
            print(f"Skipping {file} - required columns not found")
            continue

        # Extract date from filename (AQI_Bulletin_YYYYMMDD_clean.csv)
        try:
            date_str = file.stem.split("_")[2]  # e.g., "20230101"
            temp["Date"] = pd.to_datetime(date_str, format="%Y%m%d", errors="coerce")
        except Exception:
            print(f"Could not extract date from {file.name}, skipping.")
            continue

        all_data.append(temp)

    except Exception as e:
        print(f"Error reading {file}: {e}")

# ======================
# Consolidate
# ======================
if all_data:
    consolidated = pd.concat(all_data, ignore_index=True)

    # Pivot: City x Date
    pivoted = consolidated.pivot(index="Date", columns="City", values="AQI")

    # Ensure all dates are continuous
    full_dates = pd.date_range(start=pivoted.index.min(), end=pivoted.index.max(), freq="D")
    pivoted = pivoted.reindex(full_dates)

    # Save per-city files
    for city in pivoted.columns:
        city_df = pivoted[[city]].reset_index()
        city_df.columns = ["Date", "AQI"]

        # Clean city name (remove state info in parentheses + invalid chars)
        clean_city = re.sub(r"\(.*?\)", "", city).strip()       # remove "(State)"
        clean_city = re.sub(r'[\\/*?:"<>|\r\n]', "", clean_city) # remove invalid chars
        clean_city = clean_city.replace(" ", "_")               # spaces → underscores

        city_df.to_csv(output_path / f"{clean_city}_AQI.csv", index=False, na_rep="NA")

    print(f"✅ City-wise CSVs saved in: {output_path}")

else:
    print("❌ No valid data found.")
