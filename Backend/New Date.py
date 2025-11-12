import os
import requests
from datetime import datetime, timedelta
import tabula
import pandas as pd
import warnings

warnings.filterwarnings("ignore")  # ignore SSL/Tabula warnings

# 📂 Folders
pdf_folder = r"C:\Projects\Python\AQI Forecast\Dashboard\Dashboard PDF"
csv_folder = r"C:\Projects\Python\AQI Forecast\Dashboard\New CSV"
os.makedirs(pdf_folder, exist_ok=True)
os.makedirs(csv_folder, exist_ok=True)

# ---------------- PDF Downloader ---------------- #
def download_pdf(pdf_url, save_path):
    """Download PDF file from CPCB and save locally."""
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

# ---------------- Data Cleaner ---------------- #
def clean_aqi_df(df_raw, output_clean_path, file_date):
    """Clean AQI dataframe, add Date column at the end, and save as clean CSV."""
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
        df_clean = df_clean[df_clean["City"].str.strip() != ""]
        df_clean["City"] = df_clean["City"].str.strip()
        df_clean["AQI Category"] = df_clean["AQI Category"].str.strip()
        df_clean["Prominent Pollutant"] = df_clean["Prominent Pollutant"].astype(str).str.replace(" ", "", regex=False)

        # 🗓️ Add Date column (DD-MM-YYYY) at the END
        formatted_date = datetime.strptime(file_date, "%Y%m%d").strftime("%d-%m-%Y")
        df_clean["Date"] = formatted_date  # simply append column

        df_clean.to_csv(output_clean_path, index=False)
        print(f"   ✅ Cleaned data saved: {output_clean_path}")
    except Exception as e:
        print(f"   ❌ Error cleaning {output_clean_path}: {e}")

# ---------------- Main Workflow ---------------- #
start_date = datetime(2023, 1, 1)
end_date = datetime.today()
download_count = 0

current_date = start_date
while current_date <= end_date:
    date_str = current_date.strftime("%Y%m%d")
    pdf_url = f"https://cpcb.nic.in/upload/Downloads/AQI_Bulletin_{date_str}.pdf"
    pdf_path = os.path.join(pdf_folder, f"AQI_Bulletin_{date_str}.pdf")
    csv_path = os.path.join(csv_folder, f"AQI_Bulletin_{date_str}_clean.csv")

    print(f"\n📅 Processing date: {date_str}")

    # ✅ Step 1: Download PDF if missing
    if not os.path.exists(pdf_path):
        if download_pdf(pdf_url, pdf_path):
            download_count += 1
    else:
        print(f"⏩ Skipped (already exists): {pdf_path}")

    # ✅ Step 2: Extract + Clean if CSV missing
    if os.path.exists(pdf_path) and not os.path.exists(csv_path):
        print(f"📄 Extracting table from: {pdf_path}")
        try:
            tables = tabula.read_pdf(pdf_path, pages="all", multiple_tables=False)
            if tables:
                clean_aqi_df(tables[0], csv_path, date_str)
            else:
                print(f"   ❌ No table found in {pdf_path}")
        except Exception as e:
            print(f"❌ Error processing {pdf_path}: {e}")
    else:
        if os.path.exists(csv_path):
            print(f"⏩ Skipped (already exists): {csv_path}")

    current_date += timedelta(days=1)

# ---------------- Summary ---------------- #
print("\n📊 Summary")
print(f"Total new PDFs downloaded: {download_count}")
print(f"CSV files stored in: {csv_folder}")
