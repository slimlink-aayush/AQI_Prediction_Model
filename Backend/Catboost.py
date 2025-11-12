import os, re, glob, json, joblib
import numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from catboost import CatBoostRegressor

# ======================
# Paths
# ======================
input_path = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\Dashboard CSV")
output_path = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\outputs")
output_path.mkdir(parents=True, exist_ok=True)

# ======================
# Step 1: Load CSVs
# ======================
files = glob.glob(str(input_path / "*.csv"))
all_data = []
for file in files:
    match = re.search(r"(\d{8})", os.path.basename(file))
    if match:
        date = pd.to_datetime(match.group(1), format="%Y%m%d").date()
        df = pd.read_csv(file)
        df["Date"] = date
        all_data.append(df)
df_all = pd.concat(all_data, ignore_index=True)

# ======================
# Step 2: Cleaning
# ======================
df_all = df_all[["City","AQI Category","AQI Value","Prominent Pollutant","Stations","Date"]]
df_all["AQI Value"] = pd.to_numeric(df_all["AQI Value"], errors="coerce")
df_all["AQI Value"] = df_all.groupby("City")["AQI Value"].transform(lambda x: x.fillna(x.median()))\
    .fillna(df_all["AQI Value"].median())
df_all = df_all.sort_values(["City","Date"]).reset_index(drop=True)

# ======================
# Step 3: Features
# ======================
df_all["City_enc"] = df_all["City"].astype("category").cat.codes
df_all["Pollutant_enc"] = df_all["Prominent Pollutant"].astype("category").cat.codes
df_all["lag1"] = df_all.groupby("City")["AQI Value"].shift(1)
df_all["lag7"] = df_all.groupby("City")["AQI Value"].shift(7)
df_all["roll7"] = df_all.groupby("City")["AQI Value"].transform(lambda x: x.rolling(7,min_periods=1).mean())

features = ["City_enc","Pollutant_enc","Stations","lag1","lag7","roll7"]
target = "AQI Value"

imputer = SimpleImputer(strategy="mean")
X_all = imputer.fit_transform(df_all[features])
y_all = df_all[target].values

val_mask = df_all.groupby("City")["Date"].transform(lambda x: x >= x.max()-pd.Timedelta(days=30))
X_train,y_train = X_all[~val_mask], y_all[~val_mask]
X_val,y_val = X_all[val_mask], y_all[val_mask]

# ======================
# Step 4: Retrain-or-Load
# ======================
model_file = output_path / "model_catboost.pkl"
meta_file = output_path / "model_catboost_meta.json"
retrain, model = True, None

if model_file.exists() and meta_file.exists():
    try:
        meta = json.load(open(meta_file))
        last_trained = datetime.strptime(meta["last_trained"], "%Y-%m-%d")
        days_since = (datetime.today().date() - last_trained.date()).days
        if days_since <= 3:
            model = joblib.load(model_file)
            retrain = False
            print(f"ℹ️ Using existing CatBoost model trained {days_since} days ago")
    except: pass

if retrain:
    print("⏳ Training new CatBoost model...")
    model = CatBoostRegressor(iterations=500, depth=8, learning_rate=0.05,
                              loss_function='RMSE', verbose=0, random_seed=42)
    model.fit(X_train,y_train)
    joblib.dump(model, model_file)
    json.dump({"last_trained": str(datetime.today().date())}, open(meta_file,"w"))
    print("✅ CatBoost model trained and saved")

output_file = output_path / "forecast_catboost_14days.csv"

# ======================
# Step 5: Validation
# ======================
if len(y_val)>0:
    y_pred = model.predict(X_val)
    print(f"📊 Validation MAE: {mean_absolute_error(y_val,y_pred):.2f}")
    print(f"📊 Validation RMSE: {np.sqrt(mean_squared_error(y_val,y_pred)):.2f}")

# ======================
# Step 6: Forecast 14 days
# ======================
def categorize_aqi(v):
    if v<=50: return "Good"
    elif v<=100: return "Satisfactory"
    elif v<=200: return "Moderate"
    elif v<=300: return "Poor"
    elif v<=400: return "Very Poor"
    else: return "Severe"

last_date = df_all["Date"].max()
aqi_history = {c:list(df.sort_values("Date")["AQI Value"].tail(7)) for c,df in df_all.groupby("City")}
latest = df_all[df_all["Date"]==last_date].copy()
forecasts=[]
for step in range(1,15):
    d=last_date+pd.Timedelta(days=step)
    lag_df=pd.DataFrame([(c,h[-1] if h else np.nan,h[0] if len(h)>=7 else np.nan,np.mean(h) if h else np.nan) 
                         for c,h in aqi_history.items()],columns=["City","lag1","lag7","roll7"])
    latest=latest.drop(columns=["lag1","lag7","roll7"],errors="ignore").merge(lag_df,on="City",how="left")
    X_future=imputer.transform(latest[features])
    y_future=model.predict(X_future)
    f=latest[["City","Prominent Pollutant","Stations"]].copy()
    f["AQI Value"],f["Date"]=y_future,d
    forecasts.append(f)
    for i,c in enumerate(latest["City"]):
        aqi_history[c].append(y_future[i])
        if len(aqi_history[c])>7: aqi_history[c]=aqi_history[c][-7:]
latest_forecasts=pd.concat(forecasts,ignore_index=True)
latest_forecasts["AQI Category"]=latest_forecasts["AQI Value"].apply(categorize_aqi)
out=latest_forecasts[["City","AQI Category","AQI Value","Prominent Pollutant","Stations","Date"]]
out.reset_index(drop=True,inplace=True)
out.insert(0,"S.No",out.index+1)
out.to_csv(output_file,index=False)
print(f"✅ Forecast saved: {output_file}")
