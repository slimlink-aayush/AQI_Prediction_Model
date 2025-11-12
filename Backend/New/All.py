import os
import re
import glob
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, train_test_split
import optuna

from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

# ==================================================
# Paths
# ==================================================
input_path = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\Dashboard CSV")
output_path = Path(r"C:\Projects\Python\AQI Forecast\Dashboard\outputs")
output_path.mkdir(parents=True, exist_ok=True)

# ==================================================
# Step 1: Load CSVs
# ==================================================
files = glob.glob(str(input_path / "*.csv"))
all_data = []
for file in files:
    match = re.search(r"(\d{8})", os.path.basename(file))
    if match:
        date = pd.to_datetime(match.group(1), format="%Y%m%d").date()
        df = pd.read_csv(file)
        df["Date"] = date
        all_data.append(df)
if not all_data:
    raise FileNotFoundError("❌ No CSV files found in input path!")

df_all = pd.concat(all_data, ignore_index=True)

# ==================================================
# Step 2: Cleaning
# ==================================================
df_all = df_all[["City", "AQI Category", "AQI Value", "Prominent Pollutant", "Stations", "Date"]]
df_all["AQI Value"] = pd.to_numeric(df_all["AQI Value"], errors="coerce")
df_all["AQI Value"] = (
    df_all.groupby("City")["AQI Value"]
    .transform(lambda x: x.fillna(x.median()))
    .fillna(df_all["AQI Value"].median())
)
df_all = df_all.sort_values(["City", "Date"]).reset_index(drop=True)

# ==================================================
# Step 3: Features
# ==================================================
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

# Use last 30 days per city for validation
val_mask = df_all.groupby("City")["Date"].transform(lambda x: x >= x.max() - pd.Timedelta(days=30))
X_train, y_train = X_all[~val_mask], y_all[~val_mask]
X_val, y_val     = X_all[val_mask],   y_all[val_mask]

# ==================================================
# Model Configurations
# ==================================================
MODELS = {
    "xgb": (XGBRegressor, dict(n_estimators=300, learning_rate=0.05, max_depth=6,
                               subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)),
    "catboost": (CatBoostRegressor, dict(iterations=500, depth=8, learning_rate=0.05,
                                         loss_function='RMSE', verbose=0, random_seed=42)),
    "lgbm": (LGBMRegressor, dict(n_estimators=400, learning_rate=0.05, max_depth=-1,
                                 subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)),
    "hgbm": (HistGradientBoostingRegressor, dict(max_depth=6, learning_rate=0.05, max_iter=300, random_state=42)),
    "rf": (RandomForestRegressor, dict(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1))
}

# ==================================================
# Helper Functions
# ==================================================
def categorize_aqi(v):
    if v <= 50: return "Good"
    elif v <= 100: return "Satisfactory"
    elif v <= 200: return "Moderate"
    elif v <= 300: return "Poor"
    elif v <= 400: return "Very Poor"
    else: return "Severe"

def forecast_14_days(model, model_name):
    last_date = df_all["Date"].max()
    aqi_history = {
        c: list(df.sort_values("Date")["AQI Value"].tail(7))
        for c, df in df_all.groupby("City")
    }
    latest = df_all[df_all["Date"] == last_date].copy()
    forecasts = []

    for step in range(1, 15):
        d = last_date + pd.Timedelta(days=step)
        lag_df = pd.DataFrame([
            (c,
             h[-1] if h else np.nan,
             h[0] if len(h) >= 7 else np.nan,
             np.mean(h) if h else np.nan)
            for c, h in aqi_history.items()
        ], columns=["City", "lag1", "lag7", "roll7"])
        latest = latest.drop(columns=["lag1", "lag7", "roll7"], errors="ignore")\
                       .merge(lag_df, on="City", how="left")

        X_future = imputer.transform(latest[features])
        y_future = model.predict(X_future)

        f = latest[["City", "Prominent Pollutant", "Stations"]].copy()
        f["AQI Value"] = y_future
        f["Date"] = d
        forecasts.append(f)

        for i, c in enumerate(latest["City"]):
            aqi_history[c].append(y_future[i])
            if len(aqi_history[c]) > 7:
                aqi_history[c] = aqi_history[c][-7:]

    latest_forecasts = pd.concat(forecasts, ignore_index=True)
    latest_forecasts["AQI Category"] = latest_forecasts["AQI Value"].apply(categorize_aqi)
    out = latest_forecasts[["City", "AQI Category", "AQI Value", "Prominent Pollutant", "Stations", "Date"]]
    out.reset_index(drop=True, inplace=True)
    out.insert(0, "S.No", out.index + 1)
    output_file = output_path / f"forecast_{model_name}_14days.csv"
    out.to_csv(output_file, index=False)
    print(f"✅ Forecast saved: {output_file}")

# ==================================================
# Stacking + Hyperparameter Tuning Functions
# ==================================================
def objective_base_model(trial, X, y, ModelClass):
    """Objective for tuning a single base model (example for XGB)"""
    # You will need a mapping of model name to search space
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "random_state": 42,
        "n_jobs": -1
    }
    model = ModelClass(**params)
    # Use simple split for speed
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_va)
    return mean_squared_error(y_va, y_pred)

def train_tuned_model(ModelClass, X, y, name, n_trials=30):
    def objective(trial):
        return objective_base_model(trial, X, y, ModelClass)
    study = optuna.create_study(direction="minimize", study_name=f"{name}_tune")
    study.optimize(objective, n_trials=n_trials)
    best_params = study.best_params
    print(f"🎯 Best params for {name}: {best_params}")
    model = ModelClass(**best_params)
    model.fit(X, y)
    return model, best_params

def train_stacked_ensemble(base_models, meta_model, X_train, y_train, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_preds = np.zeros((X_train.shape[0], len(base_models)))
    trained_base_models = {}

    for i, (name, model) in enumerate(base_models.items()):
        print(f"⏳ Generating out‑of‑fold preds for base model: {name}")
        oof = np.zeros(X_train.shape[0])
        for train_idx, val_idx in kf.split(X_train):
            X_tr, X_va = X_train[train_idx], X_train[val_idx]
            y_tr, y_va = y_train[train_idx], y_train[val_idx]
            model.fit(X_tr, y_tr)
            oof[val_idx] = model.predict(X_va)
        oof_preds[:, i] = oof
        # Fit full model
        model.fit(X_train, y_train)
        trained_base_models[name] = model

    # Tune meta‑model via Optuna
    def objective_meta(trial):
        # e.g., if meta_model is XGBRegressor
        lr = trial.suggest_float("learning_rate", 0.01, 0.2)
        max_depth = trial.suggest_int("max_depth", 2, 8)
        n_estimators = trial.suggest_int("n_estimators", 50, 200)
        mdl = XGBRegressor(learning_rate=lr, max_depth=max_depth,
                           n_estimators=n_estimators, random_state=42, n_jobs=-1)
        mdl.fit(oof_preds, y_train)
        y_pred = mdl.predict(oof_preds)
        return mean_squared_error(y_train, y_pred)

    print("⏳ Hyperparameter tuning for meta‑model")
    study_meta = optuna.create_study(direction="minimize", study_name="meta_tune")
    study_meta.optimize(objective_meta, n_trials=20)
    best_meta_params = study_meta.best_params
    print(f"🎯 Best meta‑model params: {best_meta_params}")
    meta_model = XGBRegressor(**best_meta_params, random_state=42, n_jobs=-1)
    meta_model.fit(oof_preds, y_train)

    return trained_base_models, meta_model

def forecast_14_days_stacked(trained_base_models, meta_model):
    last_date = df_all["Date"].max()
    aqi_history = {
        c: list(df.sort_values("Date")["AQI Value"].tail(7))
        for c, df in df_all.groupby("City")
    }
    latest = df_all[df_all["Date"] == last_date].copy()
    forecasts = []

    for step in range(1, 15):
        d = last_date + pd.Timedelta(days=step)
        lag_df = pd.DataFrame([
            (c,
             h[-1] if h else np.nan,
             h[0] if len(h) >= 7 else np.nan,
             np.mean(h) if h else np.nan)
            for c, h in aqi_history.items()
        ], columns=["City", "lag1", "lag7", "roll7"])
        latest = latest.drop(columns=["lag1", "lag7", "roll7"], errors="ignore")\
                       .merge(lag_df, on="City", how="left")

        X_future = imputer.transform(latest[features])
        base_preds = np.column_stack([m.predict(X_future) for m in trained_base_models.values()])
        y_future = meta_model.predict(base_preds)

        f = latest[["City", "Prominent Pollutant", "Stations"]].copy()
        f["AQI Value"] = y_future
        f["Date"] = d
        forecasts.append(f)

        for i, c in enumerate(latest["City"]):
            aqi_history[c].append(y_future[i])
            if len(aqi_history[c]) > 7:
                aqi_history[c] = aqi_history[c][-7:]

    latest_forecasts = pd.concat(forecasts, ignore_index=True)
    latest_forecasts["AQI Category"] = latest_forecasts["AQI Value"].apply(categorize_aqi)
    out = latest_forecasts[["City", "AQI Category", "AQI Value", "Prominent Pollutant", "Stations", "Date"]]
    out.reset_index(drop=True, inplace=True)
    out.insert(0, "S.No", out.index + 1)
    output_file = output_path / "forecast_stacked_14days.csv"
    out.to_csv(output_file, index=False)
    print(f"✅ Forecast saved: {output_file}")

# ==================================================
# Train, Validate & Forecast Individual Models (with tuning)
# ==================================================
trained_models = {}

for model_name, (ModelClass, params) in MODELS.items():
    print("\n" + "=" * 60)
    print(f"🚀 Running {model_name.upper()} model (with tuning)")

    model_file = output_path / f"model_{model_name}.pkl"
    meta_file  = output_path / f"model_{model_name}_meta.json"

    if model_file.exists() and meta_file.exists():
        try:
            meta = json.load(open(meta_file))
            last_trained = datetime.strptime(meta["last_trained"], "%Y-%m-%d")
            days_since = (datetime.today().date() - last_trained.date()).days
            if days_since <= 3:
                trained_models[model_name] = joblib.load(model_file)
                print(f"ℹ️ Using existing {model_name.upper()} model trained {days_since} days ago")
                continue
        except Exception as e:
            print("⚠️ Failed to load existing model, retraining:", e)

    # hyper‑parameter tuning
    model, best_params = train_tuned_model(ModelClass, X_train, y_train, model_name, n_trials=20)
    joblib.dump(model, model_file)
    json.dump({"last_trained": str(datetime.today().date()), "best_params": best_params},
              open(meta_file, "w"))
    print(f"✅ {model_name.upper()} model tuned and saved")

    trained_models[model_name] = model

    # Validation
    if len(y_val) > 0:
        y_pred = model.predict(X_val)
        mae  = mean_absolute_error(y_val, y_pred)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        print(f"📊 {model_name.upper()} Validation MAE: {mae:.2f}")
        print(f"📊 {model_name.upper()} Validation RMSE: {rmse:.2f}")

    # Forecast
    forecast_14_days(model, model_name)

# ==================================================
# Train & Forecast Stacked Ensemble
# ==================================================
print("\n" + "=" * 60)
print("🚀 Running Stacked Ensemble model (with meta‑tuning)")

stacked_model_file = output_path / "stacked_meta_model.pkl"
stacked_meta_file  = output_path / "stacked_meta_model_meta.json"
retrain_stack = True

if stacked_model_file.exists() and stacked_meta_file.exists():
    try:
        meta = json.load(open(stacked_meta_file))
        last_trained = datetime.strptime(meta["last_trained"], "%Y-%m-%d")
        days_since = (datetime.today().date() - last_trained.date()).days
        if days_since <= 3:
            # reuse base models trained above
            stacked_base_models = trained_models.copy()
            stacked_meta_model  = joblib.load(stacked_model_file)
            retrain_stack = False
            print(f"ℹ️ Using existing stacked model trained {days_since} days ago")
    except Exception as e:
        print("⚠️ Failed to load stacked model metadata, retraining:", e)

if retrain_stack:
    stacked_base_models, stacked_meta_model = train_stacked_ensemble(trained_models, None, X_train, y_train)
    joblib.dump(stacked_meta_model, stacked_model_file)
    json.dump({"last_trained": str(datetime.today().date())}, open(stacked_meta_file, "w"))
    print("✅ Stacked ensemble model trained and saved")

# Validation for stacked
if len(y_val) > 0:
    base_val_preds = np.column_stack([m.predict(X_val) for m in stacked_base_models.values()])
    y_val_pred = stacked_meta_model.predict(base_val_preds)
    mae  = mean_absolute_error(y_val, y_val_pred)
    rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    print(f"📊 Stacked Ensemble Validation MAE: {mae:.2f}")
    print(f"📊 Stacked Ensemble Validation RMSE: {rmse:.2f}")

# Forecast
forecast_14_days_stacked(stacked_base_models, stacked_meta_model)

print("\n🎉 All models (including stacked + tuning) completed successfully!")
