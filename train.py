import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("Loading dataset...")

df = pd.read_csv(
    "household_power_consumption.txt",
    sep=";",
    na_values=["?"],
    usecols=["Date", "Time", "Global_active_power"],
    low_memory=False
)

df["Global_active_power"] = pd.to_numeric(
    df["Global_active_power"], errors="coerce"
)

df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    dayfirst=True
)

df.dropna(subset=["datetime", "Global_active_power"], inplace=True)

print("Preparing hourly consumption data...")

df = df.set_index("datetime")

hourly = df["Global_active_power"].resample("h").mean()
data = hourly.to_frame(name="consumption")

# Feature engineering
data["hour"] = data.index.hour
data["day"] = data.index.day
data["month"] = data.index.month
data["day_of_week"] = data.index.dayofweek

data["lag_1"] = data["consumption"].shift(1)
data["lag_24"] = data["consumption"].shift(24)

data["rolling_mean_24"] = (
    data["consumption"].shift(1).rolling(24).mean()
)

data.dropna(inplace=True)

X = data.drop(columns=["consumption"])
y = data["consumption"]

# Chronological train-test split
split = int(len(data) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print("Training Random Forest model...")

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42
)

model.fit(X_train, y_train)

print("Model training completed!")

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nMODEL PERFORMANCE")
print("-------------------------")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# Save model
joblib.dump(model, "prediction_model.pkl")

print("\nModel saved successfully!")