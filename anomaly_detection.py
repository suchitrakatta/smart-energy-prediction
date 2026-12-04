
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

print("Loading electricity consumption data...")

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

df = df.dropna(subset=["datetime", "Global_active_power"])

print("Preparing hourly data...")

df = df.set_index("datetime")

hourly = df["Global_active_power"].resample("h").mean()
data = hourly.dropna().to_frame(name="consumption")

print("Training Isolation Forest...")
model = IsolationForest(
    contamination=0.02,
    random_state=42
)

# First train the model
data["anomaly"] = model.fit_predict(data[["consumption"]])

# Then save the trained model
import joblib

joblib.dump(model, "anomaly_model.pkl")
print("Anomaly model saved successfully!")
data["anomaly"] = model.fit_predict(data[["consumption"]])

data["status"] = data["anomaly"].map({
    1: "Normal",
    -1: "Anomaly"
})

anomalies = data[data["anomaly"] == -1]

print("\nANOMALY DETECTION RESULTS")
print("-------------------------")
print("Total hourly records:", len(data))
print("Normal records:", (data["anomaly"] == 1).sum())
print("Anomalies detected:", len(anomalies))

print("\nSample anomalies:")
print(anomalies.head(10))

print("\nCreating anomaly graph...")

plt.figure(figsize=(14, 6))

plt.plot(
    data.index,
    data["consumption"],
    label="Normal consumption",
    color="blue",
    alpha=0.6
)

plt.scatter(
    anomalies.index,
    anomalies["consumption"],
    color="red",
    label="Detected anomalies",
    s=15
)

plt.title("Electricity Consumption Anomaly Detection")
plt.xlabel("Date")
plt.ylabel("Global Active Power (kW)")
plt.legend()
plt.tight_layout()

plt.savefig("anomaly_detection.png")
plt.show()
data.to_csv("anomaly_results.csv")
print("Anomaly results saved successfully!")

print("\nAnomaly detection completed!")
print("Graph saved as anomaly_detection.png")
