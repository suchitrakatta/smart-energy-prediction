import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("Loading cleaned dataset...")

df = pd.read_csv(
    "household_power_consumption.txt",
    sep=";",
    na_values=["?"],
    low_memory=False
)

numeric_columns = df.columns.drop(["Date", "Time"])

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    dayfirst=True
)

df.dropna(inplace=True)

# Convert minute-level data into hourly data
df = df.set_index("datetime")

hourly_data = df["Global_active_power"].resample("h").mean()

# Graph 1: Electricity consumption over time
plt.figure(figsize=(12, 5))
plt.plot(hourly_data.index, hourly_data)
plt.title("Electricity Consumption Over Time")
plt.xlabel("Date")
plt.ylabel("Global Active Power (kW)")
plt.tight_layout()
plt.show()

# Graph 2: Consumption distribution
plt.figure(figsize=(10, 5))
sns.histplot(hourly_data.dropna(), bins=40, kde=True)
plt.title("Electricity Consumption Distribution")
plt.xlabel("Global Active Power (kW)")
plt.tight_layout()
plt.show()

# Graph 3: Average consumption by hour
hourly_usage = df.groupby(
    df.index.hour
)["Global_active_power"].mean()

plt.figure(figsize=(10, 5))
hourly_usage.plot(kind="bar")
plt.title("Average Electricity Consumption by Hour")
plt.xlabel("Hour of the Day")
plt.ylabel("Average Power (kW)")
plt.tight_layout()
plt.show()

print("EDA completed successfully!")