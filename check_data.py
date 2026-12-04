import pandas as pd
import numpy as np

print("Loading dataset...")

df = pd.read_csv(
    "household_power_consumption.txt",
    sep=";",
    na_values=["?"],
    low_memory=False
)

print("Dataset loaded successfully!")

# Convert numerical columns
numeric_columns = df.columns.drop(["Date", "Time"])

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Combine Date and Time
df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    dayfirst=True
)

# Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Remove rows with missing values
df.dropna(inplace=True)

# Reset index
df.reset_index(drop=True, inplace=True)

print("\nData cleaning completed!")

print("Dataset shape after cleaning:", df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum().sum())

print("\nCleaned dataset preview:")
print(df.head())