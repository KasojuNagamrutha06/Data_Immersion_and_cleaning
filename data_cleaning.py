# =========================================================
# DATA IMMERSION & WRANGLING 
# Sample Superstore Dataset
# =========================================================

# -----------------------------
# 1. IMPORT LIBRARIES
# -----------------------------
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# -----------------------------
# 2. LOAD DATASET
# -----------------------------
# Replace with your actual file path
df = pd.read_csv("SampleSuperstore.csv")

# -----------------------------
# 3. BASIC DATA EXPLORATION
# -----------------------------
print("\n========== FIRST 5 ROWS ==========\n")
print(df.head())

print("\n========== DATASET SHAPE ==========\n")
print(df.shape)

print("\n========== COLUMN NAMES ==========\n")
print(df.columns)

print("\n========== DATA TYPES ==========\n")
print(df.info())

print("\n========== SUMMARY STATISTICS ==========\n")
print(df.describe())

# -----------------------------
# 4. STANDARDIZE COLUMN NAMES
# -----------------------------
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
    .str.replace("-", "_")
)

print("\n========== CLEANED COLUMN NAMES ==========\n")
print(df.columns)

# -----------------------------
# 5. CHECK MISSING VALUES
# -----------------------------
print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())

# Fill missing values if any
# Example:
# df["postal_code"].fillna(df["postal_code"].mode()[0], inplace=True)

# -----------------------------
# 6. CHECK DUPLICATES
# -----------------------------
print("\n========== DUPLICATE ROWS ==========\n")
print(df.duplicated().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

print("\nDuplicates removed successfully.")

# -----------------------------
# 7. CHECK DATA TYPES
# -----------------------------
print("\n========== DATA TYPES AFTER CLEANING ==========\n")
print(df.dtypes)

# -----------------------------
# 8. CONVERT DATA TYPES
# -----------------------------
# Convert postal code to string
if "postal_code" in df.columns:
    df["postal_code"] = df["postal_code"].astype(str)

# Convert sales/profit/discount to numeric
numeric_cols = ["sales", "profit", "discount", "quantity"]

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# -----------------------------
# 9. STANDARDIZE TEXT COLUMNS
# -----------------------------
text_cols = [
    "ship_mode",
    "segment",
    "country",
    "city",
    "state",
    "region",
    "category",
    "sub_category"
]

for col in text_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.title()

print("\n========== TEXT STANDARDIZATION COMPLETE ==========\n")

# -----------------------------
# 10. FEATURE ENGINEERING
# -----------------------------

# Profit Margin
df["profit_margin"] = round(df["profit"] / df["sales"], 2)

# Discount Category
df["discount_level"] = df["discount"].apply(
    lambda x: "High" if x > 0.2 else "Low"
)

# Loss Indicator
df["loss"] = df["profit"].apply(
    lambda x: "Loss" if x < 0 else "Profit"
)

print("\n========== FEATURE ENGINEERING COMPLETE ==========\n")

# -----------------------------
# 11. OUTLIER DETECTION
# -----------------------------
print("\n========== OUTLIER CHECK ==========\n")

plt.figure(figsize=(10, 5))
sns.boxplot(x=df["sales"])
plt.title("Sales Outlier Detection")
plt.show()

plt.figure(figsize=(10, 5))
sns.boxplot(x=df["profit"])
plt.title("Profit Outlier Detection")
plt.show()

# -----------------------------
# 12. BUSINESS INSIGHTS
# -----------------------------
print("\n========== TOTAL SALES ==========\n")
print(df["sales"].sum())

print("\n========== TOTAL PROFIT ==========\n")
print(df["profit"].sum())

print("\n========== SALES BY CATEGORY ==========\n")
print(df.groupby("category")["sales"].sum())

print("\n========== PROFIT BY REGION ==========\n")
print(df.groupby("region")["profit"].sum())

print("\n========== TOP 10 STATES BY SALES ==========\n")
print(
    df.groupby("state")["sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

# -----------------------------
# 13. DATA VALIDATION
# -----------------------------
print("\n========== FINAL DATASET INFO ==========\n")
print(df.info())

print("\n========== FINAL NULL VALUES ==========\n")
print(df.isnull().sum())

print("\n========== FINAL DUPLICATES ==========\n")
print(df.duplicated().sum())

# -----------------------------
# 14. EXPORT CLEANED DATASET
# -----------------------------
df.to_csv("cleaned_superstore.csv", index=False)

print("\n========== CLEANED DATASET SAVED ==========\n")

# -----------------------------
# 15. CREATE DATA DICTIONARY
# -----------------------------
data_dictionary = pd.DataFrame({
    "Column_Name": df.columns,
    "Data_Type": df.dtypes.values,
    "Description": [
        "Shipping method used",
        "Customer segment",
        "Country name",
        "City name",
        "State name",
        "Postal code",
        "Region name",
        "Product category",
        "Product sub-category",
        "Sales amount",
        "Quantity sold",
        "Discount applied",
        "Profit earned",
        "Profit margin ratio",
        "Discount category level",
        "Loss or profit indicator"
    ]
})

data_dictionary.to_csv("data_dictionary.csv", index=False)

print("\n========== DATA DICTIONARY CREATED ==========\n")

# -----------------------------
# 16. VISUALIZATIONS
# -----------------------------

# Sales by Category
plt.figure(figsize=(8, 5))
sns.barplot(
    x=df.groupby("category")["sales"].sum().index,
    y=df.groupby("category")["sales"].sum().values
)
plt.title("Sales by Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.show()

# Profit by Region
plt.figure(figsize=(8, 5))
sns.barplot(
    x=df.groupby("region")["profit"].sum().index,
    y=df.groupby("region")["profit"].sum().values
)
plt.title("Profit by Region")
plt.xlabel("Region")
plt.ylabel("Total Profit")
plt.show()

# Discount vs Profit
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="discount", y="profit")
plt.title("Discount vs Profit")
plt.show()

print("\n========== TASK-1 COMPLETED SUCCESSFULLY ==========\n")