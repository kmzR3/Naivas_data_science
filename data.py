import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. Loading the Data ---
# The file seems to be comma-separated despite its .xls name
# We'll load it into a pandas DataFrame
try:
    df = pd.read_excel("naivas.xls", engine="xlrd")

    print(df.head())
    print("Data loaded successfully!")
except FileNotFoundError:
    print(
        "Error: Could not find the file 'sample_-_superstore.xls'. Please check the filename and path."
    )
    exit()

print(f"\nDataset Shape: {df.shape}")  # Shows number of rows and columns
print(f"\nColumn Names:\n{df.columns.tolist()}")  # Lists all column names

# --- 2. Initial Exploration ---
print("\n--- First few rows of the dataset ---")
print(df.head())

print("\n--- Dataset Info (Data Types, Null Counts) ---")
print(df.info())

print("\n--- Basic Statistical Summary ---")
print(df.describe())  # Only shows numerical columns by default

print("\n--- Checking for Missing Values ---")
print(df.isnull().sum())

# --- 3. Data Processing / Cleaning ---
# Check for duplicate rows based on Order ID (assuming it should be unique)
duplicate_orders = df.duplicated(subset="Order ID").sum()
print(f"\nNumber of duplicate orders based on 'Order ID': {duplicate_orders}")

# Example: Convert date strings to datetime objects for easier analysis
date_columns = ["Order Date", "Ship Date"]
for col in date_columns:
    df[col] = pd.to_datetime(
        df[col], format="%m/%d/%y", errors="coerce"
    )  # Handle potential parsing errors

print("\n--- Data Types After Date Conversion ---")
print(df.info())

# --- 4. Feature Engineering ---
# Create new features like 'Order Month', 'Days to Ship'
df["Order Month"] = df["Order Date"].dt.month
df["Order Year"] = df["Order Date"].dt.year
df["Days to Ship"] = (df["Ship Date"] - df["Order Date"]).dt.days

# --- 5. Analysis and Visualization ---

# --- Sales, Quantity, Discount, Profit Overview ---
numeric_cols = ["Sales", "Quantity", "Discount", "Profit"]
print(f"\n--- Correlation between {', '.join(numeric_cols)} ---")
correlation_matrix = df[numeric_cols].corr()
print(correlation_matrix)

# Plot correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", center=0)
plt.title("Correlation Heatmap: Sales, Quantity, Discount, Profit")
plt.show()

# --- Segment Analysis ---
segment_sales = (
    df.groupby("Segment")["Sales"].agg(["sum", "mean", "count"]).reset_index()
)
segment_sales.columns = ["Segment", "Total Sales", "Average Sales", "Order Count"]
print("\n--- Sales Summary by Customer Segment ---")
print(segment_sales)

# Plot Total Sales by Segment
plt.figure(figsize=(8, 5))
sns.barplot(data=segment_sales, x="Segment", y="Total Sales", palette="viridis")
plt.title("Total Sales by Customer Segment")
plt.ylabel("Total Sales ($)")
plt.show()

# --- Category Analysis ---
category_profit = df.groupby("Category")[["Sales", "Profit"]].sum().reset_index()
print("\n--- Total Sales and Profit by Category ---")
print(category_profit)

# Plot Sales and Profit by Category
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.barplot(ax=axes[0], data=category_profit, x="Category", y="Sales", palette="Set2")
axes[0].set_title("Total Sales by Category")
axes[0].set_ylabel("Total Sales ($)")

sns.barplot(ax=axes[1], data=category_profit, x="Category", y="Profit", palette="Set1")
axes[1].set_title("Total Profit by Category")
axes[1].set_ylabel("Total Profit ($)")

plt.tight_layout()
plt.show()

# --- Discounts vs Profit Analysis ---
# Scatter plot to see relationship between discount and profit
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x="Discount", y="Profit", alpha=0.6)
plt.title("Relationship between Discount and Profit")
plt.xlabel("Discount")
plt.ylabel("Profit ($)")
plt.axhline(y=0, color="red", linestyle="--", label="Break-even line (Profit = $0)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# --- Geographic Analysis (Example: Top 10 Cities by Sales) ---
top_cities_sales = (
    df.groupby("City")["Sales"].sum().sort_values(ascending=False).head(10)
)
print("\n--- Top 10 Cities by Total Sales ---")
print(top_cities_sales)

# Plot Top 10 Cities by Sales
plt.figure(figsize=(10, 6))
top_cities_sales.plot(kind="bar", color="skyblue")
plt.title("Top 10 Cities by Total Sales")
plt.xlabel("City")
plt.ylabel("Total Sales ($)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# --- Time Series Analysis (Example: Monthly Sales Trend) ---
monthly_sales = df.groupby(["Order Year", "Order Month"])["Sales"].sum().reset_index()
monthly_sales["Date"] = pd.to_datetime(
    dict(year=monthly_sales["Order Year"], month=monthly_sales["Order Month"], day=1)
)
plt.figure(figsize=(12, 6))
plt.plot(monthly_sales["Date"], monthly_sales["Sales"], marker="o", linestyle="-")
plt.title("Monthly Total Sales Trend")
plt.xlabel("Date")
plt.ylabel("Total Sales ($)")
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)  # Rotate x-axis labels for better readability
plt.tight_layout()
plt.show()

# --- 6. Final Cleaned Dataset Preview ---
print("\n--- Processed Dataset Preview (First 5 Rows) ---")
print(
    df[
        [
            "Order ID",
            "Order Date",
            "Customer Name",
            "Segment",
            "Category",
            "Sub-Category",
            "Product Name",
            "Sales",
            "Quantity",
            "Discount",
            "Profit",
            "Order Month",
            "Order Year",
            "Days to Ship",
        ]
    ].head()
)
