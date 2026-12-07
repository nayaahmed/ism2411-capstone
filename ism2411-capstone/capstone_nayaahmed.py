"""
ISM2411 Capstone - Retail Store Sales Analysis
Author: Naya Ahmed
Date: December 6, 2026

Business Questions: 
1. Which product category drove the most revenue, and was that consistent across all four regions?
2. Is there a seasonal pattern in sales? Which motnhs are strongest, and by how much above the monthly average?
3. What share of total revenue comes from orders above the 90th percentile (top-tier orders)?


AI Disclosure: I used Google Gemini to look up pandas aggregation and matplotlib chart formatting syntax.  
"""

import pandas as pd
import matplotlib.pyplot as plt

#1. LOAD 
DATA_FILE = "data/capstone_retail.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

#2. CLEAN 
# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing order_date because we need dates for time analysis
df = df.dropna(subset=["order_date"])

# Parse order_date and drop invalid dates like 'TBD'
df['order_date'] = pd.to_datetime(df['order_date'], format='mixed', errors='coerce')
df = df.dropna(subset=["order_date"])

# Remove "$" and "," from unit_price so we can do math with it 
df["unit_price"] = df["unit_price"].astype(str).str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)

# Remove impossible placeholder quantity (9999)
df = df[df["quantity_sold"] !=9999]

# Fill missing quantity_sold with the median value
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

# Fix spacing, capitalization, and typos in product_category
df["product_category"] = df["product_category"].str.strip().str.title()
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)

# Remove duplicate rows so orders are not counted twice 
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# - 3. DERIVED COLUMNS
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter

#4. DESCRIPTIVE SUMMARY 
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

#5. Business Question 1
# Which product category drove the most revenue, and was that consistent across all four regions? 
total_revenue = df["revenue"].sum()
category_rev = df.groupby("product_category")["revenue"].sum().sort_values(ascending=False)
print("\nQuestion 1 - Revenue by Category:")
print(category_rev)
print("\nQuestion 1 - Percentage of Total Revenue:")
print((category_rev / total_revenue) * 100)

print("\nQuestion 1 - Revenue by Region and Category:")
region_cat_rev = df.groupby(["region", "product_category"])["revenue"].sum().unstack()
print(region_cat_rev)

# Chart 1: Bar chart by region and category 
region_cat_rev.plot(kind="bar")
plt.title("Total Revenue by Region and Product Category")
plt.xlabel("Region")
plt.ylabel("Revenue ($)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/q1_category_by_region.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding 1: Electronics is the largest revenue driver across all regions, accounting for 41.44% of total revenue (followed by Furniture at 16.27% and Appliances at 15.25%). Regionally, the West ($310,464.62 in Electronics) and South ($189,534.21 in Electronics) generate the highest category sales, while Toys consistently brings in the least revenue (2.45% overall). 

#6. Business Question 2
# Is there a seasonal pattern in sales? which months are strongest, and by how much above the monthly average 
monthly_rev = df.groupby("month")["revenue"].sum()
avg_month = monthly_rev.mean()
print("\nQuestion 2 - Monthly Revenue:")
print(monthly_rev)
print("Average Monthly Revenue:", avg_month)
print("Percent Above Average by Month:")
print((monthly_rev - avg_month) / avg_month * 100)

# Chart 2: Line chart of monthly revenue
plt.figure()
plt.plot(monthly_rev.index, monthly_rev.values, marker="o")
plt.axhline(avg_month, color="red", linestyle="--", label="Monthly Average")
plt.title("Monthly Revenue vs. Monthly Average")
plt.xlabel("Month (1 to 12)")
plt.ylabel("Revenue ($)")
plt.legend()
plt.tight_layout()
plt.savefig("charts/q2_monthly_seasonality.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding 2: Yes, there is a clear seasonal spike in Q4 (October-December), while Q1 (January-March) is the slowest period. December is the strongest month at $210,190.29 (26.92% above the $165,613.80 monthly average), followed by November at $206,911.36 (+24.94%) and October at $189,501.75 (+14.42%).

#7. Business Question 3
# What share of total revenue comes from orders above the 90th percentile?
cutoff_90 = df["revenue"].quantile(0.90)
top_orders = df[df["revenue"] > cutoff_90]
other_orders = df[df["revenue"] <= cutoff_90]

top_rev = top_orders["revenue"].sum()
other_rev = other_orders["revenue"].sum()
top_pct = (top_rev / total_revenue) * 100
other_pct = (other_rev / total_revenue) * 100

print("\Question 3 - 90th Percentile Cutoff:", cutoff_90)
print("Top 10% Orders Revenue:", top_rev, f"({top_pct:.1f}%)") 
print("Other 90% Orders Revenue:", other_rev, f"({other_pct:.1f}%)")

# Chart 3: Bar chart comparing revenue share 
labels = ["Top 10% Orders", "Other 90% Orders"]
values = [top_pct, other_pct]

plt.figure()
plt.bar(labels, values, color=["orange", "steelblue"])
plt.title("Share of Total Revenue: Top 10% Orders vs. Other Orders")
plt.xlabel("Order Group")
plt.ylabel("Percent of Total Revenue (%)")
plt.tight_layout()
plt.savefig("charts/q3_top_tier_concentration.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding 3: Orders above the 90th percentile ($1,058.48) generate 52.4% of total revenue ($1,040,646.16), outperforming the remaining 90% of orders combined ($946,719.49, or 47.6%). This shows that total revenue relies heavily on a small share of high-value purchases. 

#8. SAVE CLEAN DATA
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")