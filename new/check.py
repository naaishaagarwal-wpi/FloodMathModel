import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# 1. Load dataset
# -------------------------------
df = pd.read_csv("new_new/county_year_merged.csv")
print(f"Total rows in dataset: {len(df)}\n")

# -------------------------------
# 2. Fill missing values for numeric columns
# -------------------------------
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols] = df[numeric_cols].fillna(0)

# -------------------------------
# 3. Check distribution of claims
# -------------------------------
plt.figure()
plt.hist(df['num_claims'], bins=50)
plt.yscale('log')
plt.xlabel("Structural Claims")
plt.ylabel("Count (log scale)")
plt.title("Distribution of Structural Claims")
plt.savefig("distribution_claims.png")
plt.close()

print("Structural Claims Summary:")
print(df['num_claims'].describe())
print("\n")

# -------------------------------
# 4. Correlations for all numeric variables
# -------------------------------
# Convert any timedelta-like rainfall columns to days
def timedelta_to_days(td_val):
    if pd.isna(td_val):
        return np.nan
    if isinstance(td_val, (int, float)):
        return float(td_val)
    parts = td_val.split()
    days = float(parts[0])
    if len(parts) > 1:
        time_part = parts[1]
        if ':' in time_part:
            h, m, s_val = map(float, time_part.split(":"))
            days += h/24 + m/1440 + s_val/86400
    return days

rainfall_cols = ['R1mm','R10mm','R20mm','R95pDAYS']
for col in rainfall_cols:
    if col in df.columns:
        df[col+'_days'] = df[col].apply(timedelta_to_days)

# Get all numeric columns to include in correlation analysis
numeric_corr_cols = df.select_dtypes(include=[np.number]).columns.tolist()

corr = df[numeric_corr_cols].corr()
print("Correlation Matrix:")
print(corr)

plt.figure(figsize=(14,12))
sns.heatmap(corr, annot=False, cmap='coolwarm')
plt.title("Correlation Matrix (All Numeric Columns)")
plt.savefig("correlation_matrix_all_numeric.png")
plt.close()

# -------------------------------
# 5. Group-level statistics
# -------------------------------
print("\nTop 10 Counties by Mean Claims:")
county_summary = df.groupby('NAME')['num_claims'].agg(['mean','std','count']).sort_values('mean', ascending=False)
print(county_summary.head(10))

print("\nYearly Summary:")
year_summary = df.groupby('year')['num_claims'].agg(['mean','std','count'])
print(year_summary)

# -------------------------------
# 6. Exposure vs Claims
# -------------------------------
plt.figure()
plt.scatter(df['housing_units'], df['num_claims'], alpha=0.3)
plt.xlabel("Number of Houses")
plt.ylabel("Structural Claims")
plt.title("Claims vs Housing Units")
plt.savefig("claims_vs_houses.png")
plt.close()

# -------------------------------
# 7. Missing data and zero inflation
# -------------------------------
print("\nMissing Data Summary:")
print(df.isna().sum())

zero_claims = (df['num_claims'] == 0).mean()
print(f"\nPercentage of zero-claim rows: {zero_claims*100:.2f}%")

# -------------------------------
# 8. Temporal trends
# -------------------------------
plt.figure(figsize=(12,5))
sns.lineplot(data=df.groupby('year')['num_claims'].mean())
plt.title("Average Structural Claims Over Time")
plt.xlabel("Year")
plt.ylabel("Mean Claims")
plt.savefig("average_claims_over_time.png")
plt.close()

# -------------------------------
# 9. Count categorical levels
# -------------------------------
num_counties = df['NAME'].nunique()
num_states = df['state'].nunique()
print(f"\nNumber of unique counties: {num_counties}")
print(f"Number of unique states: {num_states}")

# -------------------------------
# 10. Housing unit missingness
# -------------------------------
print("Rows missing housing units:", df['housing_units'].isna().sum())

# -------------------------------
# 11. Distribution of claims per county
# -------------------------------
print(df.groupby('NAME')['num_claims'].describe())

# -------------------------------
# 12. Overdispersion check
# -------------------------------
mean_claims = df['num_claims'].mean()
var_claims = df['num_claims'].var()
print(f"Mean claims: {mean_claims}, Variance: {var_claims}, Variance/Mean ratio: {var_claims/mean_claims}")

# -------------------------------
# 13. Top catastrophic years
# -------------------------------
top_years = df.groupby('year')['num_claims'].sum().sort_values(ascending=False)
print(top_years.head(10))

print("\nExploratory analysis complete. Plots saved as PNGs.")