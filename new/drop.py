import pandas as pd
import numpy as np

# -------------------------------
# 1. Load dataset
# -------------------------------
df = pd.read_csv("data/county_year_with_housing.csv")

# -------------------------------
# 2. Drop rows with missing housing_units
# -------------------------------
df_clean = df.dropna(subset=['housing_units']).copy()

# -------------------------------
# 3. Rename columns for consistency
# -------------------------------
df_clean = df_clean.rename(columns={
    'housing_units': 'houses',
    'num_claims': 'structural_claim_count'
})

# -------------------------------
# 4. Save cleaned dataset to CSV
# -------------------------------
cleaned_csv_path = "data/county_year_with_housing_clean.csv"
df_clean.to_csv(cleaned_csv_path, index=False)
print(f"Cleaned dataset saved to: {cleaned_csv_path}")

# -------------------------------
# 5. Quick summaries
# -------------------------------
print(f"Total rows after dropping missing houses: {len(df_clean)}")
print(f"Number of unique counties: {df_clean['NAME'].nunique()}")
print(f"Number of unique states: {df_clean['state'].nunique()}")

# Check mean/variance of claims
mean_claims = df_clean['structural_claim_count'].mean()
var_claims = df_clean['structural_claim_count'].var()
print(f"Mean claims: {mean_claims:.2f}, Variance: {var_claims:.2f}, Variance/Mean ratio: {var_claims/mean_claims:.2f}")

# Check extreme years (possible catastrophes)
top_years = df_clean.groupby('year')['structural_claim_count'].sum().sort_values(ascending=False)
print("\nTop 10 years by total claims:")
print(top_years.head(10))

# Check top counties
top_counties = df_clean.groupby('NAME')['structural_claim_count'].mean().sort_values(ascending=False)
print("\nTop 10 counties by mean claims:")
print(top_counties.head(10))