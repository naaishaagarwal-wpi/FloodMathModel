import pandas as pd

# Load
df = pd.read_csv("data/county_year_with_housing.csv")

# Check housing unit missingness
print("Rows missing housing units:", df['housing_units'].isna().sum())

# Check distribution of claims per county
print(df.groupby('NAME')['num_claims'].describe())

# Check overdispersion
mean_claims = df['num_claims'].mean()
var_claims = df['num_claims'].var()
print(f"Mean claims: {mean_claims}, Variance: {var_claims}, Variance/Mean ratio: {var_claims/mean_claims}")

# Check top catastrophic years
top_years = df.groupby('year')['num_claims'].sum().sort_values(ascending=False)
print(top_years.head(10))