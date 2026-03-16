import pandas as pd

# -------------------------------
# 1. Load your datasets
# -------------------------------
# Rainfall + claims data
df_claims = pd.read_csv("houston_rain_loss_combined.csv")  # replace with your path

# Population + houses data
df_pop = pd.read_csv("harris_county_population_houses_1978_2025.csv")  # replace with your path

# -------------------------------
# 2. Convert rainfall columns to numeric (optional)
# Assuming you already converted R1mm, R10mm, R20mm, R95pDAYS to days)
# -------------------------------
# Example if the conversion has already been done in previous steps
# Otherwise, you can add conversion here

# -------------------------------
# 3. Merge datasets on 'year'
# -------------------------------
df_combined = pd.merge(df_claims, df_pop, on="year", how="left")

# -------------------------------
# 4. Save combined CSV
# -------------------------------
df_combined.to_csv("combined_data.csv", index=False)

print("Combined CSV saved as 'combined_data.csv'")
print(df_combined.head())