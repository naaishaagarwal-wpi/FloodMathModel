import pandas as pd

# -----------------------------
# Step 1: Load all datasets
# -----------------------------
combined_df = pd.read_csv("combined_data.csv", parse_dates=["time"])
rain_df = pd.read_csv("old/houston_rain_future.csv", parse_dates=["time"])
proj_df = pd.read_csv("projections.csv")

# -----------------------------
# Step 2: Preprocess datasets
# -----------------------------
# Clean projections dataframe
proj_df = proj_df[proj_df["Migration Scenario"] == "Mid"]  # keep mid scenario
proj_df.rename(columns={
    "Year": "year",
    "Area Name": "NAME",
    "Area Code": "GEOID",
    "Total Population": "population"
}, inplace=True)
proj_df["population"] = proj_df["population"].str.replace(",", "").astype(float)  # match scale

# Ensure all names match
combined_df["NAME"] = combined_df["NAME"].str.decode('utf-8') if combined_df["NAME"].dtype == 'object' else combined_df["NAME"]
rain_df["NAME"] = rain_df["NAME"].str.decode('utf-8') if rain_df["NAME"].dtype == 'object' else rain_df["NAME"]

# -----------------------------
# Step 3: Keep only necessary columns
# -----------------------------
rain_cols = ["year", "R1mm", "R10mm", "R20mm", "R95pDAYS"]
struct_cols = ["year", "structural_claim_count", "total_structural_paid", "total_structural_real2025usd", "population_thousands", "houses"]

rain_df = rain_df[rain_cols]
combined_struct_df = combined_df[struct_cols + ["year"]].copy()
combined_struct_df["population"] = combined_struct_df["population_thousands"] * 1000

# -----------------------------
# Step 4: Combine historical data (1978-2024)
# -----------------------------
combined_struct_df = combined_struct_df.loc[:, ~combined_struct_df.columns.duplicated()]
historical_years = combined_struct_df[combined_struct_df["year"] <= 2024].copy()
historical_df = pd.merge(historical_years, rain_df, on="year", how="left")

# -----------------------------
# Step 5: Compute historical population-to-houses ratio
# -----------------------------
historical_df["pop_to_houses_ratio"] = historical_df["population"] / historical_df["houses"]

# -----------------------------
# Step 6: Create future years dataframe (2025-2060)
# -----------------------------
future_years = proj_df[proj_df["year"] > 2024].copy()
# Merge rainfall for future years
future_years = pd.merge(future_years, rain_df, on="year", how="left", suffixes=("", "_rain"))

# Estimate houses using average pop/houses ratio from historical
avg_ratio = historical_df["pop_to_houses_ratio"].mean()
future_years["houses"] = future_years["population"] / avg_ratio

# Structural claims and losses not available for future → set as NaN
future_years["structural_claim_count"] = None
future_years["total_structural_paid"] = None
future_years["total_structural_real2025usd"] = None

# -----------------------------
# Step 7: Combine historical + future
# -----------------------------
future_cols = ["year", "structural_claim_count", "total_structural_paid",
               "total_structural_real2025usd", "population", "houses",
               "R1mm", "R10mm", "R20mm", "R95pDAYS"]

future_df = future_years[future_cols]
historical_cols = ["year", "structural_claim_count", "total_structural_paid",
                   "total_structural_real2025usd", "population", "houses",
                   "R1mm", "R10mm", "R20mm", "R95pDAYS"]

final_df = pd.concat([historical_df[historical_cols], future_df], ignore_index=True)
final_df = final_df.sort_values("year")

# -----------------------------
# Step 8: Save combined dataset
# -----------------------------
final_df.to_csv("harris_county_combined_1978_2060_v2.csv", index=False)

print("Combined dataset saved as harris_county_combined_1978_2060.csv")