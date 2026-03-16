import pandas as pd

# --- 1. Read CSVs ---
population = pd.read_csv("county_population_1969_2023.csv", dtype={"GEOID": str})
rain = pd.read_csv("new/all_county_rain_clean.csv", dtype={"GEOID": str})
loss = pd.read_csv("new/national_structural_loss_by_county_year.csv", dtype={"countycode": str})

# --- 2. Align column names ---
loss = loss.rename(columns={"countycode": "GEOID"})

# --- 3. Merge datasets ---
# Merge population with rain first
pop_rain = pd.merge(population, rain, on=["GEOID", "year"], how="left")

# Then merge with loss data
full_data = pd.merge(pop_rain, loss, on=["GEOID", "year"], how="left")

# --- 4. Drop rows with any missing values ---
full_data = full_data.dropna()

# --- 5. Save combined dataset ---
full_data.to_csv("county_year_combined_complete.csv", index=False)

print("Combined CSV with complete rows saved as 'county_year_combined_complete.csv'")