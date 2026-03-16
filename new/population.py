import requests
import pandas as pd
import time

# 📌 Load your rainfall dataset
df = pd.read_csv("new/all_county_rain_clean.csv")  # cleaned version

# Extract unique (year, GEOID) pairs
unique_years = df["year"].unique()
unique_geoids = df["GEOID"].astype(str).str.zfill(5).unique()

print("Fetching population for years:", sorted(unique_years))

# Base URL for Census population estimates
BASE_URL = "https://api.census.gov/data/{year}/pep/population"

# Store results here
pop_rows = []

for year in sorted(unique_years):
    for geoid in unique_geoids:
        state_fips = geoid[:2]      # first 2 digits = state
        county_fips = geoid[2:]     # last 3 digits = county

        params = {
            "get": "POP",
            "for": f"county:{county_fips}",
            "in": f"state:{state_fips}",
            "key": "07995461b6a12672dcdc2fafd616db45d2cbd7fa"
        }

        url = BASE_URL.format(year=int(year))
        try:
            response = requests.get(url, params=params)
            data = response.json()

            # First row is header
            if len(data) > 1:
                pop_val = int(data[1][0])
            else:
                pop_val = None

            pop_rows.append({"year": int(year),
                             "GEOID": geoid,
                             "population": pop_val})

        except Exception as e:
            print(f"Error {year}-{geoid}: {e}")
            pop_rows.append({"year": int(year),
                             "GEOID": geoid,
                             "population": None})

        # Sleep to be polite to the API
        time.sleep(0.2)

# Build DataFrame
df_pop = pd.DataFrame(pop_rows)

# Merge into your rainfall data
df["GEOID"] = df["GEOID"].astype(str).str.zfill(5)
df = df.merge(df_pop, on=["year", "GEOID"], how="left")

# Save result
df.to_csv("rainfall_with_population.csv", index=False)
print("Saved rainfall_with_population.csv")