import pandas as pd
import gzip

# Path to your SEER file (can be .txt or .txt.gz)
file_path = "us.1969_2023.singleages.through89.90plus.adjusted.txt.gz"

def parse_line(line):
    """Extract only year, state_fips, county_fips, and population from a single line."""
    year = int(line[0:4])
    state_fips = line[6:8]
    county_fips = line[8:11]
    population = int(line[18:26])
    geoid = state_fips.zfill(2) + county_fips.zfill(3)
    return geoid, year, population

data = []

# Use gzip.open if reading directly from .gz
with gzip.open(file_path, "rt") as f:
    for line in f:
        data.append(parse_line(line))

# Convert to DataFrame
df = pd.DataFrame(data, columns=["GEOID", "year", "population"])

# Aggregate to total county population per year
df_county_year = df.groupby(["GEOID", "year"], as_index=False)["population"].sum()

print(df_county_year.head())
print("Total rows:", len(df_county_year))

output_file = "county_population_1969_2023.csv"
df_county_year.to_csv(output_file, index=False)

print(f"Saved CSV to {output_file}")