import pandas as pd

# Load the original CSV
df = pd.read_csv("data/county_year_combined_complete.csv", dtype={"GEOID": str})

print([g for g in df["GEOID"].unique() if g.startswith("48")])

print(df["GEOID"].head(20))
print(df["GEOID"].dtype)
print(df["GEOID"].unique()[:10])

# Filter for Harris County (Houston area)
df_houston = df[df["GEOID"].isin([
    "48201", "48167", "48039", "48157",
    "48473", "48339", "48291", "48071"
])]

print("Houston rows found:", len(df_houston))
print("Unique GEOIDs in result:", df_houston["GEOID"].unique())

# Keep only the relevant columns

# Optional: rename year column for consistency
df_houston = df_houston.rename(columns={"yearofloss": "year"})

# Save the filtered dataset
df_houston.to_csv("houston_and_more_claims_year_loss_only.csv", index=False)

print("Filtered CSV created: houston_claims_year_loss_only.csv")