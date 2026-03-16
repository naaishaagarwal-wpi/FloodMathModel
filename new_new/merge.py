import pandas as pd

# -------------------------
# 1. Load datasets
# -------------------------
flood_df = pd.read_csv("cleaned_file.csv", dtype={"STATEFIPS": str, "COUNTYFIPS": str})
main_df = pd.read_csv("new_new/merged_dataset_cleaned.csv", dtype={"GEOID": str})

# -------------------------
# 2. Ensure FIPS codes are zero-padded
# -------------------------
flood_df["STATEFIPS"] = flood_df["STATEFIPS"].str.zfill(2)
flood_df["COUNTYFIPS"] = flood_df["COUNTYFIPS"].str.zfill(3)
main_df["GEOID"] = main_df["GEOID"].str.zfill(5)

# -------------------------
# 3. Create combined FIPS in flood_df for merge
# -------------------------
flood_df["FIPS"] = flood_df["STATEFIPS"] + flood_df["COUNTYFIPS"]

# -------------------------
# 4. Merge datasets on FIPS/GEOID
# -------------------------
# Drop duplicate STATE/COUNTY columns from flood_df
flood_cols_to_add = [c for c in flood_df.columns if c not in ["STATEABBRV", "STATEFIPS", "COUNTY", "COUNTYFIPS", "FIPS"]]

merged_df = main_df.merge(
    flood_df[["FIPS"] + flood_cols_to_add],
    left_on="GEOID",
    right_on="FIPS",
    how="left"
)

# Drop the extra 'FIPS' column
merged_df = merged_df.drop(columns=["FIPS"])

# -------------------------
# 5. Save merged dataset
# -------------------------
merged_df.to_csv("county_year_merged.csv", index=False)
print("Merged CSV saved as county_year_merged.csv")