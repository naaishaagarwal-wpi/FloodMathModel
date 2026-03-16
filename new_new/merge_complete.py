import pandas as pd

# ===============================
# FILE PATHS
# ===============================
BASE_FILE = "data/county_year_with_housing.csv"  # housing dataset with GEOID, year, population, etc.
FEMA_CLAIMS_FILE = "new_new/fema_flood_building_claims_by_county.csv"
OUTPUT_FILE = "new_new/merged_dataset.csv"

# ===============================
# LOAD DATA
# ===============================
base_df = pd.read_csv(BASE_FILE, dtype={"GEOID": str})
claims_df = pd.read_csv(FEMA_CLAIMS_FILE, dtype={"countycode": str})

# Standardize column names
claims_df.columns = claims_df.columns.str.lower()

# ===============================
# ENSURE CONSISTENT FORMATS
# ===============================
# Preserve leading zeros in GEOID / countycode
base_df["GEOID"] = base_df["GEOID"].str.zfill(5)
claims_df["countycode"] = claims_df["countycode"].str.zfill(5)

# Ensure year columns are integers
base_df["year"] = base_df["year"].astype(int)
claims_df["yearofloss"] = claims_df["yearofloss"].astype(int)

# ===============================
# MERGE FEMA CLAIMS INTO HOUSING DATASET
# ===============================
merged_df = base_df.merge(
    claims_df[["countycode", "yearofloss", "total_building_loss_usd", "claim_count"]],
    left_on=["GEOID", "year"],
    right_on=["countycode", "yearofloss"],
    how="left"
)

# ===============================
# UPDATE STRUCTURAL LOSS & CLAIM COUNT
# ===============================
merged_df["structural_loss"] = merged_df["total_building_loss_usd"].fillna(0)
merged_df["structural_loss_usd"] = merged_df["total_building_loss_usd"].fillna(0)
merged_df["structural_claim_count"] = merged_df["claim_count"].fillna(0)

# ===============================
# CLEANUP TEMPORARY COLUMNS
# ===============================
merged_df = merged_df.drop(columns=["countycode", "yearofloss", "claim_count", "total_building_loss_usd"])

# ===============================
# SAVE FINAL MERGED DATASET
# ===============================
merged_df.to_csv(OUTPUT_FILE, index=False)
print(f"Merged dataset saved to {OUTPUT_FILE}")
print(merged_df.head())