import pandas as pd

# ===============================
# USER SETTINGS
# ===============================
FEMA_FILE = "new_new/FimaNfipClaimsV2.parquet"
OUTPUT_FILE = "new_new/fema_flood_building_claims_by_county.csv"

# Flood-related cause codes (1 = river/stream overflow, 2 = rainfall accumulation)
FLOOD_CAUSE_CODES = ["1", "2"]

# ===============================
# STEP 1 — LOAD FEMA DATA
# ===============================
print("Loading FEMA data...")
df = pd.read_parquet(FEMA_FILE)
df.columns = df.columns.str.lower()

# Ensure buildingDamageAmount is numeric
df["buildingdamageamount"] = pd.to_numeric(df["buildingdamageamount"], errors="coerce").fillna(0)

# Ensure countycode is string to preserve leading zeros
df["countycode"] = df["countycode"].astype(str).str.zfill(5)

# ===============================
# STEP 2 — FILTER FLOOD BUILDING CLAIMS
# ===============================
flood_df = df[
    (df["buildingdamageamount"] > 0) &
    (df["causeofdamage"].isin(FLOOD_CAUSE_CODES))
].copy()

# Drop rows without year or county code
flood_df = flood_df.dropna(subset=["yearofloss", "countycode"])

# Keep relevant columns: year, county, state, city, building damage
flood_df = flood_df[["yearofloss", "countycode", "state", "reportedcity", "buildingdamageamount"]]

print(f"Total flood building claims: {len(flood_df)}")

# ===============================
# STEP 3 — AGGREGATE BY YEAR, STATE, CITY, COUNTY
# ===============================
agg_df = (
    flood_df
    .groupby(["yearofloss", "state", "reportedcity", "countycode"], as_index=False)
    .agg(
        claim_count=("buildingdamageamount", "count"),
        total_building_loss_usd=("buildingdamageamount", "sum")
    )
    .sort_values(["yearofloss", "state", "countycode"])
)

# ===============================
# STEP 4 — EXPORT
# ===============================
agg_df.to_csv(OUTPUT_FILE, index=False)
print(f"Aggregation complete. Output saved to {OUTPUT_FILE}")
print(agg_df.head())