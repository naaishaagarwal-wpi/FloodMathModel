import pandas as pd

# Load FEMA NFIP claims Parquet
df = pd.read_parquet("old/FimaNfipClaimsV2.parquet")
df.columns = df.columns.str.lower()

# Convert date of loss to datetime
df["dateofloss"] = pd.to_datetime(df["dateofloss"], errors="coerce")

# Houston/Harris County region filter
houston = df[
    (df["latitude"].between(29.4, 30.2)) &
    (df["longitude"].between(-95.8, -94.8))
].copy()

# Filter by cause of damage — rain/snowmelt (cause code contains '4')
houston = houston[
    houston["causeofdamage"].notna() &
    houston["causeofdamage"].str.contains("4")
]

# Compute structural (building) payment
houston["structural_damage_paid"] = houston["netbuildingpaymentamount"].fillna(0)

# Keep only records with positive structural payment
houston = houston[houston["structural_damage_paid"] > 0]

# Extract year
houston["year"] = houston["dateofloss"].dt.year

# Group by year
yearly_summary = houston.groupby("year").agg(
    structural_claim_count=("id", "count"),
    total_structural_paid=("structural_damage_paid", "sum")
).reset_index()

yearly_summary.to_csv("houston_structural_damage_by_cause.csv", index=False)
print(yearly_summary.head())