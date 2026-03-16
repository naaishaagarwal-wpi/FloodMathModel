import pandas as pd

# -----------------------------
# Load both datasets
# -----------------------------
df_claims = pd.read_csv("houston_claims_year_loss_only.csv")  
df_structural = pd.read_csv("final_model/data_processed/harris_county_combined_1978_2060_v2.csv")

# -----------------------------
# Merge on year
# -----------------------------
df_merged = df_structural.merge(
    df_claims[["year", "claim_count", "total_building_loss_usd"]],
    on="year",
    how="left"
)

# -----------------------------
# Replace structural columns
# -----------------------------
df_merged["structural_claim_count"] = df_merged["claim_count"]
df_merged["total_structural_paid"] = df_merged["total_building_loss_usd"]

# Optional: drop the temporary columns
df_merged = df_merged.drop(columns=["claim_count", "total_building_loss_usd"])

# -----------------------------
# Save final dataset
# -----------------------------
df_merged.to_csv("merged_updated_structural.csv", index=False)

print("Merged dataset saved as: merged_updated_structural.csv")