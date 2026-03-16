import pandas as pd

# ===============================
# Load the datasets
# ===============================

rain_df = pd.read_csv("houston_county_main_precip_indices.csv")  # your rain metrics
loss_df = pd.read_csv("houston_structural_damage_by_cause_real2025.csv")  # your loss with real 2025 dollars

# ===============================
# Clean / Prepare the rain data
# ===============================

# Ensure the time column is datetime
rain_df["time"] = pd.to_datetime(rain_df["time"], errors="coerce")

# Extract just the year number
rain_df["year"] = rain_df["time"].dt.year

# If the GEOID was a byte string from your CSV,
# drop the leading b' and trailing ' — optional cleanup
rain_df["GEOID"] = rain_df["GEOID"].str.replace(r"^b'(.+)'$", r"\1", regex=True)

# ===============================
# Merge on the year
# ===============================

merged_df = pd.merge(
    rain_df,
    loss_df,
    how="left",   # keep all rain years even if no loss that year
    on="year"
)

# ===============================
# Export the combined result
# ===============================

merged_df.to_csv("houston_rain_loss_combined.csv", index=False)

print("Combined dataset saved: houston_rain_loss_combined.csv")
print(merged_df.head())