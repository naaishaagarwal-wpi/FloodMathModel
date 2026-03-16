import pandas as pd

# Load the original CSV
df = pd.read_csv("old/houston_precip_indices.csv")

# Clean GEOID column
# Convert to string first (in case some are already numeric)
df["GEOID"] = (
    df["GEOID"]
    .astype(str)
    .str.replace("b'", "", regex=False)
    .str.replace("'", "", regex=False)
)

# Convert to numeric (optional but recommended for FIPS handling)
df["GEOID"] = pd.to_numeric(df["GEOID"], errors="coerce")

# Save cleaned dataset
df.to_csv("houston_precip_indices_cleaned.csv", index=False)

print("Cleaned CSV created: houston_precip_indices_cleaned.csv")