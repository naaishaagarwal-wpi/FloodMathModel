import pandas as pd

# Load parquet file
df = pd.read_parquet("FimaNfipClaimsV2.parquet")

# Save as CSV
df.to_csv("FimaNfipClaimsV2.csv", index=False)

print("Conversion complete.")
