import pandas as pd

# Replace with your file path
file_path = "StormEvents_locations-ftp_v1.0_d2025_c20260224.csv.gz"

# Read directly
df = pd.read_csv(file_path, compression='gzip')

# Optional: save as uncompressed CSV
df.to_csv("your_file.csv", index=False)

print(df.head())