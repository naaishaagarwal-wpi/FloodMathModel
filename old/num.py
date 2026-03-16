import pandas as pd

# ---------- Step 1: Load CSV ----------
input_csv = "houston_rain_loss_combined.csv"  # replace with your file path
df = pd.read_csv(input_csv)

# ---------- Step 2: Convert duration strings to numeric days ----------
duration_cols = ["R1mm", "R10mm", "R20mm", "R95pDAYS"]

for col in duration_cols:
    # Convert to timedelta, then to total days as float
    df[col + "_days"] = pd.to_timedelta(df[col]).dt.total_seconds() / (24 * 3600)

# ---------- Step 3: Create a numeric time index ----------
# Assumes data is sorted by year
df["time_index"] = df["year"] - df["year"].min()

# ---------- Step 4: Optional - Drop original string columns ----------
# Keep only numeric versions
df_numeric = df.drop(columns=duration_cols)

# ---------- Step 5: Save to new CSV ----------
output_csv = "processed_data_numeric.csv"
df_numeric.to_csv(output_csv, index=False)

print(f"Processed data saved to {output_csv}")
print(df_numeric.head())