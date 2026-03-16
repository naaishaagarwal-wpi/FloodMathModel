import pandas as pd

# Load CSV
df = pd.read_csv("climate_models/585.csv", dtype={"GEOID": str})

# Keep only Houston GEOID
houston_geoids = ["b'48201'"]  # Harris County
df = df[df["GEOID"].isin(houston_geoids)]

# Convert 'time' to datetime and extract year
df['year'] = pd.to_datetime(df['time']).dt.year

# Keep only years > 2024
df = df[df['year'] > 2024]

# Function to convert "X days HH:MM:SS" to total days as float
def timedelta_to_days(td_str):
    # Some entries might be NaN
    if pd.isna(td_str):
        return None
    td = pd.to_timedelta(td_str)
    return td.total_seconds() / (24*3600)  # convert seconds to days

# Apply to R columns
r_cols = ['R1mm', 'R10mm', 'R20mm', 'R95pDAYS']
for col in r_cols:
    df[col] = df[col].apply(timedelta_to_days)

# Optional: keep only relevant columns
df = df[['year', 'GEOID', 'R1mm', 'R10mm', 'R20mm', 'R95pDAYS', 'lat', 'lon', 'NAME']]

# Save filtered CSV
df.to_csv("climate_models/future_585.csv", index=False)

print("Filtered dataset saved! Rows:", len(df))