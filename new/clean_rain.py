import pandas as pd

# Load the CSV
df = pd.read_csv("new/all_county_rain.csv")

# 1️⃣ Convert 'time' to just the year
df['year'] = pd.to_datetime(df['time'], errors='coerce').dt.year

# 2️⃣ Convert rainfall columns to numeric days
rain_cols = ['R1mm','R10mm','R20mm','R95pDAYS']

for col in rain_cols:
    # Convert 'X days HH:MM:SS' to float days
    df[col] = pd.to_timedelta(df[col]).dt.total_seconds() / (24*3600)  # seconds → days

# 3️⃣ Clean NAME column (remove b' and ')
df['NAME'] = df['NAME'].astype(str).str.replace("b'", "", regex=False).str.replace("'", "", regex=False)

# Optional: reorder columns
cols = ['year','GEOID'] + rain_cols + ['lat','lon','NAME']
df = df[cols]

# Save cleaned CSV
df.to_csv("houston_precip_indices_cleaned.csv", index=False)

print("✅ Cleaned CSV saved as 'houston_precip_indices_cleaned.csv'")