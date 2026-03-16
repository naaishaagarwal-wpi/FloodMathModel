import pandas as pd

df = pd.read_csv(
    "data/county_year_with_housing_clean.csv",
    dtype={"GEOID": str}
)

# Ensure lat/lon are numeric
df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
df["lon"] = pd.to_numeric(df["lon"], errors="coerce")

# Apply bounding box filter
df_houston = df[
    (df["lat"] >= 28.8) & (df["lat"] <= 30.6) &
    (df["lon"] >= -96.2) & (df["lon"] <= -94.4)
]

print("Rows found:", len(df_houston))
print("Unique counties:", df_houston["GEOID"].unique())

df_houston.to_csv("houston_bbox_filtered_with_houses.csv", index=False)