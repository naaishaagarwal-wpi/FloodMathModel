import pandas as pd
from pandas_datareader import data as web
from datetime import datetime

# ===============================
# USER SETTINGS
# ===============================

INPUT_FILE = "merged_updated_structural.csv"
OUTPUT_FILE = "merged_updated_structural_2025usd.csv"
BASE_YEAR = 2025   # Adjust everything to 2025 dollars

# ===============================
# STEP 1 — LOAD DATA
# ===============================

print("Loading damage dataset...")

df = pd.read_csv(INPUT_FILE)

# Expect a column named 'year' that contains numeric years
if "year" not in df.columns:
    raise KeyError("Input CSV must contain a 'year' column")

print(f"Number of records: {len(df)}")

# ===============================
# STEP 2 — DROP ZERO‑LOSS ROWS (IF ANY)
# ===============================

df = df[df["total_structural_paid"] > 0].copy()
print(f"After removing zero losses: {len(df)}")

# ===============================
# STEP 3 — GET CPI DATA FROM FRED
# ===============================

print("Pulling CPI data from FRED...")

cpi = web.DataReader(
    "CPIAUCSL",   # CPI for All Urban Consumers (monthly)
    "fred",
    start=datetime(1947, 1, 1),  # CPI series goes back decades :contentReference[oaicite:0]{index=0}
    end=datetime(2025, 12, 31)
)

# Convert monthly CPI to yearly average CPI
cpi["year"] = cpi.index.year
cpi_yearly = cpi.groupby("year")["CPIAUCSL"].mean()

if BASE_YEAR not in cpi_yearly.index:
    raise ValueError(f"CPI data for base year {BASE_YEAR} not available.")

base_cpi = cpi_yearly.loc[BASE_YEAR]

# ===============================
# STEP 4 — REBASE DAMAGE TO 2025 DOLLARS
# ===============================

print("Adjusting damage amounts for inflation...")

df["year_cpi"] = df["year"].map(cpi_yearly)

df["total_structural_real2025usd"] = (
    df["total_structural_paid"] * (base_cpi / df["year_cpi"])
)

# Clean up helper column
df = df.drop(columns=["year_cpi"])

print("Inflation adjustment complete.")

# ===============================
# STEP 5 — EXPORT
# ===============================

df.to_csv(OUTPUT_FILE, index=False)

print("Done.")
print(f"Saved to: {OUTPUT_FILE}")
print(df.head())