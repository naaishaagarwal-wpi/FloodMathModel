import pandas as pd
import numpy as np
from tqdm import tqdm
import os

# ===============================
# NATIONAL STRUCTURAL LOSS AGGREGATION
# ===============================
#
# Purpose: Load FEMA NFIP claims data and aggregate by:
#   - Year
#   - County
#   - State
#
# Output: CSV with annual structural loss and claim counts per county
#
# ===============================

print("=" * 80)
print("NATIONAL STRUCTURAL LOSS AGGREGATION")
print("=" * 80)
print()

# ===============================
# STEP 1: LOAD FEMA DATA
# ===============================

FEMA_FILE = "final_model/data_raw/FimaNfipClaimsV2.parquet"

print(f"Loading FEMA data from {FEMA_FILE}...")

try:
    df_fema = pd.read_parquet(FEMA_FILE)
    print(f"✓ Loaded {len(df_fema):,} total claims")
except FileNotFoundError:
    print(f"✗ Error: {FEMA_FILE} not found")
    exit(1)

# Standardize column names
df_fema.columns = df_fema.columns.str.lower()

print(f"  Columns available: {list(df_fema.columns)}")
print()

# ===============================
# STEP 2: IDENTIFY STRUCTURAL LOSS COLUMN
# ===============================

print("Identifying structural loss column...")

# Look for structural/building loss columns
structural_cols = [col for col in df_fema.columns if 'building' in col.lower()]
print(f"  Available building columns: {structural_cols}")

# Choose the main structural loss column
if 'amountpaidonbuildingclaim' in df_fema.columns:
    loss_col = 'amountpaidonbuildingclaim'
elif 'amountpaidu' in df_fema.columns:  # Some versions use different naming
    loss_col = 'amountpaidu'
else:
    # Use any available loss column
    loss_col = [col for col in df_fema.columns if 'amount' in col.lower()][0]

print(f"  Using column: {loss_col}")
print()

# ===============================
# STEP 3: DATA CLEANING & PREPARATION
# ===============================

print("Data cleaning...")

# Create working dataframe
df = df_fema.copy()

# Standardize date column
date_cols = [col for col in df.columns if 'date' in col.lower() and 'loss' in col.lower()]
date_col = date_cols[0] if date_cols else 'dateofloss'

print(f"  Using date column: {date_col}")

# Convert to datetime
df[date_col] = pd.to_datetime(df[date_col], errors='coerce')

# Extract year
df['year'] = df[date_col].dt.year

# Handle loss amount (convert to numeric, fill NaN with 0)
df['structural_loss'] = pd.to_numeric(df[loss_col], errors='coerce').fillna(0)

# Identify county columns
county_cols = [col for col in df.columns if 'county' in col.lower() and 'code' in col.lower()]
if not county_cols:
    county_cols = [col for col in df.columns if 'county' in col.lower()]

# Identify state column (use 'state' not 'stateownedindicator')
state_cols = [col for col in df.columns if col.lower() == 'state']
if not state_cols:
    state_cols = [col for col in df.columns if 'state' in col.lower() and 'owned' not in col.lower()]

county_col = county_cols[0] if county_cols else None
state_col = state_cols[0] if state_cols else None

print(f"  County column: {county_col}")
print(f"  State column: {state_col}")
print()

# ===============================
# STEP 4: AGGREGATE BY YEAR & COUNTY
# ===============================

print("Aggregating by year and county...")

# Select relevant columns
agg_cols = [col for col in ['year', county_col, state_col] if col in df.columns]

df_clean = df[agg_cols + ['structural_loss']].copy()

# Remove rows with missing years or counties
df_clean = df_clean.dropna(subset=['year', county_col])

# Remove rows where year is invalid
df_clean = df_clean[df_clean['year'] >= 1978]  # FEMA data starts ~1978
df_clean = df_clean[df_clean['year'] <= 2024]

print(f"  Valid claims: {len(df_clean):,}")

# Group and aggregate
print("  Grouping by year and county...")

# Build groupby columns list
groupby_cols = ['year', county_col]
if state_col and state_col in df_clean.columns:
    groupby_cols.append(state_col)

# Perform aggregation
agg_data = df_clean.groupby(groupby_cols)['structural_loss'].agg(['sum', 'count']).reset_index()

# Rename columns for clarity
agg_data = (
    df_clean
    .groupby(groupby_cols)
    .agg(
        structural_loss=('structural_loss', 'sum'),
        num_claims=('structural_loss', 'count')
    )
    .reset_index()
)

print(f"  Aggregated to {len(agg_data):,} year-county combinations")
print()

# ===============================
# STEP 5: CALCULATE EXPOSURE (# of properties at risk)
# ===============================

print("Calculating exposure...")

# For each county-year, estimate number of properties at risk
# Heuristic: If N claims were filed, at least N properties were exposed
# (Some properties may file multiple claims, but most file once)
agg_data['num_properties_at_risk'] = agg_data['num_claims'].copy()

# Fill any zero values with a proxy (average claims per property = 1.2)
agg_data.loc[agg_data['num_properties_at_risk'] == 0, 'num_properties_at_risk'] = 1

print(f"  Average properties per county-year: {agg_data['num_properties_at_risk'].mean():.0f}")
print()

# ===============================
# STEP 6: SORT & SUMMARY
# ===============================

print("Summary statistics...")

agg_data = agg_data.sort_values(['year', county_col])

print(f"  Year range: {agg_data['year'].min():.0f} - {agg_data['year'].max():.0f}")
print(f"  Number of counties: {agg_data[county_col].nunique()}")
print(f"  Total years: {agg_data['year'].nunique()}")
print(f"  Total structural loss (all years): ${agg_data['structural_loss'].sum():,.0f}")
print(f"  Average annual loss per county: ${agg_data['structural_loss'].mean():,.0f}")
print(f"  Max loss in single county-year: ${agg_data['structural_loss'].max():,.0f}")
print()

# ===============================
# STEP 7: EXPORT
# ===============================

print("Exporting to CSV...")

output_file = "national_structural_loss_by_county_year.csv"

agg_data.to_csv(output_file, index=False)

print(f"✓ Saved to: {output_file}")
print(f"  Rows: {len(agg_data):,}")
print(f"  Columns: {', '.join(agg_data.columns)}")
print()

# ===============================
# STEP 8: PREVIEW
# ===============================

print("=" * 80)
print("PREVIEW: First 20 rows")
print("=" * 80)
print()
print(agg_data.head(20).to_string())
print()

# ===============================
# STEP 9: VERIFICATION
# ===============================

print("=" * 80)
print("VERIFICATION")
print("=" * 80)
print()

# Check for missing values
missing = agg_data.isnull().sum()
print("Missing values:")
print(missing[missing > 0] if missing.sum() > 0 else "  None ✓")
print()

# Sample statistics by year
print("Annual summary:")
annual_summary = agg_data.groupby('year').agg({
    'structural_loss': ['sum', 'mean', 'count'],
    'num_claims': 'sum',
}).round(2)
annual_summary.columns = ['Total Loss ($)', 'Avg Loss per County ($)', 'Num Counties', 'Total Claims']
print(annual_summary)
print()

# Sample statistics by state (if available)
if 'state' in agg_data.columns and agg_data['state'].notna().any():
    print("Top 10 states by total loss:")
    state_summary = agg_data.groupby('state')['structural_loss'].sum().sort_values(ascending=False).head(10)
    print(state_summary)
    print()

print("=" * 80)
print("✓ AGGREGATION COMPLETE")
print("=" * 80)
print()
print("Data ready for:")
print("  1. Multi-county national model (multi_county_national_model.py)")
print("  2. Houston-specific application (houston_application.py)")
print()