import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ===============================
# FILE PATHS
# ===============================
CLEANED_FILE = "new_new/merged_dataset_cleaned.csv"
OUTPUT_FILE = "new_new/fema_normalized_dataset.csv"
PLOTS_DIR = "new_new/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# ===============================
# LOAD CLEANED DATASET
# ===============================
df = pd.read_csv(CLEANED_FILE)

# Ensure numeric types
df["num_claims"] = df["num_claims"].astype(float)
df["structural_loss_usd"] = df["structural_loss_usd"].astype(float)
df["housing_units"] = df["housing_units"].astype(float)

# ===============================
# CALCULATE NORMALIZED METRICS
# ===============================
df["claims_per_1000_houses"] = df["num_claims"] / df["housing_units"] * 1000
df["loss_per_property"] = df["structural_loss_usd"] / df["housing_units"]

# ===============================
# AGGREGATE BY YEAR AND COUNTY
# ===============================
agg_county_year = df.groupby(["GEOID", "year"]).agg(
    num_claims=("num_claims", "sum"),
    total_loss_usd=("structural_loss_usd", "sum"),
    claims_per_1000_houses=("claims_per_1000_houses", "mean"),
    loss_per_property=("loss_per_property", "mean"),
    housing_units=("housing_units", "first"),
    NAME=("NAME", "first"),
    state=("state", "first"),
).reset_index()

# Save the aggregated dataset
agg_county_year.to_csv(OUTPUT_FILE, index=False)
print(f"Normalized dataset saved to {OUTPUT_FILE}")

# ===============================
# PLOTS
# ===============================

sns.set(style="whitegrid")

# 1. Total claims per year
claims_per_year = agg_county_year.groupby("year")["num_claims"].sum()
plt.figure(figsize=(12, 6))
sns.lineplot(x=claims_per_year.index, y=claims_per_year.values, marker="o")
plt.title("Total FEMA Flood Claims per Year")
plt.xlabel("Year")
plt.ylabel("Number of Claims")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "total_claims_per_year.png"))
plt.close()

# 2. Top 10 counties by mean claims
top_counties = agg_county_year.groupby("NAME")["num_claims"].mean().sort_values(ascending=False).head(10)
plt.figure(figsize=(12, 6))
sns.barplot(x=top_counties.values, y=top_counties.index, palette="Reds_r")
plt.title("Top 10 Counties by Mean Claims")
plt.xlabel("Mean Number of Claims")
plt.ylabel("County")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "top_10_counties_mean_claims.png"))
plt.close()

# 3. Distribution of claims per 1,000 houses
plt.figure(figsize=(12, 6))
sns.histplot(df["claims_per_1000_houses"], bins=50, kde=True)
plt.title("Distribution of Claims per 1,000 Housing Units")
plt.xlabel("Claims per 1,000 Houses")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "claims_per_1000_distribution.png"))
plt.close()

print(f"Plots saved in folder: {PLOTS_DIR}")

# ===============================
# OPTIONAL SUMMARY STATISTICS
# ===============================
summary = agg_county_year[["num_claims", "total_loss_usd", "claims_per_1000_houses", "loss_per_property"]].describe()
print("\nSummary statistics of normalized dataset:\n", summary)