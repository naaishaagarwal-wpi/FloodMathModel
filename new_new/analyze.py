import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats
import os

# ===============================
# FILE PATHS
# ===============================
ORIG_FILE = "new_new/merged_dataset_cleaned.csv"
NORM_FILE = "new_new/fema_normalized_dataset.csv"
PLOTS_DIR = "new_new/eda_plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# ===============================
# LOAD DATA
# ===============================
orig = pd.read_csv(ORIG_FILE)
norm = pd.read_csv(NORM_FILE)

# Ensure numeric types
for df in [orig, norm]:
    numeric_cols = [
        "num_claims", "structural_loss_usd", "housing_units",
        "R1mm", "R10mm", "R20mm", "R95pDAYS",
        "R1mm_days", "R10mm_days", "R20mm_days", "R95pDAYS_days"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

# ===============================
# 1. SUMMARY STATISTICS
# ===============================
def summary_stats(df, name="Dataset"):
    print(f"\n--- {name} ---")
    print("Shape:", df.shape)
    print("\nStructural Claims Summary:")
    print(df["num_claims"].describe())
    print("\nStructural Loss Summary:")
    print(df["structural_loss_usd"].describe())
    print("\nHousing Units Summary:")
    print(df["housing_units"].describe())
    
    zero_claims = (df["num_claims"] == 0).sum()
    print(f"\nPercentage of zero-claim rows: {zero_claims / len(df) * 100:.2f}%")
    
    # Placeholder for additional numbers you want printed
    print("Custom Metric Placeholder: <INSERT NUMBER HERE>")

summary_stats(orig, "Original Dataset")
summary_stats(norm, "Normalized Dataset")

# ===============================
# 2. CORRELATION ANALYSIS (NUMERIC ONLY)
# ===============================
numeric_orig = orig.select_dtypes(include=np.number)
numeric_norm = norm.select_dtypes(include=np.number)

plt.figure(figsize=(10, 8))
sns.heatmap(numeric_orig.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Matrix - Original Dataset")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/correlation_orig.png")
plt.close()

plt.figure(figsize=(10, 8))
sns.heatmap(numeric_norm.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Matrix - Normalized Dataset")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/correlation_norm.png")
plt.close()

# ===============================
# 3. DISTRIBUTION PLOTS
# ===============================
plt.figure(figsize=(12, 6))
sns.histplot(orig["num_claims"], bins=100, log_scale=True)
plt.title("Original Claims Distribution (log scale)")
plt.xlabel("Number of Claims")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/claims_distribution_orig.png")
plt.close()

plt.figure(figsize=(12, 6))
sns.histplot(norm.get("claims_per_1000_houses", np.zeros(len(norm))), bins=50, kde=True, log_scale=True)
plt.title("Normalized Claims per 1,000 Houses Distribution (log scale)")
plt.xlabel("Claims per 1,000 Houses")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/claims_per_1000_distribution.png")
plt.close()

# ===============================
# 4. TIME TRENDS
# ===============================
plt.figure(figsize=(12, 6))
annual_claims = orig.groupby("year")["num_claims"].sum()
sns.lineplot(x=annual_claims.index, y=annual_claims.values, marker="o")
plt.title("Total Claims per Year")
plt.xlabel("Year")
plt.ylabel("Number of Claims")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/annual_claims.png")
plt.close()

# ===============================
# 5. EXTREME EVENTS & OUTLIERS
# ===============================
top_counties = orig.groupby("NAME")["num_claims"].mean().sort_values(ascending=False).head(10)
plt.figure(figsize=(12, 6))
sns.barplot(x=top_counties.values, y=top_counties.index, palette="Reds_r")
plt.title("Top 10 Counties by Mean Claims")
plt.xlabel("Mean Number of Claims")
plt.ylabel("County")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/top_10_counties.png")
plt.close()

top_years = orig.groupby("year")["num_claims"].sum().sort_values(ascending=False).head(10)
plt.figure(figsize=(12, 6))
sns.barplot(x=top_years.index.astype(str), y=top_years.values, palette="Blues_r")
plt.title("Top 10 Years by Total Claims")
plt.xlabel("Year")
plt.ylabel("Total Claims")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/top_10_years.png")
plt.close()

# ===============================
# 6. STATISTICAL TESTS
# ===============================
claims_log = np.log1p(orig["num_claims"])
k2, p = stats.normaltest(claims_log)
print(f"\nNormality test for log(num_claims+1): statistic={k2:.2f}, p-value={p:.4e}")

# Only keep numeric columns
numeric_cols = orig.select_dtypes(include=np.number).columns.tolist()
print("Numeric columns in original dataset:", numeric_cols)

# Pearson correlation loop
for col in numeric_cols:
    if col != "num_claims":  # skip self
        corr, p_val = stats.pearsonr(orig["num_claims"], orig[col])
        print(f"Pearson correlation between num_claims and {col}: r={corr:.4f}, p={p_val:.4g}")

# Add placeholders for specific numbers
print("Custom Statistical Placeholder: <INSERT NUMBERS HERE>")

# ===============================
# 7. COUNTY HOUSTON FOCUS
# ===============================
houston = orig[orig["NAME"].str.contains("Harris")]
plt.figure(figsize=(12, 6))
sns.lineplot(x="year", y="num_claims", data=houston, marker="o")
plt.title("Houston (Harris County) Claims over Time")
plt.xlabel("Year")
plt.ylabel("Number of Claims")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/houston_claims_over_time.png")
plt.close()

# Placeholder for Houston-specific numbers
print("Custom Houston Metric Placeholder: <INSERT NUMBERS HERE>")

print(f"\nEDA plots saved in folder: {PLOTS_DIR}")