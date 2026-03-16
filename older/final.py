import pandas as pd

# -----------------------------
# Load historical dataset
# -----------------------------
df_hist = pd.read_csv("merged_updated_structural_2025usd.csv")

# -----------------------------
# Load future dataset
# -----------------------------
df_future = pd.read_csv("merged_updated_structural.csv")

# -----------------------------
# Make sure columns match exactly
# -----------------------------
df_future.columns = df_hist.columns

# -----------------------------
# Keep only 2026+
# -----------------------------
df_future = df_future[df_future["year"] >= 2026]

# -----------------------------
# Combine datasets
# -----------------------------
df_combined = pd.concat([df_hist, df_future], ignore_index=True)

# -----------------------------
# Save final dataset
# -----------------------------
df_combined.to_csv("historical_plus_future_2026_onward.csv", index=False)

print("Merged dataset created successfully.")