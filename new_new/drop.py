import pandas as pd

# Load the merged dataset
df = pd.read_csv("new_new/merged_dataset.csv")

# Drop rows with missing housing_units
df_clean = df.dropna(subset=["housing_units"])

# Save the cleaned dataset
df_clean.to_csv("new_new/merged_dataset_cleaned.csv", index=False)

print(f"Rows before cleaning: {len(df)}")
print(f"Rows after dropping missing housing_units: {len(df_clean)}")