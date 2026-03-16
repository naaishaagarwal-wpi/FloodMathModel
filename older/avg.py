import pandas as pd

# Load your file
df = pd.read_csv("send/historical.csv")

# Compute the overall average across years
average_total_2025usd = df["total_structural_real2025usd"].mean()

print("Average total structural cost per year (2025 USD):", average_total_2025usd)