import pandas as pd

# -------------------------------
# 1. Population Data (thousands)
# -------------------------------
population_data = {
    "year": list(range(1970, 2025)),
    "population_thousands": [
        1741.913, 1799.0, 1836.2, 1880.7, 1947.1, 2028.7, 2111.9, 2180.4,
        2259.0, 2337.5, 2409.547, 2546.583, 2696.632, 2757.212, 2757.361,
        2747.17, 2782.26, 2745.987, 2730.72, 2763.975, 2835.927, 2912.041,
        2982.258, 3033.757, 3080.698, 3121.621, 3172.959, 3229.338, 3295.05,
        3359.671, 3414.304, 3483.804, 3559.095, 3618.297, 3672.286, 3733.714,
        3856.396, 3909.859, 3981.948, 4074.423, 4107.542, 4179.279, 4262.549,
        4352.419, 4454.951, 4556.559, 4622.836, 4655.798, 4676.913, 4709.243,
        4735.383, 4736.633, 4806.747, 4903.450, 5009.302  # includes 2024
    ]
}

pop_df = pd.DataFrame(population_data)

# -------------------------------
# 2. Restrict to 1978–2025
# -------------------------------
pop_df = pop_df[(pop_df["year"] >= 1978) & (pop_df["year"] <= 2025)].copy()
pop_df.reset_index(drop=True, inplace=True)

# -------------------------------
# 3. House Data
# -------------------------------
# Known: 2024 houses = 1,983,948
# We'll estimate growth backwards using population ratio

# Get 2024 population
pop_2024 = pop_df[pop_df["year"] == 2024]["population_thousands"].values[0]

# Compute approximate houses per 1k people in 2024
houses_2024 = 1983948
houses_per_1000_people = houses_2024 / pop_2024  # houses per 1000 people

# Estimate houses for all years
pop_df["houses"] = (pop_df["population_thousands"] * houses_per_1000_people).round().astype(int)

# -------------------------------
# 4. Save to CSV
# -------------------------------
pop_df.to_csv("harris_county_population_houses_1978_2025.csv", index=False)

print("CSV created successfully!")
print(pop_df.head(10))