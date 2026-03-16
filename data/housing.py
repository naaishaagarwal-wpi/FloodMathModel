import pandas as pd

# --- 1. Read main CSV ---
data = pd.read_csv("county_year_combined_complete.csv", dtype={"GEOID": str})

# --- 2. Drop all years after 2023 ---
data = data[data['year'] <= 2023]

# --- 3. Read housing units Excel ---
import pandas as pd

# Define the column names exactly as they appear in row 6
cols = ["Geographic Area", "April 1, 2020 Estimates Base", "2020", "2021", "2022", "2023", "2024"]

# Read Excel starting at row 6, read only until row 3149
housing_excel = pd.read_excel(
    "housing_units.xlsx",
    skiprows=4,        # skip the first 5 rows
    nrows=3144,        # read rows 6-3149
    usecols="A:G",     # assuming the columns are in A-G
    names=cols         # set column names explicitly
)

# Now 'Geographic Area' will exist
print(housing_excel.head())

# --- 4. Clean 'Geographic Area' to extract county NAME and state ---
# Strip leading dot and whitespace
housing_excel['Geographic Area'] = housing_excel['Geographic Area'].str.lstrip('.').str.strip()

# Keep only rows that contain a comma (county,state)
housing_excel = housing_excel[housing_excel['Geographic Area'].str.contains(',')]


# Split into NAME and state_full
housing_excel[['NAME', 'state_full']] = housing_excel['Geographic Area'].str.split(', ', n=1, expand=True)

# Strip ' County' from NAME so it matches your CSV
housing_excel['NAME'] = housing_excel['NAME'].str.replace(' County$', '', regex=True).str.strip()

# Map full state names to abbreviations
state_map = {
    'Alabama':'AL', 'Alaska':'AK', 'Arizona':'AZ', 'Arkansas':'AR',
    'California':'CA', 'Colorado':'CO', 'Connecticut':'CT', 'Delaware':'DE',
    'Florida':'FL', 'Georgia':'GA', 'Hawaii':'HI', 'Idaho':'ID',
    'Illinois':'IL', 'Indiana':'IN', 'Iowa':'IA', 'Kansas':'KS',
    'Kentucky':'KY', 'Louisiana':'LA', 'Maine':'ME', 'Maryland':'MD',
    'Massachusetts':'MA', 'Michigan':'MI', 'Minnesota':'MN', 'Mississippi':'MS',
    'Missouri':'MO', 'Montana':'MT', 'Nebraska':'NE', 'Nevada':'NV',
    'New Hampshire':'NH', 'New Jersey':'NJ', 'New Mexico':'NM', 'New York':'NY',
    'North Carolina':'NC', 'North Dakota':'ND', 'Ohio':'OH', 'Oklahoma':'OK',
    'Oregon':'OR', 'Pennsylvania':'PA', 'Rhode Island':'RI', 'South Carolina':'SC',
    'South Dakota':'SD', 'Tennessee':'TN', 'Texas':'TX', 'Utah':'UT',
    'Vermont':'VT', 'Virginia':'VA', 'Washington':'WA', 'West Virginia':'WV',
    'Wisconsin':'WI', 'Wyoming':'WY'
}

housing_excel['state'] = housing_excel['state_full'].map(state_map)

# Keep only columns we need
# Keep only columns we need and rename 2023 column
housing_2023 = housing_excel[['NAME', 'state', '2023']].rename(columns={'2023':'housing_units_2023'})


# --- 7. Merge 2023 housing units into main data ---
data = data.merge(housing_2023, on=['NAME', 'state'], how='left')

# --- 7b. Drop rows without housing after merge ---
data = data[~data['housing_units_2023'].isna()]

# Optional: check how many rows were dropped
print(f"Rows remaining after dropping missing housing: {len(data)}")

# --- 8. Compute 2023 population-to-housing ratio per county ---
ratios_2023 = data[data['year'] == 2023][['GEOID', 'population', 'housing_units_2023']].copy()
ratios_2023['pop_per_house'] = ratios_2023['population'] / ratios_2023['housing_units_2023']

# Merge the ratio back to all years
data = data.merge(ratios_2023[['GEOID', 'pop_per_house']], on='GEOID', how='left')

# --- 9. Extrapolate housing units for all years based on 2023 ratio ---
data['housing_units'] = data['population'] / data['pop_per_house']

# --- 10. Drop temporary columns ---
data.drop(columns=['pop_per_house', 'housing_units_2023'], inplace=True)

# --- 11. Save final CSV ---
data.to_csv("county_year_with_housing.csv", index=False)

print("CSV saved as 'county_year_with_housing.csv'")

num_counties = data['GEOID'].nunique()
print(f"Number of unique counties with housing data: {num_counties}")