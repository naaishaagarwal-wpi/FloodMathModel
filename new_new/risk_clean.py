import pandas as pd
import numpy as np

# -------------------------
# 1. Load CSV
# -------------------------
file_path = "data/Sheet 2-NRI_Table_Counties.csv"
data = pd.read_csv(file_path, dtype=str)  # read everything as string

# -------------------------
# 2. Fill blanks with 0
# -------------------------
data = data.fillna("0")
data.replace("", "0", inplace=True)

# -------------------------
# 3. Identify numeric vs categorical
# -------------------------
def is_numeric_column(col_values):
    """Return True if all non-zero values can be interpreted as floats"""
    try:
        for x in col_values:
            if x not in ["0", 0]:
                float(x)
        return True
    except ValueError:
        return False

categorical_cols = []
for col in data.columns:
    if is_numeric_column(data[col].values):
        # Convert to float silently
        data[col] = data[col].astype(float)
    else:
        # Only treat as categorical if it's not STATE or COUNTY
        if col not in ['STATEABBRV', 'COUNTY']:
            categorical_cols.append(col)
            # Print unique values for inspection
            print(f"Categorical column: {col}")
            print(np.unique(data[col]))
            print("-" * 40)

# -------------------------
# 4. Convert categorical columns to numeric codes
# -------------------------
for col in categorical_cols:
    data[col] = pd.Categorical(data[col]).codes

# -------------------------
# 5. Create combined FIPS code without periods
# -------------------------
data['STATEFIPS'] = data['STATEFIPS'].astype(int).astype(str).str.zfill(2)
data['COUNTYFIPS'] = data['COUNTYFIPS'].astype(int).astype(str).str.zfill(3)
data['FIPS'] = data['STATEFIPS'] + data['COUNTYFIPS']

# -------------------------
# 6. Save cleaned CSV
# -------------------------
data.to_csv("cleaned_file.csv", index=False)
print("Cleaned CSV saved as cleaned_file.csv")