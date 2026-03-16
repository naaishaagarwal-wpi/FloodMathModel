import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import numpy as np

# -------------------------------
# 1. Load your combined dataset
# -------------------------------
df = pd.read_csv("combined_data.csv")  # must include year, houses, claim count, rainfall metrics

# -------------------------------
# 2. Convert rainfall columns from timedelta strings to numeric days
# -------------------------------
def timedelta_to_days(td_str):
    """Convert 'XX days HH:MM:SS.sss' or 'XX days' to total days as float"""
    if pd.isna(td_str):
        return np.nan
    parts = td_str.split()
    days = float(parts[0])
    # Only parse time if it exists
    if len(parts) > 1:
        time_part = parts[1]
        if ':' in time_part:
            h, m, s = map(float, time_part.split(":"))
            days += h/24 + m/1440 + s/86400
    return days

rainfall_cols = ['R1mm', 'R10mm', 'R20mm', 'R95pDAYS']
for col in rainfall_cols:
    df[col+'_days'] = df[col].apply(timedelta_to_days)

# -------------------------------
# 3. Prepare offset (log of houses)
# -------------------------------
df['log_houses'] = np.log(df['houses'])

# -------------------------------
# 4. Fit Negative Binomial Model
# -------------------------------
# You can include any rainfall variable you want
formula = "structural_claim_count ~ R1mm_days + R10mm_days + R20mm_days + R95pDAYS_days"

nb_model = smf.glm(
    formula=formula,
    data=df,
    family=sm.families.NegativeBinomial(),
    offset=df['log_houses']
).fit()

print(nb_model.summary())

# -------------------------------
# 5. Predictions (claims per year)
# -------------------------------
df['predicted_claims'] = nb_model.predict(df, offset=df['log_houses'])

# -------------------------------
# 6. Plot Actual vs Predicted
# -------------------------------
plt.figure(figsize=(10,5))
plt.plot(df['year'], df['structural_claim_count'], label='Actual', marker='o')
plt.plot(df['year'], df['predicted_claims'], label='Predicted', marker='x')
plt.xlabel("Year")
plt.ylabel("Number of Claims")
plt.title("Actual vs Predicted Claims per Year")
plt.legend()
plt.grid(True)
plt.show()

# -------------------------------
# 7. Save numeric dataset with predictions
# -------------------------------
df.to_csv("combined_data_numeric_with_predictions.csv", index=False)
print("Saved combined numeric dataset with predictions as 'combined_data_numeric_with_predictions.csv'")