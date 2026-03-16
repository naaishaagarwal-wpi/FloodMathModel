# ===============================
# FREQUENCY MODEL: CLAIM COUNT
# ===============================

import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

# -------------------------------
# 1. Load Data
# -------------------------------
df = pd.read_csv("processed_data_numeric.csv")

# -------------------------------
# 2. Ensure correct column names
# -------------------------------
# Numeric columns we will use:
# structural_claim_count, R20mm_days, R95pDAYS_days, time_index
required_cols = ["structural_claim_count", "R20mm_days", "R95pDAYS_days", "time_index", "year"]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found in the CSV!")

# -------------------------------
# 3. Basic Exploration
# -------------------------------
print("Summary Statistics:")
print(df[["structural_claim_count", "R20mm_days", "R95pDAYS_days", "time_index"]].describe())

print("\nMean vs Variance of Claim Count:")
mean_claims = df["structural_claim_count"].mean()
var_claims = df["structural_claim_count"].var()
print("Mean:", mean_claims)
print("Variance:", var_claims)

# -------------------------------
# 4. Fit Poisson Regression
# -------------------------------
poisson_model = smf.glm(
    formula="structural_claim_count ~ R20mm_days + R95pDAYS_days + time_index",
    data=df,
    family=sm.families.Poisson()
).fit()

print("\n==============================")
print("POISSON MODEL RESULTS")
print("==============================")
print(poisson_model.summary())

# -------------------------------
# 5. Check Overdispersion
# -------------------------------
dispersion = poisson_model.deviance / poisson_model.df_resid
print("\nDispersion Statistic:", dispersion)

if dispersion > 1.5:
    print("\nOverdispersion detected. Fitting Negative Binomial model...\n")
    
    nb_model = smf.glm(
        formula="structural_claim_count ~ R20mm_days + R95pDAYS_days + time_index",
        data=df,
        family=sm.families.NegativeBinomial()
    ).fit()
    
    final_model = nb_model
    
    print("==============================")
    print("NEGATIVE BINOMIAL MODEL RESULTS")
    print("==============================")
    print(nb_model.summary())
    
else:
    print("\nNo major overdispersion detected. Using Poisson model.")
    final_model = poisson_model

# -------------------------------
# 6. Interpret Coefficients
# -------------------------------
print("\nMultiplicative Effects (exp(beta)):")
print(np.exp(final_model.params))

# -------------------------------
# 7. Add Predicted Values
# -------------------------------
df["predicted_claims"] = final_model.predict(df)

# -------------------------------
# 8. Plot Actual vs Predicted
# -------------------------------
plt.figure(figsize=(10,6))
plt.plot(df["year"], df["structural_claim_count"], label="Actual", marker='o')
plt.plot(df["year"], df["predicted_claims"], label="Predicted", marker='x')
plt.xlabel("Year")
plt.ylabel("Claim Count")
plt.title("Actual vs Predicted Claim Frequency")
plt.legend()
plt.grid(True)
plt.show()

# -------------------------------
# 9. Model Fit Metrics
# -------------------------------
print("\nAIC:", final_model.aic)
print("BIC:", final_model.bic)