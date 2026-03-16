import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

# ===============================
# STEP 1 — LOAD & PREP DATA
# ===============================

df = pd.read_csv("houston_rain_loss_combined.csv")

df["year"] = df["year"].astype(int)

# Convert rainfall duration strings to numeric days
for col in ["R1mm", "R10mm", "R20mm", "R95pDAYS"]:
    df[col + "_num"] = pd.to_timedelta(df[col]).dt.days

# Severity variable (log-transformed for stability)
df["log_loss"] = np.log1p(df["total_structural_real2025usd"])

# ===============================
# STEP 2 — NONLINEAR FEATURES
# ===============================

df["R20_squared"] = df["R20mm_num"] ** 2
df["R95_squared"] = df["R95pDAYS_num"] ** 2

# ===============================
# STEP 3 — EVENT-DRIVEN FEATURE
# ===============================

threshold = df["R20mm_num"].quantile(0.75)
df["extreme_year"] = (df["R20mm_num"] >= threshold).astype(int)

print("Extreme R20mm threshold:", threshold)
print("Number of extreme years:", df["extreme_year"].sum())

# ===============================
# STEP 4 — MODEL 1: BASELINE LINEAR
# ===============================

baseline_formula = """
log_loss ~ R1mm_num + R10mm_num + R20mm_num + R95pDAYS_num
"""

baseline_model = smf.ols(baseline_formula, data=df).fit()

print("\n==============================")
print("BASELINE MODEL")
print("==============================")
print(baseline_model.summary())

# ===============================
# STEP 5 — MODEL 2: NONLINEAR
# ===============================

nonlinear_formula = """
log_loss ~ R20mm_num + R95pDAYS_num
          + R20_squared + R95_squared
"""

nonlinear_model = smf.ols(nonlinear_formula, data=df).fit()

print("\n==============================")
print("NONLINEAR MODEL")
print("==============================")
print(nonlinear_model.summary())

# ===============================
# STEP 6 — MODEL 3: EVENT-DRIVEN
# ===============================

event_formula = """
log_loss ~ R20mm_num + extreme_year
"""

event_model = smf.ols(event_formula, data=df).fit()

print("\n==============================")
print("EVENT-DRIVEN MODEL")
print("==============================")
print(event_model.summary())

# ===============================
# STEP 7 — MODEL COMPARISON
# ===============================

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

print("Baseline R²:", round(baseline_model.rsquared, 4))
print("Nonlinear R²:", round(nonlinear_model.rsquared, 4))
print("Event Model R²:", round(event_model.rsquared, 4))

print("\nBaseline AIC:", round(baseline_model.aic, 2))
print("Nonlinear AIC:", round(nonlinear_model.aic, 2))
print("Event Model AIC:", round(event_model.aic, 2))

# ===============================
# STEP 8 — PLOTS
# ===============================

os.makedirs("mtfc_model_output", exist_ok=True)

# 1️⃣ Catastrophe threshold visualization
plt.figure(figsize=(8,5))
plt.scatter(df["R20mm_num"], df["log_loss"],
            c=df["extreme_year"], cmap="coolwarm", s=80)

plt.xlabel("R20mm Days")
plt.ylabel("Log Total Structural Loss")
plt.title("Event-Driven Catastrophe Behavior")
plt.colorbar(label="Extreme Year Indicator")
plt.savefig("mtfc_model_output/event_driven_scatter.png")
plt.close()

# 2️⃣ Predicted vs Actual (Event Model)
df["event_pred"] = event_model.predict(df)

plt.figure(figsize=(6,6))
plt.scatter(df["log_loss"], df["event_pred"], alpha=0.7)
plt.plot([df["log_loss"].min(), df["log_loss"].max()],
         [df["log_loss"].min(), df["log_loss"].max()],
         'r--')
plt.xlabel("Observed Log Loss")
plt.ylabel("Predicted Log Loss")
plt.title("Event Model: Predicted vs Observed")
plt.savefig("mtfc_model_output/event_model_fit.png")
plt.close()

print("\nAll results saved in folder: mtfc_model_output")