import pandas as pd
import numpy as np

# Regression libraries
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.discrete.count_model import ZeroInflatedPoisson

# Machine learning
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# ===============================
# STEP 0 — LOAD COMBINED RAIN + LOSS DATA
# ===============================

df = pd.read_csv("houston_rain_loss_combined.csv")

# Ensure the year and numeric predictors are correct types
df["year"] = df["year"].astype(int)

# Convert your "days ..." columns into numeric values
# Here we convert the number of days (count) rather than total time
# Python can parse "X days HH:MM:SS" → take the .days part
for col in ["R1mm", "R10mm", "R20mm", "R95pDAYS"]:
    df[col + "_num"] = pd.to_timedelta(df[col]).dt.days

# Clean the target variable
df["structural_claim_count"] = df["structural_claim_count"].fillna(0).astype(int)

print("Data prepared. Sample:")
print(df[["year", "structural_claim_count", "R1mm_num", "R10mm_num", "R20mm_num", "R95pDAYS_num"]].head())

# ===============================
# DEFINE FORMULAS FOR MODELS
# ===============================

# Single‑predictor formulas
poisson_formulas = {
    "R1mm":    "structural_claim_count ~ R1mm_num",
    "R10mm":   "structural_claim_count ~ R10mm_num",
    "R20mm":   "structural_claim_count ~ R20mm_num",
    "R95pDAYS":"structural_claim_count ~ R95pDAYS_num"
}

# Multivariable formula
multi_formula = "structural_claim_count ~ R1mm_num + R10mm_num + R20mm_num + R95pDAYS_num"

# ===============================
# STEP 1 — POISSON REGRESSION
# ===============================

print("\n=== Poisson Regression Results (Single Predictors) ===")

for name, formula in poisson_formulas.items():
    try:
        model = smf.glm(formula=formula,data=df,family=sm.families.Poisson()).fit()
        print(f"\nPoisson model using {name}:")
        print(model.summary())
    except Exception as e:
        print(f"Poisson failed for {name}: {e}")

print("\n=== Multivariable Poisson Regression ===")
try:
    poisson_multi = smf.glm(formula=multi_formula,data=df,family=sm.families.Poisson()).fit()
    print(poisson_multi.summary())
except Exception as e:
    print("Multivariable Poisson failed:", e)

# ===============================
# STEP 2 — NEGATIVE BINOMIAL REGRESSION
# ===============================

print("\n=== Negative Binomial Regression ===")
try:
    nb_model = smf.glm(formula=multi_formula, data=df, family=sm.families.NegativeBinomial()).fit()
    print(nb_model.summary())
except Exception as e:
    print("Negative Binomial failed:", e)

# ===============================
# STEP 3 — ZERO-INFLATED POISSON (ZIP)
# ===============================

print("\n=== Zero‑Inflated Poisson Regression ===")

try:
    endog = df["structural_claim_count"].values
    exog = sm.add_constant(df[["R1mm_num", "R10mm_num", "R20mm_num", "R95pDAYS_num"]])
    zip_model = ZeroInflatedPoisson(endog, exog, exog_infl=exog, inflation="logit").fit()
    print(zip_model.summary())
except Exception as e:
    print("Zero‑inflated Poisson failed:", e)

# ===============================
# STEP 4 — RANDOM FOREST (Baseline Nonlinear Model)
# ===============================

print("\n=== Random Forest Regression (Baseline) ===")

X = df[["R1mm_num", "R10mm_num", "R20mm_num", "R95pDAYS_num"]]
y = df["structural_claim_count"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

pred = rf.predict(X_test)
mse = mean_squared_error(y_test, pred)
print(f"Random Forest MSE: {mse:.2f}")

print("Feature Importance (Rain variables):")
for feature, imp in zip(X.columns, rf.feature_importances_):
    print(f"   {feature:^10}: {imp:.3f}")


# ===============================
# STEP 5 — VISUALIZE, SAVE OUTPUT, AND COMPUTE RMSE/R²
# ===============================

import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
import os

# Create folder for plots and output
output_folder = "model_plots"
os.makedirs(output_folder, exist_ok=True)
output_text_file = os.path.join(output_folder, "model_summaries.txt")

# Helper function to plot predicted vs observed and compute metrics
def plot_pred_vs_obs(y_true, y_pred, model_name):
    # Make sure y_true and y_pred are same length
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    if len(y_true) != len(y_pred):
        print(f"Warning: {model_name} y_true and y_pred have different lengths ({len(y_true)} vs {len(y_pred)}). Trimming to smallest.")
        min_len = min(len(y_true), len(y_pred))
        y_true = y_true[:min_len]
        y_pred = y_pred[:min_len]

    plt.figure(figsize=(6,6))
    plt.scatter(y_true, y_pred, alpha=0.7)
    plt.plot([y_true.min(), y_true.max()],
             [y_true.min(), y_true.max()],
             'r--', lw=2)
    plt.xlabel("Observed structural claims")
    plt.ylabel("Predicted structural claims")
    plt.title(f"{model_name} — Predicted vs Observed")
    plt.tight_layout()
    filename = os.path.join(output_folder, f"{model_name.replace(' ','_')}_pred_vs_obs.png")
    plt.savefig(filename)
    plt.close()
    print(f"Saved plot: {filename}")

    # Compute metrics
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return rmse, r2

# Open text file to save summaries
with open(output_text_file, "w") as f:

    f.write("=== Model Summaries and Metrics ===\n\n")

    # -------------------------------
    # 1️⃣ Single-predictor Poisson
    # -------------------------------
    for name, formula in poisson_formulas.items():
        try:
            model = smf.glm(formula=formula, data=df, family=sm.families.Poisson()).fit()
            pred = model.predict(df)
            rmse, r2 = plot_pred_vs_obs(df["structural_claim_count"], pred, f"Poisson_{name}")

            f.write(f"\n--- Poisson Model ({name}) ---\n")
            f.write(str(model.summary()))
            f.write(f"\nRMSE: {rmse:.2f}, R²: {r2:.3f}\n\n")
        except Exception as e:
            f.write(f"Poisson failed for {name}: {e}\n\n")

    # -------------------------------
    # 2️⃣ Multivariable Poisson
    # -------------------------------
    try:
        pred_multi = poisson_multi.predict(df)
        rmse, r2 = plot_pred_vs_obs(df["structural_claim_count"], pred_multi, "Poisson_Multivariable")
        f.write("\n--- Multivariable Poisson ---\n")
        f.write(str(poisson_multi.summary()))
        f.write(f"\nRMSE: {rmse:.2f}, R²: {r2:.3f}\n\n")
    except Exception as e:
        f.write(f"Multivariable Poisson failed: {e}\n\n")

    # -------------------------------
    # 3️⃣ Negative Binomial
    # -------------------------------
    try:
        pred_nb = nb_model.predict(df)
        rmse, r2 = plot_pred_vs_obs(df["structural_claim_count"], pred_nb, "Negative_Binomial")
        f.write("\n--- Negative Binomial ---\n")
        f.write(str(nb_model.summary()))
        f.write(f"\nRMSE: {rmse:.2f}, R²: {r2:.3f}\n\n")
    except Exception as e:
        f.write(f"Negative Binomial failed: {e}\n\n")

    # -------------------------------
    # 4️⃣ Zero-Inflated Poisson
    # -------------------------------
    try:
        pred_zip = zip_model.predict()
        rmse, r2 = plot_pred_vs_obs(df["structural_claim_count"], pred_zip, "Zero_Inflated_Poisson")
        f.write("\n--- Zero-Inflated Poisson ---\n")
        f.write(str(zip_model.summary()))
        f.write(f"\nRMSE: {rmse:.2f}, R²: {r2:.3f}\n\n")
    except Exception as e:
        f.write(f"Zero-Inflated Poisson failed: {e}\n\n")

    # -------------------------------
    # 5️⃣ Random Forest
    # -------------------------------
    pred_train = rf.predict(X_train)
    pred_test = rf.predict(X_test)

    rmse_train, r2_train = plot_pred_vs_obs(y_train, pred_train, "Random_Forest_Train")
    rmse_test, r2_test = plot_pred_vs_obs(y_test, pred_test, "Random_Forest_Test")

    f.write("\n--- Random Forest ---\n")
    f.write(f"Random Forest MSE (Test): {mean_squared_error(y_test, pred_test):.2f}\n")
    f.write(f"RMSE (Train): {rmse_train:.2f}, R² (Train): {r2_train:.3f}\n")
    f.write(f"RMSE (Test) : {rmse_test:.2f}, R² (Test) : {r2_test:.3f}\n")
    f.write("Feature Importance:\n")
    for feature, imp in zip(X.columns, rf.feature_importances_):
        f.write(f"  {feature}: {imp:.3f}\n")
    f.write("\n")

print(f"All model plots and summaries saved in folder: {output_folder}")