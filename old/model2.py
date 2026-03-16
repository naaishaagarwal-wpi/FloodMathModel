import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

# Statsmodels GLM
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score

# ===============================
# STEP 0 — LOAD DATA
# ===============================
df = pd.read_csv("houston_rain_loss_combined.csv")
df["year"] = df["year"].astype(int)

# Convert timedelta strings to numeric days
for col in ["R1mm", "R10mm", "R20mm", "R95pDAYS"]:
    df[col + "_num"] = pd.to_timedelta(df[col]).dt.days

df["structural_claim_count"] = df["structural_claim_count"].fillna(0).astype(int)

print("Data prepared. Sample:")
print(df[["year","structural_claim_count","R1mm_num","R10mm_num","R20mm_num","R95pDAYS_num"]].head())

# ===============================
# STEP 1 — FEATURE ENGINEERING
# ===============================

# Log transforms for skewed rainfall features
df["log_R1mm"] = np.log1p(df["R1mm_num"])
df["log_R10mm"] = np.log1p(df["R10mm_num"])
df["log_R20mm"] = np.log1p(df["R20mm_num"])
df["log_R95pDAYS"] = np.log1p(df["R95pDAYS_num"])

# Extreme event flags
df["R10mm_flag"] = (df["R10mm_num"] > 0).astype(int)
df["R20mm_flag"] = (df["R20mm_num"] > 0).astype(int)

# Interaction term
df["R20_R95_inter"] = df["R20mm_num"] * df["R95pDAYS_num"]

# ===============================
# STEP 2 — DEFINE FORMULA FOR NEGATIVE BINOMIAL GLM
# ===============================
formula = ("structural_claim_count ~ R1mm_num + R10mm_num + R20mm_num + R95pDAYS_num + "
           "R10mm_flag + R20mm_flag + R20_R95_inter")

# ===============================
# STEP 3 — FIT MODEL
# ===============================
nb_model = smf.glm(formula=formula, data=df, family=sm.families.NegativeBinomial()).fit()
print("\n=== Negative Binomial GLM Summary ===")
print(nb_model.summary())

# ===============================
# STEP 4 — CROSS-VALIDATION FOR RMSE & R²
# ===============================
kf = KFold(n_splits=5, shuffle=True, random_state=42)
y_true_all = []
y_pred_all = []

for train_idx, test_idx in kf.split(df):
    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]
    model = smf.glm(formula=formula, data=train_df, family=sm.families.NegativeBinomial()).fit()
    
    y_true = test_df["structural_claim_count"].values
    y_pred = model.predict(test_df)
    
    y_true_all.extend(y_true)
    y_pred_all.extend(y_pred)

rmse = np.sqrt(mean_squared_error(y_true_all, y_pred_all))
r2 = r2_score(y_true_all, y_pred_all)
print(f"\nCross-Validated Metrics — RMSE: {rmse:.2f}, R²: {r2:.3f}")

# ===============================
# STEP 5 — PLOT PREDICTED VS OBSERVED
# ===============================
os.makedirs("model_plots2", exist_ok=True)
plt.figure(figsize=(6,6))
plt.scatter(y_true_all, y_pred_all, alpha=0.7)
plt.plot([min(y_true_all), max(y_true_all)], [min(y_true_all), max(y_true_all)], 'r--')
plt.xlabel("Observed Claims")
plt.ylabel("Predicted Claims")
plt.title(f"Negative Binomial — Predicted vs Observed")
plt.savefig("model_plots/NegativeBinomial_Pred_vs_Obs.png")
plt.close()

# ===============================
# STEP 6 — SAVE METRICS
# ===============================
with open("model_plots/NegativeBinomial_metrics.txt", "w") as f:
    f.write("Negative Binomial GLM\n")
    f.write(f"Cross-Validated RMSE: {rmse:.2f}\n")
    f.write(f"Cross-Validated R²: {r2:.3f}\n")
    f.write("\nModel Coefficients:\n")
    f.write(str(nb_model.params))

print(df["total_structural_real2025usd"].head())
print(df["total_structural_real2025usd"].describe())
print("Max loss:", df["total_structural_real2025usd"].max())

# ===============================
# STEP 7 — PLOT EACH RAIN VARIABLE VS TOTAL LOSS
# ===============================
rain_vars = ["R1mm_num", "R10mm_num", "R20mm_num", "R95pDAYS_num"]

os.makedirs("model_plots2", exist_ok=True)
plt.figure(figsize=(16, 4))

for i, var in enumerate(rain_vars, 1):
    plt.subplot(1, 4, i)
    plt.scatter(df[var], df["total_structural_real2025usd"], alpha=0.7)
    plt.xlabel(var)
    plt.ylabel("Total Structural Loss")
    plt.yscale("linear")
    plt.title(f"{var} vs Total Loss")
    
    # Add simple linear regression trend line
    z = np.polyfit(df[var], df["total_structural_real2025usd"], 1)
    p = np.poly1d(z)
    plt.plot(df[var], p(df[var]), "r--")

plt.tight_layout()
plt.savefig("model_plots2/Rain_vs_Total_Loss.png")
plt.show()

# ===============================
# STEP 8 — CORRELATION ANALYSIS
# ===============================

rain_vars = ["R1mm_num", "R10mm_num", "R20mm_num", "R95pDAYS_num"]

# Create log-loss version (very important for skewed data)
df["log_total_loss"] = np.log1p(df["total_structural_real2025usd"])

print("\n==============================")
print("PEARSON CORRELATION")
print("==============================")

for var in rain_vars:
    corr_claims = df[var].corr(df["structural_claim_count"], method="pearson")
    corr_loss = df[var].corr(df["total_structural_real2025usd"], method="pearson")
    corr_logloss = df[var].corr(df["log_total_loss"], method="pearson")
    
    print(f"\n{var}")
    print(f"  vs Claim Count:      {corr_claims:.4f}")
    print(f"  vs Total Loss:       {corr_loss:.4f}")
    print(f"  vs Log(Total Loss):  {corr_logloss:.4f}")

print("\n==============================")
print("SPEARMAN CORRELATION")
print("==============================")

for var in rain_vars:
    corr_claims = df[var].corr(df["structural_claim_count"], method="spearman")
    corr_loss = df[var].corr(df["total_structural_real2025usd"], method="spearman")
    corr_logloss = df[var].corr(df["log_total_loss"], method="spearman")
    
    print(f"\n{var}")
    print(f"  vs Claim Count:      {corr_claims:.4f}")
    print(f"  vs Total Loss:       {corr_loss:.4f}")
    print(f"  vs Log(Total Loss):  {corr_logloss:.4f}")

print("\nRainfall vs Total Loss plots saved in 'model_plots2/' folder.")

print("\nAll plots and metrics saved in 'model_plots/' folder.")