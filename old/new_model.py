import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

# Statsmodels GLM
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.discrete.count_model import ZeroInflatedPoisson

# Machine learning
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
from sklearn.ensemble import GradientBoostingRegressor

# Optional: GAM
try:
    from pygam import PoissonGAM, s
    gam_available = True
except ImportError:
    gam_available = False

# ===============================
# STEP 0 — LOAD DATA
# ===============================
df = pd.read_csv("houston_rain_loss_combined.csv")
df["year"] = df["year"].astype(int)

# Convert timedelta strings to numeric days
for col in ["R1mm", "R10mm", "R20mm", "R95pDAYS"]:
    df[col + "_num"] = pd.to_timedelta(df[col]).dt.days

df["structural_claim_count"] = df["structural_claim_count"].fillna(0).astype(int)

# Features
features = ["R1mm_num","R10mm_num","R20mm_num","R95pDAYS_num"]

X = df[features]
y = df["structural_claim_count"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# ===============================
# STEP 1 — EVALUATION FUNCTION
# ===============================
def evaluate_model(y_true, y_pred, name, save_folder="model_plots"):
    rmse = np.sqrt(np.mean((np.array(y_true) - np.array(y_pred))**2))
    r2 = r2_score(y_true, y_pred)
    print(f"{name} — RMSE: {rmse:.2f}, R²: {r2:.3f}")

    plt.figure(figsize=(6,6))
    plt.scatter(y_true, y_pred, alpha=0.7)
    plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], 'r--')
    plt.xlabel("Observed Claims")
    plt.ylabel("Predicted Claims")
    plt.title(f"{name} — Predicted vs Observed")
    os.makedirs(save_folder, exist_ok=True)
    plt.savefig(os.path.join(save_folder,f"{name}_pred_vs_obs.png"))
    plt.close()
    
    return rmse, r2

# ===============================
# STEP 2 — GLM MODELS
# ===============================
print("\n=== Poisson GLM ===")
poisson_formula = "structural_claim_count ~ R1mm_num + R10mm_num + R20mm_num + R95pDAYS_num"
poisson_model = smf.glm(formula=poisson_formula, data=df.loc[X_train.index], family=sm.families.Poisson()).fit()
y_pred_poisson = poisson_model.predict(df.loc[X_test.index])
evaluate_model(y_test, y_pred_poisson, "Poisson_GLM")

print("\n=== Negative Binomial GLM ===")
nb_model = smf.glm(formula=poisson_formula, data=df.loc[X_train.index], family=sm.families.NegativeBinomial()).fit()
y_pred_nb = nb_model.predict(df.loc[X_test.index])
evaluate_model(y_test, y_pred_nb, "NegativeBinomial_GLM")

# ===============================
# STEP 3 — REGULARIZED POISSON
# ===============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Ridge
ridge_model = PoissonRegressor(alpha=1.0, max_iter=5000)
ridge_model.fit(X_train_scaled, y_train)
y_pred_ridge = ridge_model.predict(X_test_scaled)
evaluate_model(y_test, y_pred_ridge, "Poisson_Ridge")

# Lasso
lasso_model = PoissonRegressor(alpha=10.0, max_iter=5000)
lasso_model.fit(X_train_scaled, y_train)
y_pred_lasso = lasso_model.predict(X_test_scaled)
evaluate_model(y_test, y_pred_lasso, "Poisson_Lasso")

# ===============================
# STEP 4 — GAM (if available)
# ===============================
if gam_available:
    print("\n=== Poisson GAM ===")
    gam = PoissonGAM(s(0)+s(1)+s(2)+s(3)).fit(X_train.values, y_train)
    y_pred_gam = gam.predict(X_test.values)
    evaluate_model(y_test, y_pred_gam, "Poisson_GAM")

# ===============================
# STEP 5 — Gradient Boosted Trees
# ===============================
print("\n=== Gradient Boosted Trees ===")
gbr = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=42)
gbr.fit(X_train, y_train)
y_pred_gbr = gbr.predict(X_test)
evaluate_model(y_test, y_pred_gbr, "GradientBoosted_Trees")

# ===============================
# STEP 6 — SAVE METRICS
# ===============================
results = {}

for name, y_pred in [("Poisson_GLM", y_pred_poisson),
                     ("NegativeBinomial_GLM", y_pred_nb),
                     ("Poisson_Ridge", y_pred_ridge),
                     ("Poisson_Lasso", y_pred_lasso),
                     ("GradientBoosted_Trees", y_pred_gbr)]:
    rmse = np.sqrt(np.mean((y_test - y_pred)**2))
    r2 = r2_score(y_test, y_pred)
    results[name] = {"RMSE": rmse, "R2": r2}

if gam_available:
    results["Poisson_GAM"] = {"RMSE": np.sqrt(np.mean((y_test - y_pred_gam)**2)),
                              "R2": r2_score(y_test, y_pred_gam)}

os.makedirs("model_plots", exist_ok=True)
with open("model_plots/model_metrics.txt", "w") as f:
    for model_name, metrics in results.items():
        f.write(f"{model_name}:\n")
        f.write(f"    RMSE: {metrics['RMSE']:.2f}\n")
        f.write(f"    R²:   {metrics['R2']:.3f}\n\n")

print("\nAll plots and metrics saved to 'model_plots/' folder.")