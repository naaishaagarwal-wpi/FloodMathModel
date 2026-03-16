import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pygam import PoissonGAM, s
import matplotlib.pyplot as plt

# -------------------------
# 1. Load dataset
# -------------------------
data = pd.read_csv("new_new/merged_dataset_cleaned.csv", dtype={"GEOID": str})
features = ['housing_units', 'R1mm', 'R10mm', 'R20mm', 'R95pDAYS']
target = 'num_claims'
county_col = 'NAME'

# -------------------------
# 2. Setup cross-validation
# -------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# -------------------------
# 3. Utility functions
# -------------------------
def poisson_deviance(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    y_pred = np.clip(y_pred, 1e-9, None)
    return 2 * np.sum(y_true * np.log(y_true / y_pred) - (y_true - y_pred))

def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred)**2))

def r_squared(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot

def sensitivity_analysis(model, X, feature_names, delta=0.01):
    """Approximate feature sensitivity: increase feature by delta fraction and compute mean change in prediction"""
    sensitivities = []
    baseline_pred = model.predict(X)

    if isinstance(X, pd.DataFrame):
        for col in feature_names:
            X_perturbed = X.copy()
            X_perturbed[col] = X_perturbed[col] * (1 + delta)
            perturbed_pred = model.predict(X_perturbed)
            sensitivities.append(np.mean(np.abs(perturbed_pred - baseline_pred)))
    else:
        # NumPy array
        for i in range(X.shape[1]):
            X_perturbed = X.copy()
            X_perturbed[:, i] = X_perturbed[:, i] * (1 + delta)
            perturbed_pred = model.predict(X_perturbed)
            sensitivities.append(np.mean(np.abs(perturbed_pred - baseline_pred)))

    return sensitivities

# -------------------------
# 4. Initialize results storage
# -------------------------
results = {'model': [], 'MAE': [], 'RMSE': [], 'PoissonDeviance': [], 'R2': []}
lgb_importance = None

# -------------------------
# 5. Negative Binomial GLM
# -------------------------
print("Running Negative Binomial GLM...")
nb_mae, nb_rmse, nb_dev, nb_r2 = [], [], [], []

for train_idx, test_idx in kf.split(data):
    train, test = data.iloc[train_idx], data.iloc[test_idx]
    formula = target + " ~ " + " + ".join(features)
    
    model = smf.glm(formula, data=train, family=sm.families.NegativeBinomial())
    fit = model.fit()
    preds = fit.predict(test)
    
    nb_mae.append(mean_absolute_error(test[target], preds))
    nb_rmse.append(rmse(test[target], preds))
    nb_dev.append(poisson_deviance(test[target], preds))
    nb_r2.append(r_squared(test[target], preds))

results['model'].append('Negative Binomial GLM')
results['MAE'].append(np.mean(nb_mae))
results['RMSE'].append(np.mean(nb_rmse))
results['PoissonDeviance'].append(np.mean(nb_dev))
results['R2'].append(np.mean(nb_r2))

# -------------------------
# 6. Poisson GLM
# -------------------------
print("Running Poisson GLM...")
po_mae, po_rmse, po_dev, po_r2 = [], [], [], []

for train_idx, test_idx in kf.split(data):
    train, test = data.iloc[train_idx], data.iloc[test_idx]
    formula = target + " ~ " + " + ".join(features)
    
    model = smf.glm(formula, data=train, family=sm.families.Poisson())
    fit = model.fit()
    preds = fit.predict(test)
    
    po_mae.append(mean_absolute_error(test[target], preds))
    po_rmse.append(rmse(test[target], preds))
    po_dev.append(poisson_deviance(test[target], preds))
    po_r2.append(r_squared(test[target], preds))

results['model'].append('Poisson GLM')
results['MAE'].append(np.mean(po_mae))
results['RMSE'].append(np.mean(po_rmse))
results['PoissonDeviance'].append(np.mean(po_dev))
results['R2'].append(np.mean(po_r2))

# -------------------------
# 7. GAM Poisson
# -------------------------
print("Running GAM Poisson...")
gam_mae, gam_rmse, gam_dev, gam_r2 = [], [], [], []

X_gam = data[features].values
y_gam = data[target].values

for train_idx, test_idx in kf.split(X_gam):
    X_train, X_test = X_gam[train_idx], X_gam[test_idx]
    y_train, y_test = y_gam[train_idx], y_gam[test_idx]
    
    terms = s(0)
    for i in range(1, X_train.shape[1]):
        terms += s(i)
    gam = PoissonGAM(terms)
    gam.fit(X_train, y_train)
    preds = gam.predict(X_test)
    
    gam_mae.append(mean_absolute_error(y_test, preds))
    gam_rmse.append(rmse(y_test, preds))
    gam_dev.append(poisson_deviance(y_test, preds))
    gam_r2.append(r_squared(y_test, preds))

results['model'].append('GAM Poisson')
results['MAE'].append(np.mean(gam_mae))
results['RMSE'].append(np.mean(gam_rmse))
results['PoissonDeviance'].append(np.mean(gam_dev))
results['R2'].append(np.mean(gam_r2))

# Sensitivity analysis for GAM
gam_sens = sensitivity_analysis(gam, X_gam, features)
print("GAM Poisson Sensitivity (mean change per feature):")
for f, s_val in zip(features, gam_sens):
    print(f"{f}: {s_val:.4f}")

# -------------------------
# 8. LightGBM
# -------------------------
print("Running LightGBM...")
lgb_mae, lgb_rmse, lgb_dev, lgb_r2 = [], [], [], []

# Replace spaces in county names
data[county_col] = data[county_col].str.replace(" ", "_")
X_lgb = pd.get_dummies(data[features + [county_col]], drop_first=True)
y_lgb = data[target].values

for train_idx, test_idx in kf.split(X_lgb):
    X_train, X_test = X_lgb.iloc[train_idx].copy(), X_lgb.iloc[test_idx].copy()
    y_train, y_test = y_lgb[train_idx], y_lgb[test_idx]  # <-- SUBSET LABELS
    
    lgb_model = lgb.LGBMRegressor(objective='poisson', n_estimators=500, learning_rate=0.05)
    lgb_model.fit(X_train, y_train)  # labels now match rows
    
    preds = lgb_model.predict(X_test)
    
    lgb_mae.append(mean_absolute_error(y_test, preds))
    lgb_rmse.append(rmse(y_test, preds))
    lgb_dev.append(poisson_deviance(y_test, preds))
    lgb_r2.append(r_squared(y_test, preds))
    
    if lgb_importance is None:
        lgb_importance = lgb_model.feature_importances_

# Sensitivity analysis for LightGBM
lgb_sens = sensitivity_analysis(lgb_model, X_lgb, X_lgb.columns)
print("LightGBM Sensitivity (mean change per feature):")
for f, s_val in zip(X_lgb.columns, lgb_sens):
    print(f"{f}: {s_val:.4f}")

# -------------------------
# 9. Display results
# -------------------------
results_df = pd.DataFrame(results)
print("\n=== Cross-Validation Results ===")
print(results_df)

# -------------------------
# 10. LightGBM Feature Importance
# -------------------------
plt.figure(figsize=(10,6))
plt.barh(X_lgb.columns, lgb_importance)
plt.title("LightGBM Feature Importance")
plt.show()