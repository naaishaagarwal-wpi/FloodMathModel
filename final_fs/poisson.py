import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pygam import PoissonGAM, s
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------------
# 1. Load dataset
# -------------------------------
df = pd.read_csv("data/county_year_with_housing.csv")

# -------------------------------
# 2. Filter Harris County, Texas
# -------------------------------
df_hou = df[(df['NAME'].str.lower() == 'harris') &
            (df['state'].str.upper() == 'TX')].copy()

print(f"Rows before filtering missing values: {len(df_hou)}")

# -------------------------------
# 3. Preprocess rainfall to days
# -------------------------------
def timedelta_to_days(td_val):
    if pd.isna(td_val):
        return np.nan
    if isinstance(td_val, (int, float)):
        return float(td_val)
    parts = td_val.split()
    days = float(parts[0])
    if len(parts) > 1:
        time_part = parts[1]
        if ':' in time_part:
            h, m, s_val = map(float, time_part.split(":"))
            days += h/24 + m/1440 + s_val/86400
    return days

rainfall_cols = ['R1mm','R10mm','R20mm','R95pDAYS']
feature_cols = ['R1mm_days','R10mm_days','R20mm_days','R95pDAYS_days']

for col in rainfall_cols:
    df_hou[col+'_days'] = df_hou[col].apply(timedelta_to_days)

# -------------------------------
# 4. Fix column names for consistency
# -------------------------------
if 'houses' not in df_hou.columns and 'housing_units' in df_hou.columns:
    df_hou = df_hou.rename(columns={'housing_units':'houses'})
if 'structural_claim_count' not in df_hou.columns and 'num_claims' in df_hou.columns:
    df_hou = df_hou.rename(columns={'num_claims':'structural_claim_count'})

# Drop rows with missing values for features + target + year
df_hou = df_hou.dropna(subset=feature_cols + ['houses','structural_claim_count','year'])

# Drop rows with zero houses
df_hou = df_hou[df_hou['houses'] > 0]
print(f"Rows after filtering: {len(df_hou)}")

# -------------------------------
# 5. Scale rainfall features
# -------------------------------
scaler = StandardScaler()
X_rain = df_hou[feature_cols].values
X_scaled = scaler.fit_transform(X_rain)

# Response and exposure
y = df_hou['structural_claim_count'].values
exposure = df_hou['houses'].values / df_hou['houses'].mean()
weights = exposure.copy()

# Add year as predictor
X_gam = np.column_stack([X_scaled, df_hou['year'].values])

# -------------------------------
# 6. Helper for evaluation
# -------------------------------
def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

# -------------------------------
# 7. Cross-validation GAM + ridge-like
# -------------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
results = {'GAM':[], 'GAM_ridge':[]}

for fold, (train_idx, test_idx) in enumerate(kf.split(X_gam), 1):
    X_tr, X_te = X_gam[train_idx], X_gam[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]
    w_tr, w_te = weights[train_idx], weights[test_idx]
    exp_tr, exp_te = exposure[train_idx], exposure[test_idx]

    # Standard Poisson GAM
    gam = PoissonGAM(
        s(0, n_splines=5, lam=10) +
        s(1, n_splines=5, lam=10) +
        s(2, n_splines=5, lam=10) +
        s(3, n_splines=5, lam=10) +
        s(4, n_splines=5, lam=10)
    ).fit(X_tr, y_tr, weights=w_tr, exposure=exp_tr)
    pred_gam = gam.predict(X_te, exposure=exp_te)
    results['GAM'].append(evaluate(y_te, pred_gam))

    # Ridge-like: smaller lam stabilizes fit
    gam_ridge = PoissonGAM(
        s(0, n_splines=5, lam=0.1) +
        s(1, n_splines=5, lam=0.1) +
        s(2, n_splines=5, lam=0.1) +
        s(3, n_splines=5, lam=0.1) +
        s(4, n_splines=5, lam=0.1)
    ).fit(X_tr, y_tr, weights=w_tr, exposure=exp_tr)
    pred_ridge = gam_ridge.predict(X_te, exposure=exp_te)
    results['GAM_ridge'].append(evaluate(y_te, pred_ridge))

# -------------------------------
# 8. Summarize CV Results
# -------------------------------
for model_name, metrics_list in results.items():
    mae = np.mean([m[0] for m in metrics_list])
    rmse = np.mean([m[1] for m in metrics_list])
    r2 = np.mean([m[2] for m in metrics_list])
    print(f"{model_name:15s} | MAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.3f}")

# -------------------------------
# 9. Fit full model and save predictions
# -------------------------------
final_gam = PoissonGAM(
    s(0, n_splines=5, lam=10) +
    s(1, n_splines=5, lam=10) +
    s(2, n_splines=5, lam=10) +
    s(3, n_splines=5, lam=10) +
    s(4, n_splines=5, lam=10)
).fit(X_gam, y, weights=weights, exposure=exposure)

final_gam_ridge = PoissonGAM(
    s(0, n_splines=5, lam=0.1) +
    s(1, n_splines=5, lam=0.1) +
    s(2, n_splines=5, lam=0.1) +
    s(3, n_splines=5, lam=0.1) +
    s(4, n_splines=5, lam=0.1)
).fit(X_gam, y, weights=weights, exposure=exposure)

df_hou['pred_gam'] = final_gam.predict(X_gam, exposure=exposure)
df_hou['pred_gam_ridge'] = final_gam_ridge.predict(X_gam, exposure=exposure)

# -------------------------------
# 10. Plot predictions
# -------------------------------
plt.figure()
plt.scatter(df_hou['year'], df_hou['structural_claim_count'], label='Actual', alpha=0.6)
plt.scatter(df_hou['year'], df_hou['pred_gam'], label='GAM Predicted')
plt.scatter(df_hou['year'], df_hou['pred_gam_ridge'], label='GAM Ridge Predicted')
plt.xlabel("Year")
plt.ylabel("Structural Claims")
plt.title("Harris County, TX: GAM vs GAM Ridge")
plt.legend()
plt.savefig("harris_gam_vs_ridge.png")
plt.close()

# -------------------------------
# 11. Sensitivity Analysis (GAM Ridge)
# -------------------------------
for i, feature in enumerate(feature_cols):
    f_min, f_max = X_gam[:, i].min(), X_gam[:, i].max()
    f_grid = np.linspace(f_min, f_max, 50)
    X_temp = X_gam.copy()
    pdp_vals = []
    for val in f_grid:
        X_temp[:, i] = val
        pdp_vals.append(np.mean(final_gam_ridge.predict(X_temp, exposure=exposure)))
    plt.figure()
    plt.plot(f_grid, pdp_vals)
    plt.xlabel(feature + " (scaled)")
    plt.ylabel("Predicted Claims")
    plt.title(f"Harris County GAM Ridge Sensitivity: {feature}")
    plt.savefig(f"sensitivity_ridge_{feature}.png")
    plt.close()

print("Cross-validation, predictions, and sensitivity analysis complete.")