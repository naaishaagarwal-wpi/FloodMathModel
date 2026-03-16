import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pygam import PoissonGAM, s, f
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------------
# 1. Load dataset
# -------------------------------
df = pd.read_csv("data/county_year_with_housing.csv")

# -------------------------------
# 2. Preprocess rainfall columns
# -------------------------------
rainfall_cols = ['R1mm','R10mm','R20mm','R95pDAYS']
feature_cols  = ['R1mm_days','R10mm_days','R20mm_days','R95pDAYS_days']

def timedelta_to_days(td_val):
    if pd.isna(td_val):
        return np.nan
    if isinstance(td_val, (int,float)):
        return float(td_val)
    parts = td_val.split()
    days = float(parts[0])
    if len(parts)>1:
        time_part = parts[1]
        if ':' in time_part:
            h,m,s = map(float,time_part.split(":"))
            days += h/24 + m/1440 + s/86400
    return days

for col in rainfall_cols:
    df[col+'_days'] = df[col].apply(timedelta_to_days)

# -------------------------------
# 3. Fix column names and drop missing
# -------------------------------
if 'houses' not in df.columns and 'housing_units' in df.columns:
    df = df.rename(columns={'housing_units':'houses'})
if 'structural_claim_count' not in df.columns and 'num_claims' in df.columns:
    df = df.rename(columns={'num_claims':'structural_claim_count'})

df = df.dropna(subset=feature_cols + ['houses','structural_claim_count','year'])
df = df[df['houses'] > 0]

# -------------------------------
# Helper function
# -------------------------------
def evaluate(y_true,y_pred):
    mae = mean_absolute_error(y_true,y_pred)
    rmse = np.sqrt(mean_squared_error(y_true,y_pred))
    r2 = r2_score(y_true,y_pred)
    return mae, rmse, r2

# -------------------------------
# Option 1: Train on all counties
# -------------------------------
print("\n=== Option 1: All Counties ===")
scaler = StandardScaler()
X_rain = df[feature_cols].values
X_scaled = scaler.fit_transform(X_rain)
y = df['structural_claim_count'].values
exposure = df['houses'].values / df['houses'].mean()
weights = exposure.copy()
county_codes = pd.Categorical(df['NAME']).codes
X_all = np.column_stack([county_codes, X_scaled, df['year'].values])

kf = KFold(n_splits=5, shuffle=True, random_state=42)
mae_list, rmse_list, r2_list = [],[],[]

for train_idx, test_idx in kf.split(X_all):
    X_tr, X_te = X_all[train_idx], X_all[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]
    w_tr, w_te = weights[train_idx], weights[test_idx]
    exp_tr, exp_te = exposure[train_idx], exposure[test_idx]

    gam = PoissonGAM(
        f(0) + s(1,n_splines=5) + s(2,n_splines=5) +
        s(3,n_splines=5) + s(4,n_splines=5) + s(5,n_splines=5)
    ).fit(X_tr, y_tr, weights=w_tr, exposure=exp_tr)

    y_pred = gam.predict(X_te, exposure=exp_te)
    mae, rmse, r2 = evaluate(y_te,y_pred)
    mae_list.append(mae)
    rmse_list.append(rmse)
    r2_list.append(r2)

print(f"CV MAE: {np.mean(mae_list):.2f} ± {np.std(mae_list):.2f}")
print(f"CV RMSE: {np.mean(rmse_list):.2f} ± {np.std(rmse_list):.2f}")
print(f"CV R²: {np.mean(r2_list):.3f} ± {np.std(r2_list):.3f}")

# Predict Houston
houston_idx = (df['NAME'].str.lower()=='harris') & (df['state'].str.upper()=='TX')
df.loc[houston_idx,'pred_all_counties'] = gam.predict(X_all[houston_idx], exposure=exposure[houston_idx])

# -------------------------------
# 2. Houston-only GAM (linear-ish)
# -------------------------------
print("\n=== Option 2: Houston-only GAM ===")
df_hou = df[houston_idx].copy()
X_hou_scaled = scaler.fit_transform(df_hou[feature_cols].values)
X_hou_gam = np.column_stack([X_hou_scaled, df_hou['year'].values])
y_hou = df_hou['structural_claim_count'].values
exposure_hou = df_hou['houses'].values / df_hou['houses'].mean()
weights_hou = exposure_hou.copy()

kf = KFold(n_splits=5, shuffle=True, random_state=42)
mae_list, rmse_list, r2_list = [], [], []

for train_idx, test_idx in kf.split(X_hou_gam):
    X_tr, X_te = X_hou_gam[train_idx], X_hou_gam[test_idx]
    y_tr, y_te = y_hou[train_idx], y_hou[test_idx]
    w_tr, w_te = weights_hou[train_idx], weights_hou[test_idx]
    exp_tr, exp_te = exposure_hou[train_idx], exposure_hou[test_idx]

    # Houston-only GAM with minimal splines to prevent overfitting
    gam_hou = PoissonGAM(
        s(0, n_splines=4, lam=10) + 
        s(1, n_splines=4, lam=10) + 
        s(2, n_splines=4, lam=10) + 
        s(3, n_splines=4, lam=10) + 
        s(4, n_splines=4, lam=10)
    ).fit(X_tr, y_tr, weights=w_tr, exposure=exp_tr)

    y_pred = gam_hou.predict(X_te, exposure=exp_te)
    mae, rmse, r2 = evaluate(y_te, y_pred)
    mae_list.append(mae)
    rmse_list.append(rmse)
    r2_list.append(r2)

print(f"CV MAE: {np.mean(mae_list):.2f} ± {np.std(mae_list):.2f}")
print(f"CV RMSE: {np.mean(rmse_list):.2f} ± {np.std(rmse_list):.2f}")
print(f"CV R²: {np.mean(r2_list):.3f} ± {np.std(r2_list):.3f}")

df_hou['pred_hou_gam'] = gam_hou.predict(X_hou_gam, exposure=exposure_hou)

# -------------------------------
# 3. Sensitivity Analysis for Houston-only GAM
# -------------------------------
for i, feature in enumerate(feature_cols):
    f_min, f_max = X_hou_gam[:,i].min(), X_hou_gam[:,i].max()
    f_grid = np.linspace(f_min, f_max, 50)
    X_temp = X_hou_gam.copy()
    pdp_vals = []
    for val in f_grid:
        X_temp[:,i] = val
        pdp_vals.append(np.mean(gam_hou.predict(X_temp, exposure=exposure_hou)))
    plt.figure()
    plt.plot(f_grid, pdp_vals)
    plt.xlabel(feature + " (scaled)")
    plt.ylabel("Predicted Claims")
    plt.title(f"Houston GAM Sensitivity: {feature}")
    plt.savefig(f"sensitivity_hou_{feature}.png")
    plt.close()

# -------------------------------
# 4. Plot predictions vs actuals
# -------------------------------
plt.figure()
plt.scatter(df_hou['year'], df_hou['structural_claim_count'], label='Actual', alpha=0.6)
plt.scatter(df_hou['year'], df_hou['pred_hou_gam'], label='Houston GAM Predicted')
plt.scatter(df_hou['year'], df_hou['pred_all_counties'], label='All counties GAM Predicted', alpha=0.7)
plt.xlabel("Year")
plt.ylabel("Structural Claims")
plt.title("Houston Predictions Comparison")
plt.legend()
plt.savefig("houston_predictions_comparison.png")
plt.close()

print("Cross-validation, sensitivity analysis, and plots complete.")