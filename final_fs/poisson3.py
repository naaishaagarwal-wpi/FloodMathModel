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
# 2. Preprocess rainfall columns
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
    df[col+'_days'] = df[col].apply(timedelta_to_days)

# Fix column names
if 'houses' not in df.columns and 'housing_units' in df.columns:
    df = df.rename(columns={'housing_units':'houses'})
if 'structural_claim_count' not in df.columns and 'num_claims' in df.columns:
    df = df.rename(columns={'num_claims':'structural_claim_count'})

# Drop rows with missing values
df = df.dropna(subset=feature_cols + ['houses','structural_claim_count','year'])

# Drop rows with zero houses
df = df[df['houses'] > 0]

print(f"Rows after preprocessing: {len(df)}")

# -------------------------------
# 3. Scale rainfall features
# -------------------------------
scaler = StandardScaler()
X_rain = df[feature_cols].values
X_scaled = scaler.fit_transform(X_rain)

# Response and exposure
y = df['structural_claim_count'].values
exposure = df['houses'].values / df['houses'].mean()
weights = exposure.copy()

# Add year as predictor
X_gam = np.column_stack([X_scaled, df['year'].values])

# -------------------------------
# 4. Helper for evaluation
# -------------------------------
def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

# -------------------------------
# 5. Cross-validation GAM
# -------------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
mae_list, rmse_list, r2_list = [], [], []

for fold, (train_idx, test_idx) in enumerate(kf.split(X_gam), 1):
    X_tr, X_te = X_gam[train_idx], X_gam[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]
    w_tr, w_te = weights[train_idx], weights[test_idx]
    exp_tr, exp_te = exposure[train_idx], exposure[test_idx]

    gam_cv = PoissonGAM(
        s(0, n_splines=5, lam=10) +
        s(1, n_splines=5, lam=10) +
        s(2, n_splines=5, lam=10) +
        s(3, n_splines=5, lam=10) +
        s(4, n_splines=5, lam=10)
    ).fit(X_tr, y_tr, weights=w_tr, exposure=exp_tr)

    y_pred = gam_cv.predict(X_te, exposure=exp_te)
    mae, rmse, r2 = evaluate(y_te, y_pred)
    print(f"Fold {fold} | MAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.3f}")
    
    mae_list.append(mae)
    rmse_list.append(rmse)
    r2_list.append(r2)

print("\n=== Cross-Validation Summary ===")
print(f"MAE  : {np.mean(mae_list):.2f} ± {np.std(mae_list):.2f}")
print(f"RMSE : {np.mean(rmse_list):.2f} ± {np.std(rmse_list):.2f}")
print(f"R²   : {np.mean(r2_list):.3f} ± {np.std(r2_list):.3f}")

# -------------------------------
# 6. Fit GAM on full dataset
# -------------------------------
gam_full = PoissonGAM(
    s(0, n_splines=5, lam=10) +
    s(1, n_splines=5, lam=10) +
    s(2, n_splines=5, lam=10) +
    s(3, n_splines=5, lam=10) +
    s(4, n_splines=5, lam=10)
).fit(X_gam, y, weights=weights, exposure=exposure)

# -------------------------------
# 7. Predict Houston claims
# -------------------------------
df_hou = df[(df['NAME'].str.lower()=='harris') & (df['state'].str.upper()=='TX')].copy()
X_hou = np.column_stack([scaler.transform(df_hou[feature_cols].values), df_hou['year'].values])
df_hou['pred_claims'] = gam_full.predict(X_hou, exposure=df_hou['houses'].values / df['houses'].mean())

# Plot Houston predictions vs actual
plt.figure()
plt.scatter(df_hou['year'], df_hou['structural_claim_count'], label='Actual', alpha=0.6)
plt.scatter(df_hou['year'], df_hou['pred_claims'], label='Predicted', alpha=0.8)
plt.xlabel("Year")
plt.ylabel("Houston Structural Claims")
plt.title("Predicted vs Actual Houston Claims")
plt.legend()
plt.savefig("houston_pred_vs_actual.png")
plt.close()

# -------------------------------
# 8. Sensitivity Analysis
# -------------------------------
for i, feature in enumerate(feature_cols):
    f_min, f_max = X_gam[:, i].min(), X_gam[:, i].max()
    f_grid = np.linspace(f_min, f_max, 50)
    X_temp = X_gam.copy()
    pdp_vals = []
    for val in f_grid:
        X_temp[:, i] = val
        pdp_vals.append(np.mean(gam_full.predict(X_temp, exposure=exposure)))
    plt.figure()
    plt.plot(f_grid, pdp_vals)
    plt.xlabel(feature + " (scaled)")
    plt.ylabel("Predicted Claims")
    plt.title(f"Sensitivity Analysis: {feature}")
    plt.savefig(f"sensitivity_{feature}.png")
    plt.close()

print("All cross-validation, Houston predictions, and sensitivity analysis complete.")