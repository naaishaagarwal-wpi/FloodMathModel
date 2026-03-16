import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pygam import PoissonGAM, s, f
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import joblib

# -------------------------------
# 1. Load dataset
# -------------------------------
df = pd.read_csv("county_year_with_housing.csv")

# -------------------------------
# 2. Convert rainfall columns to numeric days
# -------------------------------
def timedelta_to_days(td_val):
    if pd.isna(td_val):
        return np.nan
    # If already numeric, return as-is
    if isinstance(td_val, (int, float)):
        return float(td_val)
    # Otherwise, parse string "days hh:mm:ss"
    parts = td_val.split()
    days = float(parts[0])
    if len(parts) > 1:
        time_part = parts[1]
        if ':' in time_part:
            h, m, s_val = map(float, time_part.split(":"))
            days += h/24 + m/1440 + s_val/86400
    return days

rainfall_cols = ['R1mm', 'R10mm', 'R20mm', 'R95pDAYS']
feature_cols  = ['R1mm_days', 'R10mm_days', 'R20mm_days', 'R95pDAYS_days']

for col in rainfall_cols:
    df[col + '_days'] = df[col].apply(timedelta_to_days)

# -------------------------------
# 3. Use historical data only (1978–2024)
# -------------------------------
df_hist = df[df['year'] <= 2024].copy()

# Rename columns to match previous code if necessary
df_hist = df_hist.rename(columns={'housing_units':'houses', 'num_claims':'structural_claim_count'})

# Drop rows with missing key features
df_gam = df_hist.dropna(subset=feature_cols + ['houses', 'structural_claim_count', 'GEOID']).copy()
df_gam = df_gam[df_gam['houses'] > 0].copy()

print(f"Training rows: {len(df_gam)}")
print(f"Unique counties: {df_gam['GEOID'].nunique()}")
print()
print("--- Rainfall Feature Correlations ---")
print(df_gam[feature_cols].corr().round(3))
print()

# -------------------------------
# 4. Feature scaling
# -------------------------------
scaler = StandardScaler()
X_rain  = df_gam[feature_cols].values
X_scaled = scaler.fit_transform(X_rain)
y_gam   = df_gam['structural_claim_count'].values

# -------------------------------
# 5. Exposure offset (normalised)
# -------------------------------
mean_houses = df_gam['houses'].mean()
exposure    = df_gam['houses'].values / mean_houses
weights     = exposure.copy()

# -------------------------------
# 6. Fit GAM with county as categorical
# -------------------------------
# f(0) will be the categorical county variable; s(0-3) are rainfall splines
# We'll use GEOID as categorical
county_codes = pd.Categorical(df_gam['GEOID']).codes

gam = PoissonGAM(
    f(0) +                    # county categorical effect
    s(1, n_splines=8, lam=10) + 
    s(2, n_splines=8, lam=10) +
    s(3, n_splines=8, lam=10) +
    s(4, n_splines=8, lam=10)
)
# Stack county + rainfall features
X_gam = np.column_stack([county_codes, X_scaled])

gam.fit(X_gam, y_gam, weights=weights, exposure=exposure)

# -------------------------------
# 7. Training set predictions
# -------------------------------
df_gam['pred_gam'] = gam.predict(X_gam, exposure=exposure)

# -------------------------------
# 8. Evaluate
# -------------------------------
mae  = mean_absolute_error(y_gam, df_gam['pred_gam'])
rmse = np.sqrt(mean_squared_error(y_gam, df_gam['pred_gam']))
r2   = 1 - np.sum((y_gam - df_gam['pred_gam'])**2) / np.sum((y_gam - np.mean(y_gam))**2)

null_deviance  = np.sum((y_gam - np.mean(y_gam))**2)
resid_deviance = np.sum((y_gam - df_gam['pred_gam'])**2)
pseudo_r2      = 1 - resid_deviance / null_deviance

kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_r2_list = []
for train_idx, test_idx in kf.split(X_gam):
    X_tr, X_te     = X_gam[train_idx], X_gam[test_idx]
    y_tr, y_te     = y_gam[train_idx], y_gam[test_idx]
    exp_tr, exp_te = exposure[train_idx], exposure[test_idx]
    w_tr           = weights[train_idx]
    gam_cv = PoissonGAM(
        f(0) +
        s(1, n_splines=8, lam=10) + 
        s(2, n_splines=8, lam=10) +
        s(3, n_splines=8, lam=10) +
        s(4, n_splines=8, lam=10)
    ).fit(X_tr, y_tr, weights=w_tr, exposure=exp_tr)
    y_pred = gam_cv.predict(X_te, exposure=exp_te)
    cv_r2  = 1 - np.sum((y_te - y_pred)**2) / np.sum((y_te - np.mean(y_te))**2)
    cv_r2_list.append(cv_r2)
cv_r2_mean = np.mean(cv_r2_list)

print("--- GAM Evaluation ---")
print(f"MAE:            {mae:.2f}")
print(f"RMSE:           {rmse:.2f}")
print(f"Classic R²:     {r2:.3f}")
print(f"Pseudo-R²:      {pseudo_r2:.3f}")
print(f"CV R² (5-fold): {cv_r2_mean:.3f}")
print()

# -------------------------------
# 9. Save model bundle
# -------------------------------
max_historical_rate = (y_gam / df_gam['houses'].values).max()
rate_cap = max_historical_rate * 1.5   # 50% headroom

bundle = {
    'gam':           gam,
    'scaler':        scaler,
    'mean_houses':   mean_houses,
    'rate_cap':      rate_cap,
    'feature_cols':  feature_cols,
    'county_mapping': dict(enumerate(pd.Categorical(df_gam['GEOID']).categories))
}
joblib.dump(bundle, "gam_claims_model_county.pkl")
print("\nSaved model bundle to 'gam_claims_model_county.pkl'")

# -------------------------------
# 10. Partial Dependence Plots (GAM native)
# -------------------------------

# -------------------------------
# Manual PDP for Booster
# -------------------------------
for i, feature in enumerate(feature_cols):
    values = np.linspace(
        X_gbdt[:, i].min(),
        X_gbdt[:, i].max(),
        50
    )
    
    pdp_values = []
    
    for v in values:
        X_temp = X_gbdt.copy()
        X_temp[:, i] = v
        preds = gbdt.predict(X_temp)
        pdp_values.append(np.mean(preds))
    
    plt.figure()
    plt.plot(values, pdp_values)
    plt.xlabel(feature)
    plt.ylabel("Partial Dependence")
    plt.title(f"PDP - {feature}")
    plt.savefig(f"pdp_{feature}.png")
    plt.close()