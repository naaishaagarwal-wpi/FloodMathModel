import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pygam import PoissonGAM, s
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import joblib

# -------------------------------
# 1. Load dataset
# -------------------------------
df = pd.read_csv("houston_bbox_filtered_with_houses.csv")

# -------------------------------
# 2. Create mutually exclusive rainfall bands
# -------------------------------

df['R1mm'] = pd.to_numeric(df['R1mm'], errors='coerce')
df['R10mm'] = pd.to_numeric(df['R10mm'], errors='coerce')
df['R20mm'] = pd.to_numeric(df['R20mm'], errors='coerce')
df['R95pDAYS'] = pd.to_numeric(df['R95pDAYS'], errors='coerce')

df['low_days']      = df['R1mm']  - df['R10mm']
df['moderate_days'] = df['R10mm'] - df['R20mm']
df['high_days']     = df['R20mm'] - df['R95pDAYS']
df['extreme_days']  = df['R95pDAYS']

# Ensure no negatives (can happen from rounding)
for col in ['low_days','moderate_days','high_days','extreme_days']:
    df[col] = df[col].clip(lower=0)

feature_cols = ['low_days','moderate_days','high_days','extreme_days']
df[feature_cols].describe()

# -------------------------------
# 3. Use historical data only (1978–2024)
# -------------------------------
df_hist = df[df['year'] <= 2024].copy()

df_gam = df_hist.dropna(subset=feature_cols + ['houses', 'structural_claim_count'])
df_gam = df_gam[df_gam['houses'] > 0].copy()

print(f"Training rows: {len(df_gam)}")
print()
print("--- Rainfall Feature Correlations ---")
print(df_gam[feature_cols].corr().round(3))
print()

# -------------------------------
# 4. Feature scaling
# -------------------------------
scaler = StandardScaler()
X_raw  = df_gam[feature_cols].values
X_gam  = scaler.fit_transform(X_raw)
y_gam = df_gam['structural_claim_count'].values / df_gam['houses'].values
exposure = np.ones_like(y_gam)

# -------------------------------
# 5. Exposure offset (normalised)
# -------------------------------
mean_houses = df_gam['houses'].mean()
exposure    = df_gam['houses'].values / mean_houses
weights     = exposure.copy()

# -------------------------------
# 6. Fit GAM
# -------------------------------
gam = PoissonGAM(
    s(0, n_splines=4, lam=50) +
    s(1, n_splines=4, lam=50) +
    s(2, n_splines=4, lam=50) +
    s(3, n_splines=4, lam=50)
)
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
            s(0, n_splines=4, lam=50) +
        s(1, n_splines=4, lam=50) +
        s(2, n_splines=4, lam=50) +
        s(3, n_splines=4, lam=50)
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
# 9. Plot actual vs predicted
# -------------------------------
plt.figure(figsize=(10, 5))
plt.plot(df_gam['year'], y_gam, 'o-', label='Actual')
plt.plot(df_gam['year'], df_gam['pred_gam'], 'x--', label='GAM Predicted')
plt.xlabel("Year")
plt.ylabel("Claims")
plt.title("GAM: Actual vs Predicted Structural Claims (1978–2024)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("gam_actual_vs_predicted.png", dpi=150)
plt.show()
print("Saved: gam_actual_vs_predicted.png")

# -------------------------------
# 10. Partial dependence plots
# -------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
axes = axes.flatten()
for i, (ax, fname) in enumerate(zip(axes, feature_cols)):
    XX = gam.generate_X_grid(term=i)
    pdep, confi = gam.partial_dependence(term=i, X=XX, width=0.95)
    ax.plot(XX[:, i], pdep, color='steelblue')
    ax.fill_between(XX[:, i], confi[:, 0], confi[:, 1], alpha=0.3, color='steelblue')
    ax.set_title(f"Partial Dependence: {fname}")
    ax.set_xlabel(f"{fname} (standardised)")
    ax.set_ylabel("Effect on log(rate)")
    ax.grid(True)
plt.tight_layout()
plt.savefig("gam_partial_dependence3.png", dpi=150)
plt.show()
print("Saved: gam_partial_dependenc3.png")

# -------------------------------
# 11. Save model bundle
#     Load this later to predict on future data:
#
#     bundle      = joblib.load('gam_claims_model.pkl')
#     X_new       = bundle['scaler'].transform(X_raw)
#     exp_new     = houses / bundle['mean_houses']
#     preds       = bundle['gam'].predict(X_new, exposure=exp_new)
#     max_rate    = bundle['rate_cap']
#     preds       = np.minimum(preds, max_rate * houses)
# -------------------------------
max_historical_rate = (y_gam / df_gam['houses'].values).max()
rate_cap = max_historical_rate * 1.5   # 50% headroom above historical max rate

bundle = {
    'gam':          gam,
    'scaler':       scaler,
    'mean_houses':  mean_houses,
    'rate_cap':     rate_cap,
    'feature_cols': feature_cols,
}
joblib.dump(bundle, "gam_claims_model3.pkl")
print("\nSaved model bundle to 'gam_claims_model.pkl'")