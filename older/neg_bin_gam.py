import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.gam.api import GLMGam, BSplines
from statsmodels.genmod.families import NegativeBinomial
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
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

df['low_days']      = (df['R1mm']  - df['R10mm']).clip(lower=0)
df['moderate_days'] = (df['R10mm'] - df['R20mm']).clip(lower=0)
df['high_days']     = (df['R20mm'] - df['R95pDAYS']).clip(lower=0)
df['extreme_days']  = df['R95pDAYS'].clip(lower=0)

feature_cols = ['low_days','moderate_days','high_days','extreme_days']

# -------------------------------
# 3. Filter historical data & remove missing/zero houses
# -------------------------------
df_hist = df[df['year'] <= 2024].copy()
df_gam = df_hist.dropna(subset=feature_cols + ['houses', 'structural_claim_count'])
df_gam = df_gam[df_gam['houses'] > 0].copy()
print(f"Training rows before filtering: {len(df_gam)}")

# -------------------------------
# 3a. Inspect claim distribution
# -------------------------------
print("\n--- Claim Count Summary ---")
print(df_gam['structural_claim_count'].describe())

plt.figure(figsize=(8,5))
sns.histplot(df_gam['structural_claim_count'], bins=30, kde=False)
plt.xlabel("Number of Structural Claims")
plt.ylabel("Frequency")
plt.title("Distribution of Structural Claims")
plt.grid(True)
plt.show()

# -------------------------------
# 3b. Filter out extreme claims (above 85th percentile)
# -------------------------------
claim_85th = df_gam['structural_claim_count'].quantile(0.85)
print(f"\n85th percentile of claims: {claim_85th}")

df_gam_filtered = df_gam[df_gam['structural_claim_count'] <= claim_85th].copy()
print(f"Rows after filtering: {len(df_gam_filtered)}")

# -------------------------------
# 4. Feature scaling (filtered)
# -------------------------------
X_raw = df_gam_filtered[feature_cols].values
y = df_gam_filtered['structural_claim_count'].values
offset = np.log(df_gam_filtered['houses'].values)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

# -------------------------------
# 5. Define spline basis (filtered)
# -------------------------------
splines = BSplines(
    X_scaled,
    df=[6,6,6,6],
    degree=[3,3,3,3]
)

# -------------------------------
# 6. Fit Negative Binomial GAM (filtered)
# -------------------------------
gam = GLMGam(
    y,
    smoother=splines,
    offset=offset,
    family=NegativeBinomial(alpha=5)
)

result = gam.fit()
print(result.summary())

# -------------------------------
# 7. Predictions and evaluation (filtered)
# -------------------------------
df_gam_filtered['pred_gam'] = result.predict()

mae  = mean_absolute_error(y, df_gam_filtered['pred_gam'])
rmse = np.sqrt(mean_squared_error(y, df_gam_filtered['pred_gam']))
r2   = 1 - np.sum((y - df_gam_filtered['pred_gam'])**2) / np.sum((y - np.mean(y))**2)
pseudo_r2 = 1 - result.deviance / result.null_deviance

print("\n--- Negative Binomial GAM Evaluation (Filtered) ---")
print(f"MAE:        {mae:.2f}")
print(f"RMSE:       {rmse:.2f}")
print(f"Classic R²: {r2:.3f}")
print(f"Pseudo-R²:  {pseudo_r2:.3f}")

# -------------------------------
# 8. 5-Fold Cross Validation (filtered)
# -------------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_r2_list = []

for train_idx, test_idx in kf.split(X_raw):
    # Split raw data
    X_tr_raw, X_te_raw = X_raw[train_idx], X_raw[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]
    off_tr, off_te = offset[train_idx], offset[test_idx]

    # Fit scaler only on training fold
    scaler_cv = StandardScaler()
    X_tr = scaler_cv.fit_transform(X_tr_raw)
    X_te = scaler_cv.transform(X_te_raw)

    # Build spline on training data
    spl_tr = BSplines(
        X_tr,
        df=[6,6,6,6],
        degree=[3,3,3,3]
    )

    gam_cv = GLMGam(
        y_tr,
        smoother=spl_tr,
        offset=off_tr,
        family=NegativeBinomial(alpha=0.1)
    ).fit()

    # Predict safely on test fold
    y_pred = gam_cv.predict(
        exog=None,
        exog_smooth=X_te,
        offset=off_te
    )

    cv_r2 = 1 - np.sum((y_te - y_pred)**2) / np.sum((y_te - np.mean(y_te))**2)
    cv_r2_list.append(cv_r2)

print(f"\nCV R² (5-fold, filtered): {np.mean(cv_r2_list):.3f}")

# -------------------------------
# 9. Plot actual vs predicted
# -------------------------------
plt.figure(figsize=(10,5))
plt.plot(df_gam_filtered['year'], y, 'o-', label='Actual')
plt.plot(df_gam_filtered['year'], df_gam_filtered['pred_gam'], 'x--', label='NB-GAM Predicted')
plt.xlabel("Year")
plt.ylabel("Claims")
plt.title("Negative Binomial GAM: Actual vs Predicted Structural Claims (Filtered)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("nb_gam_actual_vs_predicted_filtered.png", dpi=150)
plt.show()

# -------------------------------
# 10. Save model
# -------------------------------
bundle = {
    'result': result,
    'scaler': scaler,
    'feature_cols': feature_cols
}

joblib.dump(bundle, "nb_gam_claims_model_statsmodels_filtered.pkl")
print("\nSaved filtered model bundle.")