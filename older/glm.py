import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.genmod.families import NegativeBinomial
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import seaborn as sns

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
# 3. Historical data
# -------------------------------
df_hist = df[df['year'] <= 2024].copy()
df_gam = df_hist.dropna(subset=feature_cols + ['houses', 'structural_claim_count'])
df_gam = df_gam[df_gam['houses'] > 0].copy()
print(f"Training rows before filtering: {len(df_gam)}")

# -------------------------------
# 3a. Claim distribution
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
# 3b. Winsorize at 85th percentile
# -------------------------------
claim_85th = df_gam['structural_claim_count'].quantile(0.85)
df_gam['claims_winsor'] = np.minimum(df_gam['structural_claim_count'], claim_85th)
print(f"85th percentile of claims: {claim_85th}")

# -------------------------------
# 4. Log-transform (stabilize variance)
# -------------------------------
df_gam['y_log'] = np.log1p(df_gam['claims_winsor'])

# -------------------------------
# 5. Feature scaling
# -------------------------------
X_raw = df_gam[feature_cols].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

y = df_gam['y_log'].values
offset = np.log(df_gam['houses'].values)

# -------------------------------
# 6. Fit Negative Binomial GLM
# -------------------------------
X_design = sm.add_constant(X_scaled)
glm_nb = sm.GLM(y, X_design, family=NegativeBinomial())
result = glm_nb.fit()
print(result.summary())

# -------------------------------
# 7. Predictions and back-transform
# -------------------------------
df_gam['pred_log'] = result.predict(X_design)
df_gam['pred_claims'] = np.expm1(df_gam['pred_log'])  # invert log1p

mae  = mean_absolute_error(df_gam['claims_winsor'], df_gam['pred_claims'])
rmse = np.sqrt(mean_squared_error(df_gam['claims_winsor'], df_gam['pred_claims']))
r2   = 1 - np.sum((df_gam['claims_winsor'] - df_gam['pred_claims'])**2) / np.sum((df_gam['claims_winsor'] - np.mean(df_gam['claims_winsor']))**2)

print("\n--- Negative Binomial GLM Evaluation (Log + Winsorized) ---")
print(f"MAE:        {mae:.2f}")
print(f"RMSE:       {rmse:.2f}")
print(f"Classic R²: {r2:.3f}")

# -------------------------------
# 8. 5-Fold CV
# -------------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_r2_list = []

for train_idx, test_idx in kf.split(X_scaled):
    X_tr, X_te = X_scaled[train_idx], X_scaled[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]
    off_tr, off_te = offset[train_idx], offset[test_idx]

    X_tr_design = sm.add_constant(X_tr)
    X_te_design = sm.add_constant(X_te)

    glm_cv = sm.GLM(y_tr, X_tr_design, family=NegativeBinomial()).fit()
    y_pred = glm_cv.predict(X_te_design)
    y_pred_claims = np.expm1(y_pred)

    cv_r2 = 1 - np.sum((np.expm1(y_te) - y_pred_claims)**2) / np.sum((np.expm1(y_te) - np.mean(np.expm1(y_te)))**2)
    cv_r2_list.append(cv_r2)

print(f"CV R² (5-fold): {np.mean(cv_r2_list):.3f}")

# -------------------------------
# 9. Plot
# -------------------------------
plt.figure(figsize=(10,5))
plt.plot(df_gam['year'], df_gam['claims_winsor'], 'o-', label='Actual')
plt.plot(df_gam['year'], df_gam['pred_claims'], 'x--', label='Predicted')
plt.xlabel("Year")
plt.ylabel("Claims")
plt.title("Negative Binomial GLM: Log + Winsorized Claims")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------------------
# 10. Save model
# -------------------------------
bundle = {
    'result': result,
    'scaler': scaler,
    'feature_cols': feature_cols
}
joblib.dump(bundle, "nb_glm_log_winsor_model.pkl")
print("\nSaved model bundle.")