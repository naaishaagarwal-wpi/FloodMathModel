import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pygam import PoissonGAM, s
import joblib  # for saving/loading the GAM

# -------------------------------
# 1. Load dataset
# -------------------------------
df = pd.read_csv("combined_data.csv")  # must include year, houses, claim count, rainfall metrics

# -------------------------------
# 2. Convert rainfall columns from timedelta strings to numeric days
# -------------------------------
def timedelta_to_days(td_str):
    if pd.isna(td_str):
        return np.nan
    parts = td_str.split()
    days = float(parts[0])
    if len(parts) > 1:
        time_part = parts[1]
        if ':' in time_part:
            h, m, s = map(float, time_part.split(":"))
            days += h/24 + m/1440 + s/86400
    return days

rainfall_cols = ['R1mm', 'R10mm', 'R20mm', 'R95pDAYS']
for col in rainfall_cols:
    df[col+'_days'] = df[col].apply(timedelta_to_days)

# -------------------------------
# 3. Prepare weights
# -------------------------------
df['log_houses'] = np.log(df['houses'])
df_gam = df.dropna(subset=['R1mm_days','R10mm_days','R20mm_days','R95pDAYS_days','houses','structural_claim_count'])
df_gam = df_gam[df_gam['houses'] > 0]

X_gam = df_gam[['R1mm_days','R10mm_days','R20mm_days','R95pDAYS_days']].values
y_gam = df_gam['structural_claim_count'].values
weights = df_gam['houses'].values

# -------------------------------
# 4. Fit GAM (Poisson with smoothing)
# -------------------------------
gam = PoissonGAM(s(0) + s(1) + s(2) + s(3)).fit(X_gam, y_gam, weights=weights)

# -------------------------------
# 5. Predictions for training set
# -------------------------------
df_gam['pred_gam'] = gam.predict(X_gam)

# -------------------------------
# 6. Evaluate GAM
# -------------------------------
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# MAE and RMSE
mae = mean_absolute_error(y_gam, df_gam['pred_gam'])
rmse = np.sqrt(mean_squared_error(y_gam, df_gam['pred_gam']))

# Classic R² (variance explained)
r2 = 1 - np.sum((y_gam - df_gam['pred_gam'])**2) / np.sum((y_gam - np.mean(y_gam))**2)

# Pseudo-R² (deviance-based)
null_pred = np.mean(y_gam)
null_deviance = np.sum((y_gam - null_pred)**2)
resid_deviance = np.sum((y_gam - df_gam['pred_gam'])**2)
pseudo_r2 = 1 - resid_deviance / null_deviance

# Cross-validated R² (optional, robust predictive measure)
from sklearn.model_selection import KFold
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_r2_list = []
for train_idx, test_idx in kf.split(X_gam):
    X_tr, X_te = X_gam[train_idx], X_gam[test_idx]
    y_tr, y_te = y_gam[train_idx], y_gam[test_idx]
    w_tr = weights[train_idx]
    gam_cv = PoissonGAM(s(0)+s(1)+s(2)+s(3)).fit(X_tr, y_tr, weights=w_tr)
    y_pred = gam_cv.predict(X_te)
    cv_r2 = 1 - np.sum((y_te - y_pred)**2)/np.sum((y_te - np.mean(y_te))**2)
    cv_r2_list.append(cv_r2)
cv_r2_mean = np.mean(cv_r2_list)

print("--- GAM Evaluation ---")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"Classic R²: {r2:.3f}")
print(f"Pseudo-R²: {pseudo_r2:.3f}")
print(f"CV R² (5-fold): {cv_r2_mean:.3f}")

# -------------------------------
# 7. Plot actual vs predicted
# -------------------------------
plt.figure(figsize=(10,5))
plt.plot(df_gam['year'], y_gam, 'o-', label='Actual')
plt.plot(df_gam['year'], df_gam['pred_gam'], 'x-', label='GAM Predicted')
plt.xlabel("Year")
plt.ylabel("Claims")
plt.title("GAM: Actual vs Predicted Claims")
plt.legend()
plt.grid(True)
plt.show()

# -------------------------------
# 8. Save GAM model for future predictions
# -------------------------------
joblib.dump(gam, "gam_claims_model.pkl")
print("Saved GAM model to 'gam_claims_model.pkl'")