import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import lightgbm as lgb

from pygam import PoissonGAM, s, f
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.inspection import partial_dependence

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

rainfall_cols = ['R1mm', 'R10mm', 'R20mm', 'R95pDAYS']
feature_cols  = ['R1mm_days', 'R10mm_days', 'R20mm_days', 'R95pDAYS_days']

for col in rainfall_cols:
    df[col + '_days'] = df[col].apply(timedelta_to_days)

# -------------------------------
# 3. Filter historical data
# -------------------------------
df_hist = df[df['year'] <= 2024].copy()
df_hist = df_hist.rename(columns={
    'housing_units':'houses',
    'num_claims':'structural_claim_count'
})

df_gam = df_hist.dropna(
    subset=feature_cols + ['houses', 'structural_claim_count', 'GEOID', 'state']
).copy()

df_gam = df_gam[df_gam['houses'] > 0].copy()

# Exposure
mean_houses = df_gam['houses'].mean()
exposure = df_gam['houses'].values / mean_houses
weights = exposure.copy()

# -------------------------------
# 4. Feature Scaling
# -------------------------------
scaler = StandardScaler()
X_rain = df_gam[feature_cols].values
X_scaled = scaler.fit_transform(X_rain)
y = df_gam['structural_claim_count'].values

county_codes = pd.Categorical(df_gam['GEOID']).codes
X_gbdt = np.column_stack([X_scaled, county_codes.reshape(-1,1)])

# -------------------------------
# 5. Train GBDT
# -------------------------------
lgb_train = lgb.Dataset(X_gbdt, label=y, weight=weights)

params = {
    'objective':'poisson',
    'metric':'rmse',
    'num_leaves':31,
    'learning_rate':0.05,
    'feature_fraction':0.9,
    'bagging_fraction':0.8,
    'bagging_freq':5,
    'verbose':-1
}

gbdt = lgb.train(params, lgb_train, num_boost_round=500)

pred = gbdt.predict(X_gbdt)

# -------------------------------
# 6. Evaluation
# -------------------------------
def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

mae, rmse, r2 = evaluate(y, pred)

print("\n--- GBDT Performance ---")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R²: {r2:.3f}")

# -------------------------------
# 7. SAVE MODEL + SCALER
# -------------------------------
gbdt.save_model("gbdt_poisson_model.txt")
joblib.dump(scaler, "gbdt_scaler.pkl")

print("\nModel and scaler saved.")

# -------------------------------
# 8. Performance Visualization
# -------------------------------
plt.figure()
plt.scatter(y, pred)
plt.xlabel("Actual Claims")
plt.ylabel("Predicted Claims")
plt.title("Actual vs Predicted (GBDT)")
plt.savefig("gbdt_actual_vs_predicted.png")
plt.close()

# -------------------------------
# 9. Correlation Matrix
# -------------------------------
plt.figure()
corr_matrix = df_gam[feature_cols + ['structural_claim_count']].corr()
sns.heatmap(corr_matrix, annot=True)
plt.title("Correlation Matrix")
plt.savefig("correlation_matrix.png")
plt.close()

# -------------------------------
# 10. Partial Dependence Plots (GAM native)
# -------------------------------

# -------------------------------
# 10. Partial Dependence Plots (GBDT Booster)
# -------------------------------

for i, feature in enumerate(feature_cols):
    
    # Range of feature values (scaled space)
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
    plt.xlabel(feature + " (scaled)")
    plt.ylabel("Predicted Claims")
    plt.title(f"GBDT Partial Dependence - {feature}")
    plt.savefig(f"gbdt_pdp_{feature}.png")
    plt.close()

print("Saved GBDT partial dependence plots.")