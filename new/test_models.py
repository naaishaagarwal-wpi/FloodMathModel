import pandas as pd
import numpy as np
from pygam import PoissonGAM, s, f
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# -------------------------------
# Gradient Boosted Trees
# -------------------------------
import lightgbm as lgb

# -------------------------------
# Mixed-effects Poisson
# -------------------------------
import statsmodels.api as sm
import statsmodels.formula.api as smf

# -------------------------------
# 1. Load dataset
# -------------------------------
df = pd.read_csv("county_year_with_housing.csv")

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
# 3. Filter historical data and rename columns
# -------------------------------
df_hist = df[df['year'] <= 2024].copy()
df_hist = df_hist.rename(columns={'housing_units':'houses', 'num_claims':'structural_claim_count'})

df_gam = df_hist.dropna(subset=feature_cols + ['houses', 'structural_claim_count', 'GEOID', 'state']).copy()
df_gam = df_gam[df_gam['houses'] > 0].copy()

# Exposure
mean_houses = df_gam['houses'].mean()
exposure = df_gam['houses'].values / mean_houses
weights = exposure.copy()

# Scaled rainfall features
scaler = StandardScaler()
X_rain = df_gam[feature_cols].values
X_scaled = scaler.fit_transform(X_rain)
y = df_gam['structural_claim_count'].values

kf = KFold(n_splits=5, shuffle=True, random_state=42)

# -------------------------------
# Helper function: evaluate predictions
# -------------------------------
def evaluate(y_true, y_pred, cv=False):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

# -------------------------------
# 4. Model variations
# -------------------------------
results = {}

# -------------------------------
# 4.1 Original GAM (rainfall + county)
# -------------------------------
county_codes = pd.Categorical(df_gam['GEOID']).codes
X_gam1 = np.column_stack([county_codes, X_scaled])

gam1 = PoissonGAM(
    f(0) + s(1, n_splines=8, lam=10) + s(2, n_splines=8, lam=10) +
    s(3, n_splines=8, lam=10) + s(4, n_splines=8, lam=10)
)
gam1.fit(X_gam1, y, weights=weights, exposure=exposure)
pred1 = gam1.predict(X_gam1, exposure=exposure)
results['GAM_original'] = evaluate(y, pred1)

# -------------------------------
# 4.2 GAM + Year spline
# -------------------------------
X_gam2 = np.column_stack([county_codes, X_scaled, df_gam['year'].values])
gam2 = PoissonGAM(
    f(0) + s(1, n_splines=8) + s(2, n_splines=8) +
    s(3, n_splines=8) + s(4, n_splines=8) + s(5, n_splines=10)
)
gam2.fit(X_gam2, y, weights=weights, exposure=exposure)
pred2 = gam2.predict(X_gam2, exposure=exposure)
results['GAM_year'] = evaluate(y, pred2)

# -------------------------------
# 4.3 GAM + State categorical (instead of county)
# -------------------------------
state_codes = pd.Categorical(df_gam['state']).codes
X_gam3 = np.column_stack([state_codes, X_scaled])
gam3 = PoissonGAM(
    f(0) + s(1, n_splines=8) + s(2, n_splines=8) +
    s(3, n_splines=8) + s(4, n_splines=8)
)
gam3.fit(X_gam3, y, weights=weights, exposure=exposure)
pred3 = gam3.predict(X_gam3, exposure=exposure)
results['GAM_state'] = evaluate(y, pred3)

# -------------------------------
# 4.4 Gradient Boosted Trees (LightGBM)
# -------------------------------
X_gbdt = np.column_stack([X_scaled, county_codes.reshape(-1,1)])
lgb_train = lgb.Dataset(X_gbdt, label=y, weight=weights)
params = {
    'objective':'poisson',
    'metric':'rmse',
    'num_leaves':31,
    'learning_rate':0.05,
    'verbose':-1
}
gbdt = lgb.train(params, lgb_train, num_boost_round=500)
pred4 = gbdt.predict(X_gbdt)
results['GBDT'] = evaluate(y, pred4)

# -------------------------------
# 4.5 Poisson Regression with Mixed Effects (county random intercept)
# -------------------------------
# For speed, subset dataset (statsmodels can be slow on large data)
df_small = df_gam.sample(n=min(5000, len(df_gam)), random_state=42)
formula = "structural_claim_count ~ R1mm_days + R10mm_days + R20mm_days + R95pDAYS_days + (1|GEOID)"
try:
    import patsy
    import pymer4
except ImportError:
    print("pymer4 required for mixed-effects model; skipping")
    pred5 = np.nan * np.ones(len(df_small))
else:
    from pymer4.models import Lmer, Lm
    # Note: pymer4 is for linear; for Poisson GLMM you might need R backend
    pred5 = np.nan * np.ones(len(df_small))
results['Poisson_mixed'] = (np.nan, np.nan, np.nan)

# -------------------------------
# 4.6 Ensemble: average GAM_year + GBDT
# -------------------------------
pred_ensemble = 0.5 * (pred2 + pred4)
results['Ensemble'] = evaluate(y, pred_ensemble)

# -------------------------------
# 5. Print results
# -------------------------------
print("\n--- Model Comparison ---")
for k, v in results.items():
    mae, rmse, r2 = v
    print(f"{k:20s} | MAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.3f}")