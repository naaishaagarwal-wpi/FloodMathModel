import pandas as pd
import numpy as np
from pygam import PoissonGAM, s, f
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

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
df_hist = df_hist.rename(columns={'housing_units':'houses', 'num_claims':'structural_claim_count'})

df_gam = df_hist.dropna(subset=feature_cols + ['houses', 'structural_claim_count', 'GEOID']).copy()
df_gam = df_gam[df_gam['houses'] > 0].copy()

# Exposure weights
exposure_all = df_gam['houses'].values / df_gam['houses'].mean()
weights_all = exposure_all.copy()

# Scaled rainfall features
scaler = StandardScaler()
X_rain = df_gam[feature_cols].values
X_scaled = scaler.fit_transform(X_rain)

county_codes = pd.Categorical(df_gam['GEOID']).codes
state_codes = pd.Categorical(df_gam['state']).codes

y_all = df_gam['structural_claim_count'].values

# -------------------------------
# 4. Cross-validation setup
# -------------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)

def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

# -------------------------------
# 5. CV for each model
# -------------------------------
results = {}

# --- 5.1 GAM: rainfall + county ---
mae_list, rmse_list, r2_list = [], [], []
for train_idx, test_idx in kf.split(X_scaled):
    X_train = np.column_stack([county_codes[train_idx], X_scaled[train_idx]])
    X_test  = np.column_stack([county_codes[test_idx],  X_scaled[test_idx]])
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    w_train, w_test = weights_all[train_idx], weights_all[test_idx]
    exposure_train, exposure_test = exposure_all[train_idx], exposure_all[test_idx]
    
    gam = PoissonGAM(f(0) + s(1, n_splines=8) + s(2, n_splines=8) +
                     s(3, n_splines=8) + s(4, n_splines=8))
    gam.fit(X_train, y_train, weights=w_train, exposure=exposure_train)
    y_pred = gam.predict(X_test, exposure=exposure_test)
    
    mae, rmse, r2 = evaluate(y_test, y_pred)
    mae_list.append(mae)
    rmse_list.append(rmse)
    r2_list.append(r2)
results['GAM_county'] = (np.mean(mae_list), np.mean(rmse_list), np.mean(r2_list))

# --- 5.2 GAM: rainfall + year + county ---
mae_list, rmse_list, r2_list = [], [], []
for train_idx, test_idx in kf.split(X_scaled):
    X_train = np.column_stack([county_codes[train_idx], X_scaled[train_idx], df_gam['year'].values[train_idx]])
    X_test  = np.column_stack([county_codes[test_idx],  X_scaled[test_idx], df_gam['year'].values[test_idx]])
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    w_train, w_test = weights_all[train_idx], weights_all[test_idx]
    exposure_train, exposure_test = exposure_all[train_idx], exposure_all[test_idx]
    
    gam = PoissonGAM(f(0) + s(1, n_splines=8) + s(2, n_splines=8) +
                     s(3, n_splines=8) + s(4, n_splines=8) + s(5, n_splines=10))
    gam.fit(X_train, y_train, weights=w_train, exposure=exposure_train)
    y_pred = gam.predict(X_test, exposure=exposure_test)
    
    mae, rmse, r2 = evaluate(y_test, y_pred)
    mae_list.append(mae)
    rmse_list.append(rmse)
    r2_list.append(r2)
results['GAM_year'] = (np.mean(mae_list), np.mean(rmse_list), np.mean(r2_list))

# --- 5.3 LightGBM GBDT ---
mae_list, rmse_list, r2_list = [], [], []
X_all_gbdt = np.column_stack([X_scaled, county_codes.reshape(-1,1)])
for train_idx, test_idx in kf.split(X_all_gbdt):
    X_train, X_test = X_all_gbdt[train_idx], X_all_gbdt[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    w_train, w_test = weights_all[train_idx], weights_all[test_idx]
    
    lgb_train = lgb.Dataset(X_train, label=y_train, weight=w_train)
    params = {
        'objective':'poisson',
        'metric':'rmse',
        'num_leaves':31,
        'learning_rate':0.05,
        'verbose':-1
    }
    model = lgb.train(params, lgb_train, num_boost_round=500)
    y_pred = model.predict(X_test)
    
    mae, rmse, r2 = evaluate(y_test, y_pred)
    mae_list.append(mae)
    rmse_list.append(rmse)
    r2_list.append(r2)
results['GBDT'] = (np.mean(mae_list), np.mean(rmse_list), np.mean(r2_list))

# --- 5.4 Ensemble GAM_year + GBDT ---
# Use same folds, average predictions
mae_list, rmse_list, r2_list = [], [], []
for train_idx, test_idx in kf.split(X_scaled):
    # GAM_year
    X_train_gam = np.column_stack([county_codes[train_idx], X_scaled[train_idx], df_gam['year'].values[train_idx]])
    X_test_gam  = np.column_stack([county_codes[test_idx],  X_scaled[test_idx], df_gam['year'].values[test_idx]])
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    w_train, w_test = weights_all[train_idx], weights_all[test_idx]
    exposure_train, exposure_test = exposure_all[train_idx], exposure_all[test_idx]
    
    gam = PoissonGAM(f(0) + s(1, n_splines=8) + s(2, n_splines=8) +
                     s(3, n_splines=8) + s(4, n_splines=8) + s(5, n_splines=10))
    gam.fit(X_train_gam, y_train, weights=w_train, exposure=exposure_train)
    y_pred_gam = gam.predict(X_test_gam, exposure=exposure_test)
    
    # GBDT
    X_train_gbdt, X_test_gbdt = X_all_gbdt[train_idx], X_all_gbdt[test_idx]
    lgb_train = lgb.Dataset(X_train_gbdt, label=y_train, weight=w_train)
    params = {
        'objective':'poisson',
        'metric':'rmse',
        'num_leaves':31,
        'learning_rate':0.05,
        'verbose':-1
    }
    model = lgb.train(params, lgb_train, num_boost_round=500)
    y_pred_gbdt = model.predict(X_test_gbdt)
    
    y_pred_ens = 0.5 * (y_pred_gam + y_pred_gbdt)
    mae, rmse, r2 = evaluate(y_test, y_pred_ens)
    mae_list.append(mae)
    rmse_list.append(rmse)
    r2_list.append(r2)
results['Ensemble'] = (np.mean(mae_list), np.mean(rmse_list), np.mean(r2_list))

# -------------------------------
# 6. Print CV results
# -------------------------------
print("\n--- Cross-Validated Model Comparison ---")
for k, v in results.items():
    mae, rmse, r2 = v
    print(f"{k:20s} | MAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.3f}")