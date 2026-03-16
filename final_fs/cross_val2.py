import pandas as pd
import numpy as np
import lightgbm as lgb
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
    subset=feature_cols + ['houses', 'structural_claim_count', 'GEOID']
).copy()
df_gam = df_gam[df_gam['houses'] > 0].copy()

# -------------------------------
# 4. Feature scaling
# -------------------------------
scaler = StandardScaler()
X_rain = df_gam[feature_cols].values
X_scaled = scaler.fit_transform(X_rain)

county_codes = pd.Categorical(df_gam['GEOID']).codes
X_all = np.column_stack([X_scaled, county_codes.reshape(-1,1)])

y_all = df_gam['structural_claim_count'].values
exposure_all = df_gam['houses'].values / df_gam['houses'].mean()  # weights for Poisson

# -------------------------------
# 5. 5-Fold Cross Validation
# -------------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)

mae_list, rmse_list, r2_list = [], [], []

print("Starting 5-Fold CV...\n")

for fold, (train_idx, test_idx) in enumerate(kf.split(X_all), 1):
    X_train, X_test = X_all[train_idx], X_all[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    w_train, w_test = exposure_all[train_idx], exposure_all[test_idx]

    # LightGBM Poisson
    lgb_train = lgb.Dataset(X_train, label=y_train, weight=w_train)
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

    model = lgb.train(params, lgb_train, num_boost_round=500)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    mae_list.append(mae)
    rmse_list.append(rmse)
    r2_list.append(r2)

    print(f"Fold {fold}")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²:   {r2:.3f}\n")

# -------------------------------
# 6. CV Summary
# -------------------------------
print("="*30)
print("5-Fold Cross Validation Results")
print("="*30)
print(f"MAE  : {np.mean(mae_list):.2f} ± {np.std(mae_list):.2f}")
print(f"RMSE : {np.mean(rmse_list):.2f} ± {np.std(rmse_list):.2f}")
print(f"R²   : {np.mean(r2_list):.3f} ± {np.std(r2_list):.3f}")