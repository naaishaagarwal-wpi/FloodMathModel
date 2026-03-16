import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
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
    parts = str(td_val).split()
    days = float(parts[0])
    if len(parts) > 1 and ":" in parts[1]:
        h, m, s_val = map(float, parts[1].split(":"))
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

# Exposure (weights)
mean_houses = df_gam['houses'].mean()
weights_all = df_gam['houses'].values / mean_houses

# Target
y_all = df_gam['structural_claim_count'].values

# County categorical codes
county_codes_all = pd.Categorical(df_gam['GEOID']).codes.reshape(-1,1)

# -------------------------------
# 4. Cross Validation
# -------------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)

mae_scores = []
rmse_scores = []
r2_scores = []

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

for fold, (train_idx, test_idx) in enumerate(kf.split(df_gam)):

    print(f"\nFold {fold+1}")

    # Split
    X_train_raw = df_gam.iloc[train_idx][feature_cols].values
    X_test_raw  = df_gam.iloc[test_idx][feature_cols].values

    y_train, y_test = y_all[train_idx], y_all[test_idx]
    w_train = weights_all[train_idx]

    # Scale inside fold (NO leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled  = scaler.transform(X_test_raw)

    # Add county codes
    county_train = county_codes_all[train_idx]
    county_test  = county_codes_all[test_idx]

    X_train = np.column_stack([X_train_scaled, county_train])
    X_test  = np.column_stack([X_test_scaled, county_test])

    # Train
    lgb_train = lgb.Dataset(X_train, label=y_train, weight=w_train)
    model = lgb.train(params, lgb_train, num_boost_round=500)

    # Predict on test fold
    preds = model.predict(X_test)

    # Evaluate
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    baseline_pred = np.full_like(y_test, np.mean(y_train))
    baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))

    print(baseline_pred)
    print(baseline_rmse)

    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²:   {r2:.3f}")

    mae_scores.append(mae)
    rmse_scores.append(rmse)
    r2_scores.append(r2)

# -------------------------------
# 5. Final CV Results
# -------------------------------
print("\n==============================")
print("5-Fold Cross Validation Results")
print("==============================")

print(f"MAE  : {np.mean(mae_scores):.2f} ± {np.std(mae_scores):.2f}")
print(f"RMSE : {np.mean(rmse_scores):.2f} ± {np.std(rmse_scores):.2f}")
print(f"R²   : {np.mean(r2_scores):.3f} ± {np.std(r2_scores):.3f}")