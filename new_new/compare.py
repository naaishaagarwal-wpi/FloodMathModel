import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb
from pygam import PoissonGAM, s, f
import statsmodels.api as sm
from statsmodels.discrete.count_model import NegativeBinomial
import warnings
warnings.filterwarnings("ignore")

# -------------------------
# Load your dataset
# -------------------------
df = pd.read_csv("new_new/merged_dataset_cleaned.csv")  # Replace with your path

# Features
weather_cols = ['R1mm', 'R10mm', 'R20mm', 'R95pDAYS']
exposure_col = 'housing_units'  # Can also use 'num_properties_at_risk'
categorical_cols = ['NAME']  # Replace with your county column name
target = 'structural_claim_count'

# -------------------------
# Preprocessing
# -------------------------
# One-hot encode county for GLM / NB
ohe = OneHotEncoder(drop='first', sparse=False)
county_encoded = ohe.fit_transform(df[categorical_cols])
county_cols = ohe.get_feature_names_out(categorical_cols)
df_encoded = pd.DataFrame(county_encoded, columns=county_cols)
df_model = pd.concat([df, df_encoded], axis=1)

feature_cols = weather_cols + list(county_cols)

# Optional: log-transform exposure for NB/Poisson offset
df_model['log_exposure'] = np.log(df_model[exposure_col])

# -------------------------
# Cross-validation setup
# -------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)

results = {
    'NegativeBinomial': [],
    'GAM': [],
    'RandomForest': [],
    'LightGBM': []
}

# -------------------------
# 1. Negative Binomial GLM
# -------------------------
print("Running Negative Binomial GLM...")
X_nb = df_model[feature_cols]
y_nb = df_model[target]

for train_idx, test_idx in kf.split(X_nb):
    X_train, X_test = X_nb.iloc[train_idx], X_nb.iloc[test_idx]
    y_train, y_test = y_nb.iloc[train_idx], y_nb.iloc[test_idx]
    
    X_train_const = sm.add_constant(X_train)
    X_test_const = sm.add_constant(X_test)
    
    nb_model = NegativeBinomial(y_train, X_train_const).fit(disp=0)
    y_pred = nb_model.predict(X_test_const)
    
    results['NegativeBinomial'].append({
        'MAE': mean_absolute_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred))
    })

# -------------------------
# 2. GAM (Poisson)
# -------------------------
print("Running GAM (Poisson)...")
X_gam = df_model[weather_cols].values
y_gam = df_model[target].values
offset = df_model['log_exposure'].values  # exposure offset

gam_model = PoissonGAM(s(0) + s(1) + s(2) + s(3))
gam_model.gridsearch(X_gam, y_gam, weights=None)

y_pred_gam = gam_model.predict(X_gam)
results['GAM'].append({
    'MAE': mean_absolute_error(y_gam, y_pred_gam),
    'RMSE': np.sqrt(mean_squared_error(y_gam, y_pred_gam))
})

# -------------------------
# 3. Random Forest
# -------------------------
print("Running Random Forest...")
X_rf = df_model[weather_cols + categorical_cols + [exposure_col]]
y_rf = df_model[target]

for train_idx, test_idx in kf.split(X_rf):
    X_train, X_test = X_rf.iloc[train_idx], X_rf.iloc[test_idx]
    y_train, y_test = y_rf.iloc[train_idx], y_rf.iloc[test_idx]
    
    rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    
    results['RandomForest'].append({
        'MAE': mean_absolute_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred))
    })

# -------------------------
# 4. LightGBM (Poisson)
# -------------------------
print("Running LightGBM Poisson...")
X_lgb = df_model[weather_cols + categorical_cols + [exposure_col]]
y_lgb = df_model[target]

for train_idx, test_idx in kf.split(X_lgb):
    X_train, X_test = X_lgb.iloc[train_idx], X_lgb.iloc[test_idx]
    y_train, y_test = y_lgb.iloc[train_idx], y_lgb.iloc[test_idx]
    
    lgb_train = lgb.Dataset(X_train, y_train)
    lgb_test = lgb.Dataset(X_test, y_test, reference=lgb_train)
    
    params = {
        'objective': 'poisson',
        'metric': 'poisson',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'verbose': -1
    }
    
    lgb_model = lgb.train(params, lgb_train, valid_sets=[lgb_test], num_boost_round=500, early_stopping_rounds=50, verbose_eval=False)
    y_pred = lgb_model.predict(X_test)
    
    results['LightGBM'].append({
        'MAE': mean_absolute_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred))
    })

# -------------------------
# 5. Sensitivity Analysis (Simple)
# -------------------------
print("\nPerforming simple sensitivity analysis...")
sensitivity_features = weather_cols + [exposure_col]
for feature in sensitivity_features:
    original_mean = df_model[feature].mean()
    df_model[feature] = df_model[feature] * 1.1  # +10%
    y_pred_sens = lgb_model.predict(df_model[weather_cols + categorical_cols + [exposure_col]])
    print(f"10% increase in {feature} -> LightGBM predicted mean change: {y_pred_sens.mean() - y_lgb.mean():.2f}")
    df_model[feature] = original_mean  # reset

# -------------------------
# 6. Print CV metrics
# -------------------------
print("\nCross-Validation Metrics (MAE / RMSE):")
for model_name, folds in results.items():
    maes = [f['MAE'] for f in folds]
    rmses = [f['RMSE'] for f in folds]
    print(f"{model_name}: MAE={np.mean(maes):.2f}, RMSE={np.mean(rmses):.2f}")