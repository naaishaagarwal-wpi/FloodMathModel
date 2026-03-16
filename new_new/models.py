# ==========================================
# MTFC Structural Claims Modeling
# ==========================================
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, GroupKFold, train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pygam import PoissonGAM, s, f
import lightgbm as lgb

# --------------------------
# 1. Load and preprocess data
# --------------------------
df = pd.read_csv("new_new/county_year_merged.csv", dtype={"GEOID": str})

# Define exposure
df['log_housing_units'] = np.log(df['housing_units'])

# Identify predictors
rain_vars = ['R1mm','R10mm','R20mm','R95pDAYS']
flood_vars = ['CFLD_AFREQ','CFLD_EXP_AREA','CFLD_EXPB','CFLD_EXPP','CFLD_EXPPE','CFLD_EXPT','CFLD_HLRB','CFLD_HLRP','CFLD_HLRR','CFLD_EALB','CFLD_EALP','CFLD_EALPE','CFLD_EALT','CFLD_EALS','CFLD_EALR','CFLD_ALRB','CFLD_ALRP','CFLD_ALR_NPCTL','CFLD_RISKV','CFLD_RISKS','CFLD_RISKR','IFLD_EVNTS','IFLD_AFREQ','IFLD_EXP_AREA','IFLD_EXPB','IFLD_EXPP','IFLD_EXPPE','IFLD_EXPA','IFLD_EXPT','IFLD_HLRB','IFLD_HLRP','IFLD_HLRA','IFLD_HLRR','IFLD_EALB','IFLD_EALP','IFLD_EALPE','IFLD_EALA','IFLD_EALT','IFLD_EALS','IFLD_EALR','IFLD_ALRB','IFLD_ALRP','IFLD_ALRA','IFLD_ALR_NPCTL','IFLD_RISKV','IFLD_RISKS','IFLD_RISKR']  # add CFLD if available
demographics = ['population','AREA']
temporal = ['year']

# --------------------------
# 2. Reduce rainfall multicollinearity via PCA
# --------------------------
scaler = StandardScaler()
rain_scaled = scaler.fit_transform(df[rain_vars])
pca = PCA(n_components=2)
rain_pcs = pca.fit_transform(rain_scaled)
df['rain_PC1'] = rain_pcs[:,0]
df['rain_PC2'] = rain_pcs[:,1]

# --------------------------
# 3. Define features and target
# --------------------------
features_glm_gam = ['rain_PC1','rain_PC2'] + flood_vars + demographics + ['year']
features_lgb = rain_vars + flood_vars + demographics + ['year']
target = 'num_claims'

# --------------------------
# 4. Cross-validation setup
#    Use GroupKFold to avoid data leakage across counties
# --------------------------
n_splits = 5
groups = df['GEOID']
gkf = GroupKFold(n_splits=n_splits)

# Metrics storage
results = []

# --------------------------
# 5. Loop over CV folds
# --------------------------
for fold, (train_idx, test_idx) in enumerate(gkf.split(df, df[target], groups)):
    print(f"\n--- Fold {fold+1} ---")
    
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    
    # --------------------------
    # 5a. Negative Binomial GLM
    # --------------------------
    formula = "num_claims ~ rain_PC1 + rain_PC2 + IFLD_RISKS + IFLD_RISKR + population + C(year)"
    glm_nb = smf.glm(formula=formula, data=train,
                     family=sm.families.NegativeBinomial(),
                     offset=train['log_housing_units']).fit()
    preds_glm = glm_nb.predict(test, offset=test['log_housing_units'])
    
    # --------------------------
    # 5b. GAM with Poisson (approximate for overdispersion)
    # --------------------------
    X_gam = train[features_glm_gam].values
    y_gam = train[target].values
    gam = PoissonGAM(s(0) + s(1) + f(2) + f(3) + f(4) + f(5)).fit(X_gam, y_gam)
    X_test_gam = test[features_glm_gam].values
    preds_gam = gam.predict(X_test_gam)
    
    # --------------------------
    # 5c. LightGBM Poisson
    # --------------------------
    lgb_train = lgb.Dataset(train[features_lgb], label=train[target]/train['housing_units'])
    lgb_test = lgb.Dataset(test[features_lgb], label=test[target]/test['housing_units'], reference=lgb_train)
    
    params = {
        'objective':'poisson',
        'metric':'poisson',
        'learning_rate':0.05,
        'num_leaves':31,
        'min_data_in_leaf':20,
        'verbose':-1
    }
    
    lgb_model = lgb.train(params, lgb_train, num_boost_round=500)
    preds_lgb_rate = lgb_model.predict(test[features_lgb])
    preds_lgb = preds_lgb_rate * test['housing_units']  # convert rate back to counts
    
    # --------------------------
    # 6. Evaluate metrics
    # --------------------------
    for name, preds in [('GLM_NB', preds_glm), ('GAM', preds_gam), ('LightGBM', preds_lgb)]:
        rmse = np.sqrt(mean_squared_error(test[target], preds))
        mae = mean_absolute_error(test[target], preds)
        results.append({'fold':fold+1,'model':name,'rmse':rmse,'mae':mae})

# --------------------------
# 7. Summarize cross-validation results
# --------------------------
results_df = pd.DataFrame(results)
summary = results_df.groupby('model')[['rmse','mae']].mean()
print("\n=== CV Performance Summary ===")
print(summary)

# --------------------------
# 8. Sensitivity Analysis
#    Increase/decrease rainfall/flood by 10% and see effect on claims
# --------------------------
sensitivity_vars = ['rain_PC1','rain_PC2','IFLD_RISKS','IFLD_RISKR']
sensitivity_results = {}
for var in sensitivity_vars:
    df_sens = df.copy()
    df_sens[var] *= 1.1  # increase by 10%
    preds_sens = glm_nb.predict(df_sens, offset=df_sens['log_housing_units'])
    sensitivity_results[f'{var}_up10%'] = preds_sens.mean()
    
    df_sens[var] /= 1.21  # decrease by ~10% from original
    preds_sens = glm_nb.predict(df_sens, offset=df_sens['log_housing_units'])
    sensitivity_results[f'{var}_down10%'] = preds_sens.mean()

print("\n=== Sensitivity Analysis (mean predicted claims) ===")
for k,v in sensitivity_results.items():
    print(f"{k}: {v:.2f}")