import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP
from pygam import PoissonGAM, s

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
# 3. Prepare offset
# -------------------------------
df['log_houses'] = np.log(df['houses'])

# -------------------------------
# 4. Define formula
# -------------------------------
formula = "structural_claim_count ~ R1mm_days + R10mm_days + R20mm_days + R95pDAYS_days"

# -------------------------------
# 5. Fit Poisson Model
# -------------------------------
poisson_model = smf.glm(
    formula=formula,
    data=df,
    family=sm.families.Poisson(),
    offset=df['log_houses']
).fit()

# -------------------------------
# 6. Fit Negative Binomial Model
# -------------------------------
nb_model = smf.glm(
    formula=formula,
    data=df,
    family=sm.families.NegativeBinomial(),
    offset=df['log_houses']
).fit()

# -------------------------------
# 7. Fit Zero-Inflated Negative Binomial
# -------------------------------
# Requires statsmodels discrete models
zinb_model = ZeroInflatedNegativeBinomialP(
    endog=df['structural_claim_count'],
    exog=sm.add_constant(df[['R1mm_days','R10mm_days','R20mm_days','R95pDAYS_days']]),
    exog_infl=sm.add_constant(df[['R1mm_days','R10mm_days','R20mm_days','R95pDAYS_days']]),
    offset=df['log_houses'],
    inflation='logit'
).fit(method='bfgs', maxiter=100, disp=0)

# -------------------------------
# 8. Fit GAM (Negative Binomial approximation using Poisson with log link)
# -------------------------------
X_gam = df[['R1mm_days','R10mm_days','R20mm_days','R95pDAYS_days']].values
y_gam = df['structural_claim_count'].values
gam = PoissonGAM(s(0) + s(1) + s(2) + s(3)).fit(X_gam, y_gam, weights=df['houses'])

# -------------------------------
# 9. Evaluate models
# -------------------------------
from sklearn.metrics import mean_absolute_error, mean_squared_error

def evaluate_model(model_name, actual, predicted, model_obj=None):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    print(f"--- {model_name} ---")
    print(f"MAE: {mae:.2f}, RMSE: {rmse:.2f}")
    if model_obj is not None:
        # pseudo-R^2
        null_deviance = model_obj.null_deviance if hasattr(model_obj, 'null_deviance') else np.nan
        resid_deviance = model_obj.deviance if hasattr(model_obj, 'deviance') else np.nan
        pseudo_r2 = 1 - resid_deviance / null_deviance if not np.isnan(null_deviance) else np.nan
        dispersion = sum(model_obj.resid_pearson**2)/model_obj.df_resid if hasattr(model_obj, 'resid_pearson') else np.nan
        aic = model_obj.aic if hasattr(model_obj, 'aic') else np.nan
        bic = model_obj.bic if hasattr(model_obj, 'bic') else np.nan
        print(f"Pseudo-R²: {pseudo_r2:.3f}, Dispersion: {dispersion:.3f}, AIC: {aic:.1f}, BIC: {bic:.1f}")

# Predictions
df['pred_poisson'] = poisson_model.predict(df, offset=df['log_houses'])
df['pred_nb'] = nb_model.predict(df, offset=df['log_houses'])
exog_pred = sm.add_constant(df[['R1mm_days','R10mm_days','R20mm_days','R95pDAYS_days']])
df['pred_zinb'] = zinb_model.predict(exog=exog_pred, offset=df['log_houses'])
df['pred_gam'] = gam.predict(X_gam)

# Evaluate
evaluate_model("Poisson", df['structural_claim_count'], df['pred_poisson'], poisson_model)
evaluate_model("Negative Binomial", df['structural_claim_count'], df['pred_nb'], nb_model)
evaluate_model("Zero-Inflated NB", df['structural_claim_count'], df['pred_zinb'], zinb_model)
evaluate_model("GAM (Poisson)", df['structural_claim_count'], df['pred_gam'])

# -------------------------------
# 10. Plot Actual vs Predicted for each model
# -------------------------------
plt.figure(figsize=(12,6))
plt.plot(df['year'], df['structural_claim_count'], 'o-', label='Actual')
plt.plot(df['year'], df['pred_poisson'], 'x-', label='Poisson')
plt.plot(df['year'], df['pred_nb'], 's-', label='NB')
plt.plot(df['year'], df['pred_zinb'], 'd-', label='ZINB')
plt.plot(df['year'], df['pred_gam'], '*-', label='GAM')
plt.xlabel("Year")
plt.ylabel("Claims")
plt.title("Actual vs Predicted Claims by Model")
plt.legend()
plt.grid(True)
plt.show()

# -------------------------------
# 11. Save dataset with predictions
# -------------------------------
df.to_csv("combined_data_models_comparison.csv", index=False)
print("Saved dataset with predictions from all models as 'combined_data_models_comparison.csv'")