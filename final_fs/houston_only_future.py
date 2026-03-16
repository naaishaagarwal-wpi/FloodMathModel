import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pygam import PoissonGAM, s
import joblib
import os
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error

# -------------------------------
# 0. Create results folder
# -------------------------------
results_dir = "final_model/results_future_claims7"
os.makedirs(results_dir, exist_ok=True)

# -------------------------------
# 1. Load full dataset (historical + future)
# -------------------------------
future_df = pd.read_csv("final_model/data_processed/harris_county_combined_1978_2060_v2.csv")

# -------------------------------
# 2. Convert rainfall timedelta strings to numeric days (all rows upfront)
# -------------------------------
def timedelta_to_days(td_str):
    if pd.isna(td_str):
        return np.nan
    parts = td_str.split()
    days = float(parts[0])
    if len(parts) > 1:
        time_part = parts[1]
        if ':' in time_part:
            h, m, s_val = map(float, time_part.split(":"))
            days += h/24 + m/1440 + s_val/86400
    return days

rainfall_cols = ['R1mm', 'R10mm', 'R20mm', 'R95pDAYS']
for col in rainfall_cols:
    future_df[col + '_days'] = future_df[col].apply(timedelta_to_days)

# -------------------------------
# 3. Load model bundle
# -------------------------------
bundle       = joblib.load("final_model/gam_claims_model.pkl")
gam          = bundle['gam']
scaler       = bundle['scaler']
mean_houses  = bundle['mean_houses']
rate_cap     = bundle['rate_cap']
feature_cols = bundle['feature_cols']
print("Loaded existing GAM model.")
print(f"Feature columns: {feature_cols}")
print(f"mean_houses (training): {mean_houses:.0f}")
print(f"rate_cap: {rate_cap:.6f} claims/house")
print()

# -------------------------------
# 4. Evaluate GAM on historical data
# -------------------------------
df_hist_eval = future_df[future_df['year'] <= 2024].copy()
df_hist_eval = df_hist_eval.dropna(subset=feature_cols + ['houses', 'structural_claim_count'])
df_hist_eval = df_hist_eval[df_hist_eval['houses'] > 0]

X_hist_scaled = scaler.transform(df_hist_eval[feature_cols].values)
exp_hist      = df_hist_eval['houses'].values / mean_houses

y_hist_actual = df_hist_eval['structural_claim_count'].values
y_hist_pred   = gam.predict(X_hist_scaled, exposure=exp_hist)

mae  = mean_absolute_error(y_hist_actual, y_hist_pred)
rmse = np.sqrt(mean_squared_error(y_hist_actual, y_hist_pred))
r2   = 1 - np.sum((y_hist_actual - y_hist_pred)**2) / np.sum((y_hist_actual - np.mean(y_hist_actual))**2)

metrics_path = os.path.join(results_dir, "metrics.txt")
with open(metrics_path, "w") as f:
    f.write("--- GAM Evaluation Metrics (Historical 1978-2024) ---\n")
    f.write(f"MAE:  {mae:.2f}\n")
    f.write(f"RMSE: {rmse:.2f}\n")
    f.write(f"R²:   {r2:.3f}\n")
print(f"MAE: {mae:.2f}  |  RMSE: {rmse:.2f}  |  R²: {r2:.3f}")
print()

# -------------------------------
# 5. Predict future claims (2025–2060)
#    NOTE: NO /1000 adjustment — v2 CSV already has correct house counts
# -------------------------------
future_predict_df = future_df[future_df['year'] >= 2025].copy()
future_predict_df = future_predict_df.dropna(subset=feature_cols + ['houses'])

# Verify houses are in the right range before predicting
print(f"Future houses range: {future_predict_df['houses'].min():.0f} – {future_predict_df['houses'].max():.0f}")
print(f"Training mean_houses: {mean_houses:.0f}  (future should be similar scale)")
print()

X_future_scaled = scaler.transform(future_predict_df[feature_cols].values)
exp_future      = future_predict_df['houses'].values / mean_houses

preds_raw     = gam.predict(X_future_scaled, exposure=exp_future)
preds_clipped = np.minimum(preds_raw, rate_cap * future_predict_df['houses'].values)
future_predict_df['structural_claim_count'] = preds_clipped.round().astype(int)

clipped_mask = preds_raw != preds_clipped
if clipped_mask.any():
    print("Clipped years (spline blowup caught):")
    for i, (raw, row) in enumerate(zip(preds_raw[clipped_mask], future_predict_df[clipped_mask].itertuples())):
        print(f"  {int(row.year)}: raw={raw:.0f} → clipped={row.structural_claim_count}")
else:
    print("No future predictions clipped — model well-behaved.")
print()

# Write back using .values to avoid index misalignment
future_df         = future_df.reset_index(drop=True)
future_predict_df = future_predict_df.reset_index(drop=True)
future_df.loc[future_df['year'] >= 2025, 'structural_claim_count'] = \
    future_predict_df['structural_claim_count'].values

nan_count = future_df[future_df['year'] >= 2025]['structural_claim_count'].isna().sum()
print(f"NaN predictions in future rows: {nan_count}  (should be 0)")
print()

# -------------------------------
# 6. Plot actual vs predicted (historical)
# -------------------------------
plt.figure(figsize=(12, 6))
plt.plot(df_hist_eval['year'], y_hist_actual, 'o-', label='Actual Historical Claims')
plt.plot(df_hist_eval['year'], y_hist_pred,   'x--', label='GAM Predicted Historical Claims')
plt.xlabel("Year")
plt.ylabel("Structural Claim Count")
plt.title("Historical Claims: Actual vs GAM Predicted (1978–2024)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "historical_claims_vs_pred.png"), dpi=150)
plt.close()

# -------------------------------
# 7. Plot future predicted claims (standalone — own y-axis scale)
# -------------------------------
plt.figure(figsize=(12, 6))
plt.plot(future_predict_df['year'], future_predict_df['structural_claim_count'],
         'o-', color='orange', label='Predicted Future Claims')
plt.xlabel("Year")
plt.ylabel("Predicted Structural Claim Count")
plt.title("Predicted Structural Claims: 2025–2060")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "future_claims_predicted.png"), dpi=150)
plt.close()

# -------------------------------
# 8. Full timeline — TWO SUBPLOTS to handle scale difference
#    Historical spikes (up to 25,000) would crush future predictions
#    (~hundreds to low thousands) on a shared axis
# -------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=False)

# Top: historical
ax1.plot(df_hist_eval['year'], y_hist_actual, 'o-', label='Historical Actual')
ax1.plot(df_hist_eval['year'], y_hist_pred,   'x--', label='Historical Predicted', alpha=0.7)
ax1.set_ylabel("Structural Claim Count")
ax1.set_title("Historical Claims: Actual vs Predicted (1978–2024)")
ax1.legend()
ax1.grid(True)

# Bottom: future
ax2.plot(future_predict_df['year'], future_predict_df['structural_claim_count'],
         's-', color='orange', label='Future Predicted')
ax2.set_ylabel("Structural Claim Count")
ax2.set_xlabel("Year")
ax2.set_title("Future Predicted Claims (2025–2060)")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(results_dir, "full_timeline.png"), dpi=150)
plt.close()
print("Saved full timeline (2-panel) plot.")

# -------------------------------
# 9. Save complete dataset
# -------------------------------
future_csv_path = os.path.join(results_dir, "harris_county_combined_1978_2060_with_predicted_claims.csv")
future_df.to_csv(future_csv_path, index=False)
print(f"Saved complete dataset to {future_csv_path}")

check = pd.read_csv(future_csv_path)
print("\nFuture predictions in saved CSV:")
print(check[check['year'] >= 2025][['year', 'structural_claim_count', 'houses']].to_string(index=False))

# -------------------------------
# 8b. Additional plot — one complete continuous timeline (1978–2060)
#     All series on a single axis so the full story is visible together.
#     A vertical line marks the train/future boundary.
# -------------------------------
fig, ax = plt.subplots(figsize=(18, 6))

ax.plot(df_hist_eval['year'], y_hist_actual,
        'o-', color='steelblue', label='Historical Actual')
ax.plot(df_hist_eval['year'], y_hist_pred,
        'x--', color='cornflowerblue', alpha=0.7, label='Historical Predicted')
ax.plot(future_predict_df['year'], future_predict_df['structural_claim_count'],
        's-', color='orange', label='Future Predicted')
ax.axvline(x=2024.5, color='gray', linestyle=':', linewidth=1.5, label='Train / Future split')

ax.set_xlabel("Year")
ax.set_ylabel("Structural Claim Count")
ax.set_title("Full Timeline: Harris County Structural Claims (1978–2060)")
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "full_timeline_complete.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved complete single-axis timeline plot.")

# -------------------------------
# 10. Sensitivity Analysis for GAM predictions
# -------------------------------

SENS_DIR = "final_fs/sensitivity_analysis_houston_only_model"
os.makedirs(SENS_DIR, exist_ok=True)

# Baseline
baseline_claims = future_predict_df['structural_claim_count'].values
baseline_mean = baseline_claims.mean()
baseline_total = baseline_claims.sum()
baseline_peak = baseline_claims.max()

rain_multipliers = [0.9, 1.1]     # ±10%
housing_multipliers = [0.9, 1.1]  # ±10%

sensitivity_results = []
yearly_results = []

def run_gam_scenario(df_mod, rain_multiplier=None, housing_multiplier=None, rain_col=None):
    df_temp = df_mod.copy()
    
    # Apply rainfall shock
    if rain_multiplier is not None and rain_col is not None:
        df_temp[rain_col] *= rain_multiplier
    
    X_scaled = scaler.transform(df_temp[feature_cols].values)
    exp = df_temp['houses'].values / mean_houses
    
    # Apply housing shock
    if housing_multiplier is not None:
        exp = (df_temp['houses'].values * housing_multiplier) / mean_houses
    
    preds = gam.predict(X_scaled, exposure=exp)
    
    # Clip to rate cap
    preds = np.minimum(preds, rate_cap * df_temp['houses'].values)
    
    return preds

# --- Rainfall feature sensitivity ---
for feature in feature_cols:
    for m in rain_multipliers:
        preds = run_gam_scenario(future_predict_df, rain_multiplier=m, rain_col=feature)
        
        mean_pred = preds.mean()
        total_pred = preds.sum()
        peak_pred = preds.max()
        
        sensitivity_results.append({
            "scenario": f"{feature}_{int((m-1)*100)}pct",
            "type": "rainfall",
            "feature": feature,
            "multiplier": m,
            "mean_claims": mean_pred,
            "total_claims": total_pred,
            "peak_claims": peak_pred,
            "pct_change_mean": 100*(mean_pred-baseline_mean)/baseline_mean,
            "pct_change_total": 100*(total_pred-baseline_total)/baseline_total
        })
        
        # Save yearly predictions
        for yr, val in zip(future_predict_df['year'], preds):
            yearly_results.append({
                "year": yr,
                "scenario": f"{feature}_{int((m-1)*100)}pct",
                "predicted_claims": val
            })

# --- Housing sensitivity ---
for m in housing_multipliers:
    preds = run_gam_scenario(future_predict_df, housing_multiplier=m)
    
    mean_pred = preds.mean()
    total_pred = preds.sum()
    peak_pred = preds.max()
    
    sensitivity_results.append({
        "scenario": f"housing_{int((m-1)*100)}pct",
        "type": "housing",
        "feature": "houses",
        "multiplier": m,
        "mean_claims": mean_pred,
        "total_claims": total_pred,
        "peak_claims": peak_pred,
        "pct_change_mean": 100*(mean_pred-baseline_mean)/baseline_mean,
        "pct_change_total": 100*(total_pred-baseline_total)/baseline_total
    })
    
    # Yearly predictions
    for yr, val in zip(future_predict_df['year'], preds):
        yearly_results.append({
            "year": yr,
            "scenario": f"housing_{int((m-1)*100)}pct",
            "predicted_claims": val
        })

# Save results
sensitivity_df = pd.DataFrame(sensitivity_results)
yearly_df = pd.DataFrame(yearly_results)

sensitivity_df.to_csv(os.path.join(SENS_DIR, "sensitivity_summary_metrics.csv"), index=False)
yearly_df.to_csv(os.path.join(SENS_DIR, "sensitivity_yearly_predictions.csv"), index=False)

print("Sensitivity analysis saved:")
print(f"  Metrics: {os.path.join(SENS_DIR, 'sensitivity_summary_metrics.csv')}")
print(f"  Yearly predictions: {os.path.join(SENS_DIR, 'sensitivity_yearly_predictions.csv')}")

# -------------------------------
# 11. Visualizations
# -------------------------------

# Percent change mean
plt.figure(figsize=(8,6))
sns.barplot(data=sensitivity_df, x="pct_change_mean", y="scenario")
plt.axvline(0, color="black")
plt.title("Sensitivity of Mean Predicted Claims (±10%)")
plt.xlabel("Percent Change vs Baseline")
plt.tight_layout()
plt.savefig(os.path.join(SENS_DIR, "sensitivity_percent_change_mean.png"), dpi=300)
plt.close()

# Percent change total
plt.figure(figsize=(8,6))
sns.barplot(data=sensitivity_df, x="pct_change_total", y="scenario")
plt.axvline(0, color="black")
plt.title("Sensitivity of Total Future Claims")
plt.xlabel("Percent Change vs Baseline")
plt.tight_layout()
plt.savefig(os.path.join(SENS_DIR, "sensitivity_percent_change_total.png"), dpi=300)
plt.close()

# Yearly comparison vs baseline
plt.figure(figsize=(12,6))
plt.plot(future_predict_df['year'], baseline_claims, label="Baseline", linewidth=3)

for scenario in yearly_df['scenario'].unique():
    df_s = yearly_df[yearly_df['scenario']==scenario]
    plt.plot(df_s['year'], df_s['predicted_claims'], linestyle="--", alpha=0.6)

plt.legend(bbox_to_anchor=(1.05, 1))
plt.xlabel("Year")
plt.ylabel("Predicted Claims")
plt.title("Future Claims Under Sensitivity Scenarios")
plt.tight_layout()
plt.savefig(os.path.join(SENS_DIR, "scenario_comparison_timeseries.png"), dpi=300)
plt.close()

print("Sensitivity visualizations saved successfully.")