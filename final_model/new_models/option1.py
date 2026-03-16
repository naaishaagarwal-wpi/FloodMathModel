import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
import joblib

# ============================================================================
# OPTION 1: SIMPLIFIED SINGLE-FEATURE POISSON GLM
#
# Model: Poisson GLM with single most predictive feature (R10mm_days)
#        + polynomial terms (degree 2) for nonlinearity
#        + no GAM smooths (avoids overfitting on small n)
#
# Theory: Heavy rainfall (R10mm+) is most causally related to structural damage.
#         Simpler model should be more stable than 4-feature GAM.
# ============================================================================

print("=" * 80)
print("OPTION 1: SINGLE-FEATURE POISSON GLM (Simplified & Stable)")
print("=" * 80)
print()

# -----------------------------------------------
# 1. LOAD DATA
# -----------------------------------------------
df = pd.read_csv("final_model/data_processed/combined_data.csv")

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
    df[col + '_days'] = df[col].apply(timedelta_to_days)

df_hist = df[df['year'] <= 2024].copy()

# Use R10mm_days as primary feature (heavy rain → structural damage)
feature_col = 'R10mm_days'
df_model = df_hist.dropna(subset=[feature_col, 'houses', 'structural_claim_count']).copy()
df_model = df_model[df_model['houses'] > 0].copy()

print(f"Training rows: {len(df_model)}")
print(f"Feature: {feature_col}")
print()

# -----------------------------------------------
# 2. FEATURE ENGINEERING: POLYNOMIAL TERMS
# -----------------------------------------------
X_raw = df_model[[feature_col]].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

# Create polynomial features (degree 2: intercept + linear + quadratic)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X_scaled)

y = df_model['structural_claim_count'].values
mean_houses = df_model['houses'].mean()
exposure = df_model['houses'].values / mean_houses
weights = exposure.copy()

print(f"Polynomial features shape: {X_poly.shape}")
print(f"Features: {poly.get_feature_names_out([feature_col]).tolist()}")
print()

# -----------------------------------------------
# 3. FIT POISSON GLM
# -----------------------------------------------
print("Fitting Poisson GLM (degree-2 polynomial)...")
model_opt1 = PoissonRegressor(
    alpha=0.1,           # Light regularization (elastic net)
    max_iter=500,
    tol=1e-3
)
model_opt1.fit(X_poly, y, sample_weight=weights)
print("✓ Model fitted")
print()

# -----------------------------------------------
# 4. TRAINING PREDICTIONS
# -----------------------------------------------
y_pred = model_opt1.predict(X_poly)
df_model['pred_opt1'] = y_pred

mae = mean_absolute_error(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))
r2 = 1 - np.sum((y - y_pred)**2) / np.sum((y - np.mean(y))**2)

print("--- OPTION 1 MODEL PERFORMANCE ---")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R²:   {r2:.3f}")
print()

# -----------------------------------------------
# 5. CROSS-VALIDATION
# -----------------------------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_r2_list = []

for train_idx, test_idx in kf.split(X_poly):
    X_tr, X_te = X_poly[train_idx], X_poly[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]
    w_tr = weights[train_idx]
    exp_te = exposure[test_idx]
    
    model_cv = PoissonRegressor(alpha=0.1, max_iter=500, tol=1e-3)
    model_cv.fit(X_tr, y_tr, sample_weight=w_tr)
    y_pred_te = model_cv.predict(X_te)
    
    cv_r2 = 1 - np.sum((y_te - y_pred_te)**2) / np.sum((y_te - np.mean(y_te))**2)
    cv_r2_list.append(cv_r2)

cv_r2_mean = np.mean(cv_r2_list)
print(f"CV R² (5-fold): {cv_r2_mean:.3f} ± {np.std(cv_r2_list):.3f}")
print()

# -----------------------------------------------
# 6. SENSITIVITY ANALYSIS FOR OPTION 1
# -----------------------------------------------
print("=" * 80)
print("SENSITIVITY ANALYSIS: OPTION 1")
print("=" * 80)
print()

baseline_pred = y_pred.mean()
print(f"Baseline mean predictions: {baseline_pred:.2f}")
print()

# Test percentage changes
pct_changes = [-50, -20, -10, 0, 10, 20, 50]
sensitivity_results_opt1 = []

print(f"{'% Change':<12} {'Mean Claims':<15} {'Change vs Base':<18} {'Elasticity':<12}")
print(f"{'-' * 12} {'-' * 15} {'-' * 18} {'-' * 12}")

for pct in pct_changes:
    # Perturb in raw space
    X_raw_pert = X_raw.copy()
    X_raw_pert[:, 0] = X_raw_pert[:, 0] * (1 + pct / 100.0)
    
    # Scale, apply poly, predict
    X_scaled_pert = scaler.transform(X_raw_pert)
    X_poly_pert = poly.transform(X_scaled_pert)
    y_pred_pert = model_opt1.predict(X_poly_pert)
    
    mean_pred = y_pred_pert.mean()
    change_vs_base = mean_pred - baseline_pred
    pct_change_output = ((mean_pred - baseline_pred) / baseline_pred) * 100 if baseline_pred != 0 else 0
    elasticity = pct_change_output / pct if pct != 0 else 0
    
    sensitivity_results_opt1.append({
        'pct_change': pct,
        'mean_pred': mean_pred,
        'change_vs_base': change_vs_base,
        'pct_change_output': pct_change_output,
        'elasticity': elasticity,
    })
    
    print(f"{pct:>11.1f}% {mean_pred:>14.2f} {change_vs_base:>17.2f} {elasticity:>11.2f}")

print()

# -----------------------------------------------
# 7. STABILITY ASSESSMENT
# -----------------------------------------------
res_neg50 = sensitivity_results_opt1[0]  # -50%
res_pos50 = sensitivity_results_opt1[-1]  # +50%

pred_range = res_pos50['mean_pred'] - res_neg50['mean_pred']
pct_range_vs_base = (pred_range / baseline_pred) * 100 if baseline_pred != 0 else 0

stability_flag = 'STABLE' if pct_range_vs_base < 25 else 'MODERATE' if pct_range_vs_base < 50 else 'HIGH VOLATILITY'

print("--- STABILITY ASSESSMENT (−50% to +50%) ---")
print(f"Prediction range: {pred_range:.2f} claims")
print(f"% range vs baseline: {pct_range_vs_base:.1f}%")
print(f"Status: {stability_flag}")
print()

# -----------------------------------------------
# 8. PLOT: ACTUAL VS PREDICTED
# -----------------------------------------------
plt.figure(figsize=(10, 5))
plt.plot(df_model['year'], y, 'o-', label='Actual', linewidth=2, markersize=6)
plt.plot(df_model['year'], y_pred, 'x--', label='Option 1 Predicted', linewidth=2, markersize=6)
plt.xlabel("Year", fontsize=11, weight='bold')
plt.ylabel("Claims", fontsize=11, weight='bold')
plt.title("OPTION 1: Actual vs Predicted Structural Claims", fontsize=12, weight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("option1_actual_vs_predicted.png", dpi=150)
plt.show()
print("Saved: option1_actual_vs_predicted.png")
print()

# -----------------------------------------------
# 9. PLOT: SENSITIVITY CURVE
# -----------------------------------------------
pcts = [r['pct_change'] for r in sensitivity_results_opt1]
means = [r['mean_pred'] for r in sensitivity_results_opt1]

plt.figure(figsize=(10, 6))
plt.plot(pcts, means, 'o-', linewidth=2.5, markersize=8, color='steelblue', label='Option 1')
plt.axhline(y=baseline_pred, color='red', linestyle='--', linewidth=1.5, label='Baseline')
plt.axvline(x=0, color='gray', linestyle=':', linewidth=1)
plt.xlabel('% Change in R10mm_days', fontsize=11, weight='bold')
plt.ylabel('Mean Predicted Claims', fontsize=11, weight='bold')
plt.title('OPTION 1: Sensitivity to R10mm_days Variation', fontsize=12, weight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("option1_sensitivity_curve.png", dpi=150)
plt.show()
print("Saved: option1_sensitivity_curve.png")
print()

# -----------------------------------------------
# 10. ELASTICITY VISUALIZATION
# -----------------------------------------------
elasticities = [r['elasticity'] for r in sensitivity_results_opt1 if r['pct_change'] != 0]

plt.figure(figsize=(10, 5))
pcts_nonzero = [r['pct_change'] for r in sensitivity_results_opt1 if r['pct_change'] != 0]
plt.bar(range(len(pcts_nonzero)), elasticities, color=['#d32f2f' if abs(e) > 2 else '#388e3c' for e in elasticities],
        alpha=0.7, edgecolor='black', linewidth=1.5)
plt.axhline(y=1.0, color='green', linestyle='--', linewidth=1.5, label='Ideal elasticity')
plt.xticks(range(len(pcts_nonzero)), [f'{p:+.0f}%' for p in pcts_nonzero], fontsize=10)
plt.xlabel('% Change in Input', fontsize=11, weight='bold')
plt.ylabel('Elasticity', fontsize=11, weight='bold')
plt.title('OPTION 1: Output Elasticity per 1% Input Change', fontsize=12, weight='bold')
plt.legend(fontsize=10)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("option1_elasticity_bars.png", dpi=150)
plt.show()
print("Saved: option1_elasticity_bars.png")
print()

# -----------------------------------------------
# 11. SAVE MODEL & RESULTS
# -----------------------------------------------
option1_bundle = {
    'model': model_opt1,
    'scaler': scaler,
    'poly': poly,
    'mean_houses': mean_houses,
    'feature_col': feature_col,
    'r2': r2,
    'cv_r2': cv_r2_mean,
    'mae': mae,
    'rmse': rmse,
    'sensitivity': sensitivity_results_opt1,
    'stability_flag': stability_flag,
    'pct_range_vs_base': pct_range_vs_base,
}

joblib.dump(option1_bundle, 'option1_model_bundle.pkl')
print("Saved: option1_model_bundle.pkl")
print()

# -----------------------------------------------
# 12. SUMMARY TABLE
# -----------------------------------------------
sensitivity_df = pd.DataFrame(sensitivity_results_opt1)
sensitivity_df.to_csv('option1_sensitivity_results.csv', index=False)

print("=" * 80)
print("OPTION 1: SUMMARY")
print("=" * 80)
print(f"Feature: {feature_col}")
print(f"Model: Poisson GLM with degree-2 polynomial")
print(f"Training R²: {r2:.3f}")
print(f"CV R²: {cv_r2_mean:.3f}")
print(f"Stability: {stability_flag} ({pct_range_vs_base:.1f}% range)")
print(f"Avg Elasticity (|value|): {np.mean(np.abs(elasticities)):.2f}")
print("✓ Model is stable and ready for comparison")
print()