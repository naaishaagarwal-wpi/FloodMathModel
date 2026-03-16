import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import joblib
from itertools import combinations

# ============================================================================
# SENSITIVITY ANALYSIS FOR POISSON GAM CLAIMS MODEL
# 
# This script performs comprehensive sensitivity analysis on the fitted GAM:
# - One-way sensitivity (vary each input by ±10%, ±20%, ±50%)
# - Tornado diagram (ranking of input impact)
# - Two-way sensitivity (interaction effects)
# - Elasticity metrics
# - Stability assessment
# ============================================================================

# -----------------------------------------------
# 1. LOAD MODEL BUNDLE & DATA
# -----------------------------------------------
print("=" * 70)
print("SENSITIVITY ANALYSIS: POISSON GAM CLAIMS MODEL")
print("=" * 70)
print()

# Load trained model
bundle = joblib.load('final_model/gam_claims_model.pkl')
gam = bundle['gam']
scaler = bundle['scaler']
mean_houses = bundle['mean_houses']
rate_cap = bundle['rate_cap']
feature_cols = bundle['feature_cols']

# Reload historical data for baseline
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
df_analysis = df_hist.dropna(subset=feature_cols + ['houses']).copy()
df_analysis = df_analysis[df_analysis['houses'] > 0].copy()

X_raw_all = df_analysis[feature_cols].values
X_scaled_all = scaler.transform(X_raw_all)
exposure_all = df_analysis['houses'].values / mean_houses

print(f"Data points: {len(df_analysis)}")
print(f"Feature columns: {feature_cols}")
print()

# -----------------------------------------------
# 2. BASELINE PREDICTIONS
# -----------------------------------------------
baseline_pred = gam.predict(X_scaled_all, exposure=exposure_all)
baseline_mean = baseline_pred.mean()

print("BASELINE STATISTICS")
print(f"  Mean predicted claims: {baseline_mean:.2f}")
print(f"  Min predicted claims:  {baseline_pred.min():.2f}")
print(f"  Max predicted claims:  {baseline_pred.max():.2f}")
print(f"  Std dev:               {baseline_pred.std():.2f}")
print()

# -----------------------------------------------
# 3. ONE-WAY SENSITIVITY ANALYSIS
# -----------------------------------------------
print("=" * 70)
print("ONE-WAY SENSITIVITY ANALYSIS")
print("=" * 70)
print()

# Define sensitivity ranges (percentage changes from baseline)
sensitivity_ranges = {
    'Conservative': [-50, -20, -10],      # downside scenarios
    'Base Case':    [0],                  # baseline
    'Stress':       [10, 20, 50],         # upside scenarios
}

# Flatten for analysis
pct_changes = sorted(set(
    [val for scenario_list in sensitivity_ranges.values() 
     for val in scenario_list]
))

print(f"Testing percentage changes: {pct_changes}")
print()

# Dictionary to store one-way results
one_way_results = {col: [] for col in feature_cols}

for col_idx, col_name in enumerate(feature_cols):
    print(f"Sensitivity: {col_name}")
    print(f"  {'% Change':<12} {'Mean Claims':<15} {'Change vs Base':<18} {'Elasticity':<12}")
    print(f"  {'-' * 12} {'-' * 15} {'-' * 18} {'-' * 12}")
    
    for pct in pct_changes:
        # Create perturbed input: scale by (1 + pct/100)
        X_perturbed = X_scaled_all.copy()
        raw_change = 1 + pct / 100.0
        
        # Reverse-transform to raw space, apply change, re-transform
        X_raw_col = scaler.inverse_transform(X_scaled_all)
        X_raw_col[:, col_idx] = X_raw_col[:, col_idx] * raw_change
        X_perturbed = scaler.transform(X_raw_col)
        
        # Predict with perturbed inputs
        pred_perturbed = gam.predict(X_perturbed, exposure=exposure_all)
        mean_pred = pred_perturbed.mean()
        
        # Calculate elasticity: (% change in output) / (% change in input)
        pct_change_output = ((mean_pred - baseline_mean) / baseline_mean) * 100 if baseline_mean != 0 else 0
        elasticity = pct_change_output / pct if pct != 0 else 0
        
        # Store result
        one_way_results[col_name].append({
            'pct_change': pct,
            'mean_pred': mean_pred,
            'change_vs_base': mean_pred - baseline_mean,
            'pct_change_output': pct_change_output,
            'elasticity': elasticity,
        })
        
        print(f"  {pct:>11.1f}% {mean_pred:>14.2f} {mean_pred - baseline_mean:>17.2f} {elasticity:>11.2f}")
    
    print()

# -----------------------------------------------
# 4. TORNADO DIAGRAM DATA (±10% and ±20%)
# -----------------------------------------------
print("=" * 70)
print("TORNADO DIAGRAM: INPUT IMPACT RANKING")
print("=" * 70)
print()

tornado_data = []
for col_name in feature_cols:
    results = one_way_results[col_name]
    
    # Find impact at ±10%
    res_pos10 = next((r for r in results if r['pct_change'] == 10), None)
    res_neg10 = next((r for r in results if r['pct_change'] == -10), None)
    
    if res_pos10 and res_neg10:
        impact_10 = abs(res_pos10['change_vs_base'] - res_neg10['change_vs_base']) / 2
    else:
        impact_10 = 0
    
    # Find impact at ±20%
    res_pos20 = next((r for r in results if r['pct_change'] == 20), None)
    res_neg20 = next((r for r in results if r['pct_change'] == -20), None)
    
    if res_pos20 and res_neg20:
        impact_20 = abs(res_pos20['change_vs_base'] - res_neg20['change_vs_base']) / 2
    else:
        impact_20 = 0
    
    # Average elasticity
    elasticities = [r['elasticity'] for r in results if r['pct_change'] != 0]
    avg_elasticity = np.mean(np.abs(elasticities)) if elasticities else 0
    
    tornado_data.append({
        'Input': col_name,
        'Impact_±10%': impact_10,
        'Impact_±20%': impact_20,
        'Avg_Elasticity': avg_elasticity,
    })

tornado_df = pd.DataFrame(tornado_data).sort_values('Impact_±10%', ascending=True)

print("Impact Rankings (±10% change in input):")
print(tornado_df[['Input', 'Impact_±10%', 'Avg_Elasticity']].to_string(index=False))
print()

# -----------------------------------------------
# 5. TORNADO DIAGRAM VISUALIZATION
# -----------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6))

inputs = tornado_df['Input'].values
impacts = tornado_df['Impact_±10%'].values

colors = ['#d62728' if i > 0 else '#1f77b4' for i in impacts]
y_pos = np.arange(len(inputs))

ax.barh(y_pos, impacts, color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
ax.set_yticks(y_pos)
ax.set_yticklabels(inputs, fontsize=11, weight='bold')
ax.set_xlabel('Change in Mean Predicted Claims (±10% input variation)', fontsize=11, weight='bold')
ax.set_title('Tornado Diagram: Input Sensitivity Ranking', fontsize=13, weight='bold')
ax.axvline(x=0, color='black', linewidth=0.8)
ax.grid(axis='x', alpha=0.3)

for i, (inp, impact) in enumerate(zip(inputs, impacts)):
    ax.text(impact + 0.02, i, f'{impact:.2f}', va='center', fontsize=10, weight='bold')

plt.tight_layout()
plt.savefig('gam_tornado_diagram.png', dpi=150)
print("Saved: gam_tornado_diagram.png")
plt.show()
print()

# -----------------------------------------------
# 6. ONE-WAY SENSITIVITY CURVES
# -----------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for ax_idx, (col_name, results) in enumerate(one_way_results.items()):
    results_sorted = sorted(results, key=lambda x: x['pct_change'])
    
    pcts = [r['pct_change'] for r in results_sorted]
    means = [r['mean_pred'] for r in results_sorted]
    
    axes[ax_idx].plot(pcts, means, 'o-', linewidth=2.5, markersize=8, color='steelblue')
    axes[ax_idx].axhline(y=baseline_mean, color='red', linestyle='--', linewidth=1.5, label='Baseline')
    axes[ax_idx].axvline(x=0, color='gray', linestyle=':', linewidth=1)
    axes[ax_idx].set_xlabel('% Change in Input', fontsize=11, weight='bold')
    axes[ax_idx].set_ylabel('Mean Predicted Claims', fontsize=11, weight='bold')
    axes[ax_idx].set_title(f'Sensitivity: {col_name}', fontsize=12, weight='bold')
    axes[ax_idx].grid(True, alpha=0.3)
    axes[ax_idx].legend()

plt.tight_layout()
plt.savefig('gam_one_way_sensitivity.png', dpi=150)
print("Saved: gam_one_way_sensitivity.png")
plt.show()
print()

# -----------------------------------------------
# 7. ELASTICITY HEATMAP
# -----------------------------------------------
elasticity_matrix = np.zeros((len(feature_cols), len(pct_changes)))

for i, col_name in enumerate(feature_cols):
    results = one_way_results[col_name]
    for j, pct in enumerate(pct_changes):
        result = next((r for r in results if r['pct_change'] == pct), None)
        if result:
            elasticity_matrix[i, j] = result['elasticity']

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(elasticity_matrix, 
            annot=True, 
            fmt='.2f', 
            cmap='RdYlGn_r',
            xticklabels=[f'{p:+.0f}%' for p in pct_changes],
            yticklabels=feature_cols,
            cbar_kws={'label': 'Elasticity'},
            ax=ax,
            center=0)
ax.set_title('Elasticity Heatmap: Output Sensitivity per 1% Input Change', fontsize=12, weight='bold')
ax.set_xlabel('Percentage Change in Input', fontsize=11, weight='bold')
ax.set_ylabel('Rainfall Features', fontsize=11, weight='bold')
plt.tight_layout()
plt.savefig('gam_elasticity_heatmap.png', dpi=150)
print("Saved: gam_elasticity_heatmap.png")
plt.show()
print()

# -----------------------------------------------
# 8. TWO-WAY SENSITIVITY ANALYSIS
# -----------------------------------------------
print("=" * 70)
print("TWO-WAY SENSITIVITY ANALYSIS (Selected Pairs)")
print("=" * 70)
print()

# Select most impactful features for two-way analysis
top_2_features = tornado_df.head(2)['Input'].values.tolist()
print(f"Analyzing interaction between: {top_2_features}")
print()

# Two-way grid: vary top 2 features simultaneously
sensitivity_grid = [-20, -10, 0, 10, 20]

two_way_results = {}
for col1_name in top_2_features:
    col1_idx = feature_cols.index(col1_name)
    
    two_way_results[col1_name] = {}
    
    for col2_name in top_2_features:
        if col1_name == col2_name:
            continue
        
        col2_idx = feature_cols.index(col2_name)
        two_way_grid = np.zeros((len(sensitivity_grid), len(sensitivity_grid)))
        
        for i, pct1 in enumerate(sensitivity_grid):
            for j, pct2 in enumerate(sensitivity_grid):
                X_perturbed = X_scaled_all.copy()
                
                X_raw_col = scaler.inverse_transform(X_scaled_all)
                X_raw_col[:, col1_idx] = X_raw_col[:, col1_idx] * (1 + pct1 / 100.0)
                X_raw_col[:, col2_idx] = X_raw_col[:, col2_idx] * (1 + pct2 / 100.0)
                X_perturbed = scaler.transform(X_raw_col)
                
                pred_perturbed = gam.predict(X_perturbed, exposure=exposure_all)
                two_way_grid[i, j] = pred_perturbed.mean()
        
        two_way_results[col1_name][col2_name] = two_way_grid

# Visualize two-way sensitivity
fig, axes = plt.subplots(1, 1, figsize=(10, 8))

col1, col2 = top_2_features
two_way_grid = two_way_results[col1][col2]

im = axes.imshow(two_way_grid, cmap='RdYlGn', aspect='auto', origin='lower')
axes.set_xticks(range(len(sensitivity_grid)))
axes.set_yticks(range(len(sensitivity_grid)))
axes.set_xticklabels([f'{p:+.0f}%' for p in sensitivity_grid])
axes.set_yticklabels([f'{p:+.0f}%' for p in sensitivity_grid])
axes.set_xlabel(f'{col2} (% change)', fontsize=11, weight='bold')
axes.set_ylabel(f'{col1} (% change)', fontsize=11, weight='bold')
axes.set_title(f'Two-Way Sensitivity: {col1} vs {col2}\n(Color = Mean Predicted Claims)', 
               fontsize=12, weight='bold')

# Add values to cells
for i in range(len(sensitivity_grid)):
    for j in range(len(sensitivity_grid)):
        text = axes.text(j, i, f'{two_way_grid[i, j]:.1f}',
                        ha="center", va="center", color="black", fontsize=9, weight='bold')

cbar = plt.colorbar(im, ax=axes)
cbar.set_label('Mean Predicted Claims', fontsize=10, weight='bold')
plt.tight_layout()
plt.savefig('gam_two_way_sensitivity.png', dpi=150)
print("Saved: gam_two_way_sensitivity.png")
plt.show()
print()

# -----------------------------------------------
# 9. STABILITY ASSESSMENT
# -----------------------------------------------
print("=" * 70)
print("STABILITY ASSESSMENT")
print("=" * 70)
print()

stability_report = []
for col_name in feature_cols:
    results = one_way_results[col_name]
    
    # Get predictions at extremes
    res_neg50 = next((r for r in results if r['pct_change'] == -50), None)
    res_pos50 = next((r for r in results if r['pct_change'] == 50), None)
    
    if res_neg50 and res_pos50:
        range_of_preds = res_pos50['mean_pred'] - res_neg50['mean_pred']
        pct_range = (range_of_preds / baseline_mean) * 100 if baseline_mean != 0 else 0
        
        stability_report.append({
            'Feature': col_name,
            'Prediction_Range': range_of_preds,
            'Pct_Range_vs_Baseline': pct_range,
            'Stability_Flag': 'HIGH VOLATILITY' if pct_range > 50 else 'MODERATE' if pct_range > 25 else 'STABLE',
        })

stability_df = pd.DataFrame(stability_report).sort_values('Pct_Range_vs_Baseline', ascending=False)

print("Model Stability (from -50% to +50% input variation):")
print(stability_df.to_string(index=False))
print()

# -----------------------------------------------
# 10. SUMMARY TABLE
# -----------------------------------------------
print("=" * 70)
print("SUMMARY: KEY SENSITIVITY METRICS")
print("=" * 70)
print()

summary_data = []
for col_name in feature_cols:
    results = one_way_results[col_name]
    elasticities = [r['elasticity'] for r in results if r['pct_change'] != 0]
    
    summary_data.append({
        'Input': col_name,
        'Avg_Elasticity': np.mean(np.abs(elasticities)),
        'Max_Elasticity': np.max(np.abs(elasticities)),
        'Impact_±10%': next((r['change_vs_base'] for r in results if r['pct_change'] == 10), 0),
        'Impact_±20%': next((r['change_vs_base'] for r in results if r['pct_change'] == 20), 0),
    })

summary_df = pd.DataFrame(summary_data).sort_values('Avg_Elasticity', ascending=False)
print(summary_df.to_string(index=False))
print()

# -----------------------------------------------
# 11. SAVE RESULTS TO CSV
# -----------------------------------------------
summary_df.to_csv('gam_sensitivity_summary.csv', index=False)
tornado_df.to_csv('gam_tornado_data.csv', index=False)
stability_df.to_csv('gam_stability_assessment.csv', index=False)

print("=" * 70)
print("Saved outputs:")
print("  - gam_tornado_diagram.png")
print("  - gam_one_way_sensitivity.png")
print("  - gam_elasticity_heatmap.png")
print("  - gam_two_way_sensitivity.png")
print("  - gam_sensitivity_summary.csv")
print("  - gam_tornado_data.csv")
print("  - gam_stability_assessment.csv")
print("=" * 70)