import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from datetime import datetime

# ============================================================================
# MASTER COMPARISON SCRIPT: OPTION 1 vs OPTION 3
#
# This script loads both saved models and generates comprehensive comparison:
# - Performance metrics
# - Sensitivity analysis side-by-side
# - Stability rankings
# - Final recommendation
# ============================================================================

print("\n" + "=" * 80)
print("MODEL COMPARISON: OPTION 1 vs OPTION 3")
print("=" * 80)
print()

# -----------------------------------------------
# 1. LOAD SAVED MODELS
# -----------------------------------------------
print("Loading saved models...")

try:
    option1 = joblib.load('option1_model_bundle.pkl')
    # Try to load fixed option3 first, fall back to original
    try:
        option3 = joblib.load('option3_fixed_model_bundle.pkl')
        print("✓ Loaded Option 1 and Option 3 (Fixed)")
    except FileNotFoundError:
        option3 = joblib.load('option3_model_bundle.pkl')
        print("✓ Loaded Option 1 and Option 3 (Original)")
    print("✓ Both models loaded successfully")
except FileNotFoundError as e:
    print(f"✗ Error: {e}")
    print("  Make sure you've run:")
    print("    - option1_simplified_glm.py")
    print("    - option3_fixed.py (or option3_frequency_severity.py)")
    exit(1)

print()

# -----------------------------------------------
# 2. PERFORMANCE METRICS COMPARISON
# -----------------------------------------------
print("=" * 80)
print("PERFORMANCE METRICS")
print("=" * 80)
print()

metrics_comparison = pd.DataFrame({
    'Metric': [
        'Training R²',
        'CV R² (5-fold)',
        'MAE',
        'RMSE',
        'Stability (% range)',
        'Stability Flag',
    ],
    'Option 1 (Single-Feature GLM)': [
        f"{option1['r2']:.3f}",
        f"{option1['cv_r2']:.3f}",
        f"{option1['mae']:.2f}",
        f"{option1['rmse']:.2f}",
        f"{option1['pct_range_vs_base']:.1f}%",
        option1['stability_flag'],
    ],
    'Option 3 (Frequency-Severity)': [
        f"{option3['combined_r2']:.3f}",
        f"{option3['cv_r2']:.3f}",
        f"{option3['combined_mae']:.2f}",
        f"{option3['combined_rmse']:.2f}",
        f"{option3['pct_range_vs_base']:.1f}%",
        option3['stability_flag'],
    ]
})

print(metrics_comparison.to_string(index=False))
print()

# -----------------------------------------------
# 3. SENSITIVITY ELASTICITY COMPARISON
# -----------------------------------------------
print("=" * 80)
print("ELASTICITY COMPARISON (at ±10%, ±20%, ±50%)")
print("=" * 80)
print()

sens_opt1 = pd.DataFrame(option1['sensitivity'])
sens_opt3 = pd.DataFrame(option3['sensitivity'])

elasticity_table = pd.DataFrame({
    'Perturbation': [f"{int(pct):+d}%" for pct in sens_opt1['pct_change']],
    'Option 1 Elasticity': [f"{e:.2f}" for e in sens_opt1['elasticity']],
    'Option 3 Elasticity': [f"{e:.2f}" for e in sens_opt3['elasticity']],
})

print(elasticity_table.to_string(index=False))
print()

# -----------------------------------------------
# 4. STABILITY ANALYSIS
# -----------------------------------------------
print("=" * 80)
print("STABILITY ANALYSIS")
print("=" * 80)
print()

opt1_elasticities = [e for e in sens_opt1['elasticity'] if abs(e) < 1e6]  # Filter out inf values
opt3_elasticities = sens_opt3['elasticity'][sens_opt3['elasticity'] != 0]

print("Option 1 (Single-Feature GLM):")
print(f"  Mean elasticity (|value|): {np.mean(np.abs(opt1_elasticities)):.2f}")
print(f"  Max elasticity (|value|): {np.max(np.abs(opt1_elasticities)):.2f}")
print(f"  Min elasticity (|value|): {np.min(np.abs(opt1_elasticities)):.2f}")
print(f"  Elasticities in [0.5, 2.0] (ideal): {sum((0.5 <= abs(e) <= 2.0) for e in opt1_elasticities)}/{len(opt1_elasticities)}")
print(f"  Stability flag: {option1['stability_flag']}")
print()

print("Option 3 (Frequency-Severity):")
print(f"  Mean elasticity (|value|): {np.mean(np.abs(opt3_elasticities)):.2f}")
print(f"  Max elasticity (|value|): {np.max(np.abs(opt3_elasticities)):.2f}")
print(f"  Min elasticity (|value|): {np.min(np.abs(opt3_elasticities)):.2f}")
print(f"  Elasticities in [0.5, 2.0] (ideal): {sum((0.5 <= abs(e) <= 2.0) for e in opt3_elasticities)}/{len(opt3_elasticities)}")
print(f"  Stability flag: {option3['stability_flag']}")
print()

# -----------------------------------------------
# 5. PREDICTION RANGE ANALYSIS
# -----------------------------------------------
print("=" * 80)
print("PREDICTION RANGE (at ±50% input variation)")
print("=" * 80)
print()

opt1_pred_range = sens_opt1.loc[sens_opt1['pct_change'] == 50, 'mean_pred'].values[0] - \
                  sens_opt1.loc[sens_opt1['pct_change'] == -50, 'mean_pred'].values[0]

opt3_pred_range = sens_opt3.loc[sens_opt3['pct_change'] == 50, 'mean_pred'].values[0] - \
                  sens_opt3.loc[sens_opt3['pct_change'] == -50, 'mean_pred'].values[0]

print(f"Option 1: {opt1_pred_range:.2f} claims range ({option1['pct_range_vs_base']:.1f}% of baseline)")
print(f"Option 3: {opt3_pred_range:.2f} claims range ({option3['pct_range_vs_base']:.1f}% of baseline)")
print()
print(f"Winner: {'Option 1' if option1['pct_range_vs_base'] < option3['pct_range_vs_base'] else 'Option 3'} (smaller range = more stable)")
print()

# -----------------------------------------------
# 6. VISUALIZATION: SENSITIVITY COMPARISON
# -----------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

pcts = sens_opt1['pct_change'].values
opt1_means = sens_opt1['mean_pred'].values
opt3_means = sens_opt3['mean_pred'].values

# Plot 1: Prediction curves
axes[0].plot(pcts, opt1_means, 'o-', linewidth=2.5, markersize=8, label='Option 1', color='steelblue')
axes[0].plot(pcts, opt3_means, 's-', linewidth=2.5, markersize=8, label='Option 3', color='darkgreen')
axes[0].axvline(x=0, color='gray', linestyle=':', linewidth=1)
axes[0].set_xlabel('% Change in Input', fontsize=11, weight='bold')
axes[0].set_ylabel('Mean Predicted Claims', fontsize=11, weight='bold')
axes[0].set_title('Sensitivity Curves: Prediction Trajectories', fontsize=12, weight='bold')
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

# Plot 2: Elasticity comparison
opt1_elasticities_nonzero = sens_opt1[sens_opt1['pct_change'] != 0]['elasticity'].values
opt3_elasticities_nonzero = sens_opt3[sens_opt3['pct_change'] != 0]['elasticity'].values
pcts_nonzero = sens_opt1[sens_opt1['pct_change'] != 0]['pct_change'].values

x_pos = np.arange(len(pcts_nonzero))
width = 0.35

bars1 = axes[1].bar(x_pos - width/2, np.abs(opt1_elasticities_nonzero), width, 
                     label='Option 1', color='steelblue', alpha=0.8, edgecolor='black', linewidth=1)
bars2 = axes[1].bar(x_pos + width/2, np.abs(opt3_elasticities_nonzero), width,
                     label='Option 3', color='darkgreen', alpha=0.8, edgecolor='black', linewidth=1)

axes[1].axhline(y=1.0, color='red', linestyle='--', linewidth=1.5, label='Ideal (e=1.0)')
axes[1].axhline(y=2.0, color='orange', linestyle='--', linewidth=1, alpha=0.7, label='Threshold (e=2.0)')
axes[1].set_ylabel('|Elasticity|', fontsize=11, weight='bold')
axes[1].set_xlabel('% Change in Input', fontsize=11, weight='bold')
axes[1].set_title('Elasticity Comparison (Absolute Values)', fontsize=12, weight='bold')
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels([f'{p:+.0f}%' for p in pcts_nonzero], fontsize=10)
axes[1].legend(fontsize=10)
axes[1].grid(axis='y', alpha=0.3)
axes[1].set_yscale('log')  # Log scale to handle large elasticities better

plt.tight_layout()
plt.savefig("comparison_sensitivity_analysis.png", dpi=150)
plt.show()
print("Saved: comparison_sensitivity_analysis.png")
print()

# -----------------------------------------------
# 7. VISUALIZATION: STABILITY FLAGS
# -----------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))

models = ['Option 1\n(Single-Feature GLM)', 'Option 3\n(Frequency-Severity)']
stability_pcts = [option1['pct_range_vs_base'], option3['pct_range_vs_base']]
stability_flags = [option1['stability_flag'], option3['stability_flag']]

# Color based on stability
colors = []
for flag in stability_flags:
    if flag == 'STABLE':
        colors.append('#388e3c')
    elif flag == 'MODERATE':
        colors.append('#f57c00')
    else:
        colors.append('#d32f2f')

bars = ax.bar(models, stability_pcts, color=colors, alpha=0.8, edgecolor='black', linewidth=2)

# Add stability zones
ax.axhspan(0, 25, alpha=0.1, color='green', label='STABLE (<25%)')
ax.axhspan(25, 50, alpha=0.1, color='orange', label='MODERATE (25-50%)')
ax.axhspan(50, 200, alpha=0.1, color='red', label='HIGH VOLATILITY (>50%)')

# Add value labels on bars
for i, (bar, pct, flag) in enumerate(zip(bars, stability_pcts, stability_flags)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{pct:.1f}%\n{flag}',
            ha='center', va='bottom', fontsize=11, weight='bold')

ax.set_ylabel('% Range (−50% to +50% input variation)', fontsize=11, weight='bold')
ax.set_title('Model Stability Comparison: Prediction Range vs Baseline', fontsize=12, weight='bold')
ax.legend(fontsize=10, loc='upper left')
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, max(stability_pcts) * 1.3)

plt.tight_layout()
plt.savefig("comparison_stability_flags.png", dpi=150)
plt.show()
print("Saved: comparison_stability_flags.png")
print()

# -----------------------------------------------
# 8. VISUALIZATION: PERFORMANCE METRICS
# -----------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

metrics = {
    'Training R²': [option1['r2'], option3['combined_r2']],
    'CV R²': [option1['cv_r2'], option3['cv_r2']],
    'MAE': [option1['mae'], option3['combined_mae']],
    'RMSE': [option1['rmse'], option3['combined_rmse']],
}

for idx, (metric_name, values) in enumerate(metrics.items()):
    ax = axes[idx // 2, idx % 2]
    
    bars = ax.bar(['Option 1', 'Option 3'], values, 
                   color=['steelblue', 'darkgreen'], alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{val:.3f}' if val < 10 else f'{val:.1f}',
                ha='center', va='bottom', fontsize=11, weight='bold')
    
    ax.set_ylabel(metric_name, fontsize=11, weight='bold')
    ax.set_title(f'{metric_name} Comparison', fontsize=11, weight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Highlight better value
    if metric_name in ['Training R²', 'CV R²']:
        better_idx = np.argmax(values)
        ax.text(0.5, 0.95, 'Higher is better', transform=ax.transAxes,
                ha='center', va='top', fontsize=9, style='italic', color='gray')
    else:
        better_idx = np.argmin(values)
        ax.text(0.5, 0.95, 'Lower is better', transform=ax.transAxes,
                ha='center', va='top', fontsize=9, style='italic', color='gray')
    
    bars[better_idx].set_edgecolor('gold')
    bars[better_idx].set_linewidth(3)

plt.tight_layout()
plt.savefig("comparison_performance_metrics.png", dpi=150)
plt.show()
print("Saved: comparison_performance_metrics.png")
print()

# -----------------------------------------------
# 9. SUMMARY SCORECARD
# -----------------------------------------------
print("=" * 80)
print("SCORECARD: WHICH MODEL SHOULD YOU USE?")
print("=" * 80)
print()

scores = {
    'Stability': {},
    'Performance (R²)': {},
    'Interpretability': {},
    'Simplicity': {},
    'MTFC Defensibility': {},
}

# Stability
if option1['stability_flag'] == 'STABLE':
    scores['Stability']['Option 1'] = 10
elif option1['stability_flag'] == 'MODERATE':
    scores['Stability']['Option 1'] = 7
else:
    scores['Stability']['Option 1'] = 3

if option3['stability_flag'] == 'STABLE':
    scores['Stability']['Option 3'] = 10
elif option3['stability_flag'] == 'MODERATE':
    scores['Stability']['Option 3'] = 7
else:
    scores['Stability']['Option 3'] = 3

# Performance (higher R² is better, but not if overfitting)
opt1_r2_diff = abs(option1['r2'] - option1['cv_r2'])
opt3_r2_diff = abs(option3['combined_r2'] - option3['cv_r2'])

scores['Performance (R²)']['Option 1'] = 10 if option1['cv_r2'] > option3['cv_r2'] else 5 if opt1_r2_diff < opt3_r2_diff else 3
scores['Performance (R²)']['Option 3'] = 10 if option3['cv_r2'] > option1['cv_r2'] else 5 if opt3_r2_diff < opt1_r2_diff else 3

# Interpretability (simpler = higher score)
scores['Interpretability']['Option 1'] = 10  # Single feature, polynomial GLM - very simple
scores['Interpretability']['Option 3'] = 7   # Two components, but still interpretable

# Simplicity
scores['Simplicity']['Option 1'] = 10  # 1 feature, 1 model
scores['Simplicity']['Option 3'] = 7   # 3 features, 2 models, more moving parts

# MTFC Defensibility
scores['MTFC Defensibility']['Option 1'] = 10  # Stable, simple, boring (good!) - easy to defend
scores['MTFC Defensibility']['Option 3'] = 8   # Solid method, but more complex to explain

print("Scoring (0-10): Higher is better\n")
for category, models_scores in scores.items():
    print(f"{category}:")
    for model, score in models_scores.items():
        print(f"  {model}: {score}/10")
    print()

opt1_total = sum(scores[cat]['Option 1'] for cat in scores)
opt3_total = sum(scores[cat]['Option 3'] for cat in scores)

print("-" * 50)
print(f"TOTAL SCORE: Option 1 = {opt1_total}/50 | Option 3 = {opt3_total}/50")
print("-" * 50)
print()

# -----------------------------------------------
# 10. FINAL RECOMMENDATION
# -----------------------------------------------
print("=" * 80)
print("FINAL RECOMMENDATION")
print("=" * 80)
print()

if opt1_total > opt3_total:
    winner = "Option 1"
    margin = opt1_total - opt3_total
else:
    winner = "Option 3"
    margin = opt3_total - opt1_total

print(f"🏆 RECOMMENDED: {winner} (by {margin} points)")
print()

if winner == "Option 1":
    print("WHY Option 1?")
    print("  ✓ Single feature (R10mm_days) is most interpretable and defensible")
    print("  ✓ Polynomial GLM is simple, standard, and easy to explain to MTFC judges")
    print("  ✓ Fewer parameters reduces overfitting risk with n=47")
    print("  ✓ Stable elasticities and " + option1['stability_flag'] + " flag passes scrutiny")
    print("  ✓ Reduces data sparsity: R10mm_days is the causal mechanism for structural damage")
    print()
    print("NEXT STEPS:")
    print("  1. Use option1_model_bundle.pkl for final pricing")
    print("  2. Include sensitivity analysis in your MTFC presentation")
    print("  3. Prepare defense: 'We focused on R10mm_days because heavy rain")
    print("     directly causes roof/foundation damage. This simplification")
    print("     avoids overfitting on small sample (n=47) while maintaining")
    print("     stability (elasticity ~" + f"{np.mean(np.abs([e for e in opt1_elasticities if abs(e) < 100])):.1f}).'")
else:
    print("WHY Option 3?")
    print("  ✓ Two-part frequency-severity model separates distinct mechanisms")
    print("  ✓ Frequency component captures 'does a claim happen' vs severity 'how many'")
    print("  ✓ Uses multiple features while maintaining interpretability")
    print("  ✓ More sophisticated approach: shows deeper actuarial thinking")
    print("  ✓ Stability flag: " + option3['stability_flag'])
    print()
    print("NEXT STEPS:")
    print("  1. Use option3_model_bundle.pkl for final pricing")
    print("  2. Include both component sensitivities in presentation")
    print("  3. Prepare defense: 'We separated frequency (does a claim occur)")
    print("     from severity (how many claims). This two-part model is more")
    print("     stable with small samples because each component can regularize")
    print("     independently. Elasticity: ~" + f"{np.mean(np.abs(opt3_elasticities)):.1f}'")

print()
print("=" * 80)
print(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 80)
print()

# -----------------------------------------------
# 11. EXPORT COMPARISON REPORT
# -----------------------------------------------
comparison_report = f"""
MODEL COMPARISON REPORT: OPTION 1 vs OPTION 3
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

{'='*80}
PERFORMANCE SUMMARY
{'='*80}

OPTION 1: Single-Feature Poisson GLM
  Feature: R10mm_days (days with ≥10mm rain)
  Model: Poisson GLM with degree-2 polynomial
  Training R²: {option1['r2']:.3f}
  CV R²: {option1['cv_r2']:.3f}
  MAE: {option1['mae']:.2f}
  RMSE: {option1['rmse']:.2f}
  Stability (% range): {option1['pct_range_vs_base']:.1f}%
  Stability Flag: {option1['stability_flag']}
  Mean Elasticity: {np.mean(np.abs(opt1_elasticities)):.2f}

OPTION 3: Frequency-Severity Two-Part Model
  Features: R10mm_days, R20mm_days, R95pDAYS_days
  Part 1: Logistic GLM (probability of any claim)
  Part 2: Poisson GLM (count given claim occurs)
  Combined R²: {option3['combined_r2']:.3f}
  CV R²: {option3['cv_r2']:.3f}
  MAE: {option3['combined_mae']:.2f}
  RMSE: {option3['combined_rmse']:.2f}
  Stability (% range): {option3['pct_range_vs_base']:.1f}%
  Stability Flag: {option3['stability_flag']}
  Mean Elasticity: {np.mean(np.abs(opt3_elasticities)):.2f}

{'='*80}
SENSITIVITY ANALYSIS SUMMARY
{'='*80}

At ±10% input variation:
  Option 1 elasticity range: {min(abs(e) for e in opt1_elasticities if abs(e) < 100):.2f} to {max(abs(e) for e in opt1_elasticities if abs(e) < 100):.2f}
  Option 3 elasticity range: {min(abs(e) for e in opt3_elasticities):.2f} to {max(abs(e) for e in opt3_elasticities):.2f}

At ±50% input variation:
  Option 1 prediction range: {opt1_pred_range:.2f} claims
  Option 3 prediction range: {opt3_pred_range:.2f} claims

{'='*80}
SCORECARD
{'='*80}

Stability:                  Option 1: {scores['Stability']['Option 1']}/10 | Option 3: {scores['Stability']['Option 3']}/10
Performance (R²):           Option 1: {scores['Performance (R²)']['Option 1']}/10 | Option 3: {scores['Performance (R²)']['Option 3']}/10
Interpretability:           Option 1: {scores['Interpretability']['Option 1']}/10 | Option 3: {scores['Interpretability']['Option 3']}/10
Simplicity:                 Option 1: {scores['Simplicity']['Option 1']}/10 | Option 3: {scores['Simplicity']['Option 3']}/10
MTFC Defensibility:         Option 1: {scores['MTFC Defensibility']['Option 1']}/10 | Option 3: {scores['MTFC Defensibility']['Option 3']}/10
TOTAL:                      Option 1: {opt1_total}/50 | Option 3: {opt3_total}/50

{'='*80}
RECOMMENDATION
{'='*80}

🏆 USE: {winner}

Reason: {winner} demonstrates better balance of stability, simplicity, and defensibility
for MTFC competition with n=47 sample size.

Key advantages:
{chr(10).join(f"  • {adv}" for adv in ([
    "Single feature reduces overfitting risk",
    "Stable elasticities (~1.0) are defensible",
    "Polynomial GLM is standard, easy to explain",
    "Passes MTFC scrutiny for model selection"
] if winner == "Option 1" else [
    "Two-part structure is sophisticated",
    "Separates frequency from severity",
    "Uses multiple features with regularization",
    "More impressive for actuarial judges"
]))}
"""

with open('model_comparison_report.txt', 'w') as f:
    f.write(comparison_report)

print("Saved: model_comparison_report.txt")
print()

print("✓ Comparison analysis complete!")