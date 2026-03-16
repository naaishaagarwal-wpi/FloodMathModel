"""
Diagnostic Analysis - Understanding Model Failures
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Load data
df = pd.read_csv("new_new/county_year_merged.csv", dtype={"GEOID": str})

print("=" * 80)
print("DIAGNOSTIC ANALYSIS - ROOT CAUSE INVESTIGATION")
print("=" * 80)

# ============================================================================
# DIAGNOSIS 1: Distribution Analysis
# ============================================================================
print("\n" + "=" * 80)
print("DIAGNOSIS 1: UNDERSTANDING THE CLAIM DISTRIBUTION")
print("=" * 80)

print("\nClaim count distribution:")
print(df['num_claims'].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))

print("\nPercentage of observations by claim ranges:")
ranges = [
    (0, 1, "0-1 claims"),
    (1, 5, "1-5 claims"),
    (5, 10, "5-10 claims"),
    (10, 20, "10-20 claims"),
    (20, 50, "20-50 claims"),
    (50, 100, "50-100 claims"),
    (100, 500, "100-500 claims"),
    (500, 1000, "500-1000 claims"),
    (1000, float('inf'), "1000+ claims")
]

for low, high, label in ranges:
    count = ((df['num_claims'] >= low) & (df['num_claims'] < high)).sum()
    pct = count / len(df) * 100
    print(f"  {label:20s}: {count:6d} ({pct:5.2f}%)")

# Zero inflation
zeros = (df['num_claims'] == 0).sum()
print(f"\nZero claims: {zeros} ({zeros/len(df)*100:.2f}%)")

# ============================================================================
# DIAGNOSIS 2: Year Effect Analysis
# ============================================================================
print("\n" + "=" * 80)
print("DIAGNOSIS 2: CATASTROPHIC YEAR CONCENTRATION")
print("=" * 80)

year_stats = df.groupby('year')['num_claims'].agg(['sum', 'mean', 'median', 'max', 'count'])
year_stats['pct_of_total'] = year_stats['sum'] / df['num_claims'].sum() * 100

print("\nTop 10 years by total claims:")
print(year_stats.nlargest(10, 'sum')[['sum', 'mean', 'median', 'max', 'pct_of_total']])

print("\nCatastrophic years account for:")
cat_years = [2005, 2008, 2011, 2012, 2017, 2022]
cat_claims = df[df['year'].isin(cat_years)]['num_claims'].sum()
total_claims = df['num_claims'].sum()
print(f"  {cat_claims:,.0f} out of {total_claims:,.0f} total claims ({cat_claims/total_claims*100:.1f}%)")

# ============================================================================
# DIAGNOSIS 3: County Concentration
# ============================================================================
print("\n" + "=" * 80)
print("DIAGNOSIS 3: GEOGRAPHIC CONCENTRATION")
print("=" * 80)

county_stats = df.groupby('NAME')['num_claims'].agg(['sum', 'mean', 'max', 'count'])
county_stats = county_stats.sort_values('sum', ascending=False)

print("\nTop 20 counties by total claims:")
print(county_stats.head(20))

top_20_claims = county_stats.head(20)['sum'].sum()
print(f"\nTop 20 counties account for: {top_20_claims:,.0f} ({top_20_claims/total_claims*100:.1f}% of all claims)")

# ============================================================================
# DIAGNOSIS 4: Feature-Target Relationship
# ============================================================================
print("\n" + "=" * 80)
print("DIAGNOSIS 4: FEATURE PREDICTIVE POWER")
print("=" * 80)

# Check correlations with target
predictors = ['R20mm', 'R95pDAYS', 'CFLD_RISKS', 'IFLD_RISKS', 
              'housing_units', 'population', 'AREA']

correlations = []
for pred in predictors:
    if pred in df.columns:
        # Spearman correlation (handles non-linear relationships better)
        corr_pearson = df[pred].corr(df['num_claims'])
        corr_spearman = df[pred].corr(df['num_claims'], method='spearman')
        correlations.append({
            'feature': pred,
            'pearson': corr_pearson,
            'spearman': corr_spearman
        })

corr_df = pd.DataFrame(correlations).sort_values('spearman', ascending=False, key=abs)
print("\nFeature correlations with num_claims:")
print(corr_df.to_string(index=False))

print("\n⚠️  WARNING: If correlations are all very low (<0.3), this indicates:")
print("   - Features may not have strong linear relationships with target")
print("   - Need to capture interactions or non-linear effects")
print("   - Catastrophic events may dominate the signal")

# ============================================================================
# DIAGNOSIS 5: Train/Test Distribution Mismatch
# ============================================================================
print("\n" + "=" * 80)
print("DIAGNOSIS 5: TRAIN vs TEST DISTRIBUTION SHIFT")
print("=" * 80)

train_df = df[df['year'] < 2022]
val_df = df[df['year'] == 2022]
test_df = df[df['year'] == 2023]

print("\nClaim statistics by dataset:")
print(f"\nTrain (1978-2021):")
print(f"  Mean: {train_df['num_claims'].mean():.2f}")
print(f"  Median: {train_df['num_claims'].median():.2f}")
print(f"  Std: {train_df['num_claims'].std():.2f}")
print(f"  Max: {train_df['num_claims'].max():.0f}")
print(f"  95th percentile: {train_df['num_claims'].quantile(0.95):.2f}")

print(f"\nValidation (2022) - CATASTROPHIC YEAR:")
print(f"  Mean: {val_df['num_claims'].mean():.2f}")
print(f"  Median: {val_df['num_claims'].median():.2f}")
print(f"  Std: {val_df['num_claims'].std():.2f}")
print(f"  Max: {val_df['num_claims'].max():.0f}")
print(f"  Total claims: {val_df['num_claims'].sum():.0f}")

print(f"\nTest (2023) - NORMAL YEAR:")
print(f"  Mean: {test_df['num_claims'].mean():.2f}")
print(f"  Median: {test_df['num_claims'].median():.2f}")
print(f"  Std: {test_df['num_claims'].std():.2f}")
print(f"  Max: {test_df['num_claims'].max():.0f}")
print(f"  Total claims: {test_df['num_claims'].sum():.0f}")

print("\n⚠️  CRITICAL ISSUE IDENTIFIED:")
print("   2022 was a CATASTROPHIC year (validation set)")
print("   2023 was a NORMAL year (test set)")
print("   Models trained on historical data (mostly normal years)")
print("   → Validation performance terrible because 2022 is anomalous")
print("   → Test performance better but still poor due to weak signal")

# ============================================================================
# DIAGNOSIS 6: Feature Availability Check
# ============================================================================
print("\n" + "=" * 80)
print("DIAGNOSIS 6: MISSING/ZERO FEATURES")
print("=" * 80)

important_features = ['CFLD_RISKS', 'IFLD_RISKS', 'R20mm', 'R95pDAYS', 
                     'CFLD_RISKV', 'IFLD_RISKV', 'housing_units']

for feat in important_features:
    if feat in df.columns:
        zeros = (df[feat] == 0).sum()
        nulls = df[feat].isna().sum()
        pct_zero = zeros / len(df) * 100
        pct_null = nulls / len(df) * 100
        print(f"{feat:20s}: {pct_zero:5.1f}% zeros, {pct_null:5.1f}% nulls")

# ============================================================================
# DIAGNOSIS 7: Visualizations
# ============================================================================
print("\n" + "=" * 80)
print("CREATING DIAGNOSTIC VISUALIZATIONS")
print("=" * 80)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# Plot 1: Claim distribution (log scale)
ax1 = axes[0, 0]
claims_nonzero = df[df['num_claims'] > 0]['num_claims']
ax1.hist(np.log10(claims_nonzero + 1), bins=50, edgecolor='black', alpha=0.7)
ax1.set_xlabel('Log10(Claims + 1)')
ax1.set_ylabel('Frequency')
ax1.set_title('Distribution of Claims (Log Scale)')
ax1.grid(alpha=0.3)

# Plot 2: Claims by year
ax2 = axes[0, 1]
year_means = df.groupby('year')['num_claims'].mean()
ax2.plot(year_means.index, year_means.values, marker='o')
ax2.axvline(x=2022, color='r', linestyle='--', label='Validation')
ax2.axvline(x=2023, color='g', linestyle='--', label='Test')
ax2.set_xlabel('Year')
ax2.set_ylabel('Mean Claims')
ax2.set_title('Mean Claims by Year')
ax2.legend()
ax2.grid(alpha=0.3)

# Plot 3: Top counties
ax3 = axes[0, 2]
top_10 = county_stats.head(10)
ax3.barh(range(len(top_10)), top_10['sum'].values)
ax3.set_yticks(range(len(top_10)))
ax3.set_yticklabels(top_10.index)
ax3.set_xlabel('Total Claims')
ax3.set_title('Top 10 Counties by Total Claims')
ax3.grid(alpha=0.3)

# Plot 4: Scatter - CFLD_RISKS vs claims
ax4 = axes[1, 0]
sample = df.sample(min(5000, len(df)))
ax4.scatter(sample['CFLD_RISKS'], sample['num_claims'], alpha=0.3, s=10)
ax4.set_xlabel('CFLD_RISKS')
ax4.set_ylabel('Claims')
ax4.set_title('CFLD_RISKS vs Claims')
ax4.set_yscale('log')
ax4.grid(alpha=0.3)

# Plot 5: Scatter - R20mm vs claims
ax5 = axes[1, 1]
ax5.scatter(sample['R20mm'], sample['num_claims'], alpha=0.3, s=10)
ax5.set_xlabel('R20mm')
ax5.set_ylabel('Claims')
ax5.set_title('R20mm vs Claims')
ax5.set_yscale('log')
ax5.grid(alpha=0.3)

# Plot 6: Catastrophic vs Normal years
ax6 = axes[1, 2]
cat_years_data = df[df['year'].isin(cat_years)]['num_claims']
normal_years_data = df[~df['year'].isin(cat_years)]['num_claims']
ax6.boxplot([normal_years_data, cat_years_data], labels=['Normal Years', 'Catastrophic Years'])
ax6.set_ylabel('Claims')
ax6.set_title('Claims: Normal vs Catastrophic Years')
ax6.set_yscale('log')
ax6.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('diagnostic_analysis.png', dpi=300, bbox_inches='tight')
print("\nDiagnostic plots saved: diagnostic_analysis.png")
plt.close()

# ============================================================================
# DIAGNOSIS 8: Interaction Effects
# ============================================================================
print("\n" + "=" * 80)
print("DIAGNOSIS 8: CHECKING FOR INTERACTION EFFECTS")
print("=" * 80)

# Check if high risk + high rain = high claims
df['high_cfld_risk'] = (df['CFLD_RISKS'] > df['CFLD_RISKS'].quantile(0.75)).astype(int)
df['high_rain'] = (df['R20mm'] > df['R20mm'].quantile(0.75)).astype(int)

interaction_table = df.groupby(['high_cfld_risk', 'high_rain'])['num_claims'].agg(['mean', 'median', 'count'])
print("\nMean claims by flood risk and rainfall:")
print(interaction_table)

print("\nInteraction effect:")
high_both = df[(df['high_cfld_risk'] == 1) & (df['high_rain'] == 1)]['num_claims'].mean()
high_risk_only = df[(df['high_cfld_risk'] == 1) & (df['high_rain'] == 0)]['num_claims'].mean()
high_rain_only = df[(df['high_cfld_risk'] == 0) & (df['high_rain'] == 1)]['num_claims'].mean()
neither = df[(df['high_cfld_risk'] == 0) & (df['high_rain'] == 0)]['num_claims'].mean()

print(f"  High risk + High rain: {high_both:.2f}")
print(f"  High risk only: {high_risk_only:.2f}")
print(f"  High rain only: {high_rain_only:.2f}")
print(f"  Neither: {neither:.2f}")
print(f"  Interaction multiplier: {high_both / (high_risk_only + high_rain_only - neither):.2f}x")

# ============================================================================
# SUMMARY AND RECOMMENDATIONS
# ============================================================================
print("\n" + "=" * 80)
print("DIAGNOSTIC SUMMARY")
print("=" * 80)

print("\n🔍 KEY FINDINGS:")
print("1. Distribution: Extreme right-skew with rare catastrophic events")
print("2. Concentration: Small number of counties/years drive most claims")
print("3. Signal strength: Weak feature-target correlations")
print("4. Distribution shift: 2022 (validation) is catastrophic, 2023 (test) is normal")
print("5. Feature quality: Need to check if zeros are truly zero or missing data")

print("\n💡 RECOMMENDED ACTIONS:")
print("1. Separate modeling for catastrophic vs normal events")
print("2. Use different validation strategy (not 2022)")
print("3. Focus on interaction terms (risk × rainfall × housing)")
print("4. Consider county-specific baselines/random effects")
print("5. Ensemble: one model for small claims, one for large claims")

print("\nRun complete!")