import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import r2_score

# -------------------------------
# 1. Load data
# -------------------------------
df = pd.read_csv("combined_data.csv")  # update filename if needed

# Keep only rows with both values present
df = df.dropna(subset=['structural_claim_count', 'total_structural_real2025usd'])
df = df[df['structural_claim_count'] > 0]
df = df[df['total_structural_real2025usd'] > 0]

x = df['structural_claim_count'].values
y = df['total_structural_real2025usd'].values

# -------------------------------
# 2. Fit relationships
# -------------------------------
# Linear fit
slope, intercept, r_lin, p_lin, _ = stats.linregress(x, y)
r2_lin = r_lin**2

# Log-log fit (power law: loss = a * claims^b)
log_x = np.log(x)
log_y = np.log(y)
slope_log, intercept_log, r_log, p_log, _ = stats.linregress(log_x, log_y)
r2_log = r_log**2
a = np.exp(intercept_log)
b = slope_log

print("--- Relationship: Claims vs Total Loss (2025 USD) ---")
print(f"N = {len(df)} years")
print()
print(f"Linear fit:   Loss = {slope:,.0f} × Claims + {intercept:,.0f}")
print(f"  R² = {r2_lin:.3f}  |  p = {p_lin:.4f}")
print()
print(f"Power law fit: Loss = {a:,.0f} × Claims^{b:.3f}")
print(f"  R² = {r2_log:.3f}  |  p = {p_log:.4f}")
print()
print("Per-year data:")
print(df[['year', 'structural_claim_count', 'total_structural_real2025usd']]
      .sort_values('structural_claim_count').to_string(index=False))

# -------------------------------
# 3. Plot
# -------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# --- Left: linear scale ---
ax = axes[0]
ax.scatter(x, y, color='steelblue', edgecolors='white', s=60, zorder=3, label='Observed years')

# Annotate notable years
for _, row in df.iterrows():
    if row['structural_claim_count'] > 5000 or row['total_structural_real2025usd'] > 5e8:
        ax.annotate(str(int(row['year'])),
                    (row['structural_claim_count'], row['total_structural_real2025usd']),
                    textcoords="offset points", xytext=(6, 4), fontsize=8, color='dimgray')

x_line = np.linspace(x.min(), x.max(), 300)
ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=1.5,
        label=f'Linear fit  R²={r2_lin:.2f}')
ax.set_xlabel("Structural Claim Count")
ax.set_ylabel("Total Structural Loss (2025 USD)")
ax.set_title("Claims vs Loss — Linear Scale")
ax.legend()
ax.grid(True, alpha=0.4)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'${v/1e9:.1f}B' if v >= 1e9 else f'${v/1e6:.0f}M'))

# --- Right: log-log scale ---
ax = axes[1]
ax.scatter(x, y, color='steelblue', edgecolors='white', s=60, zorder=3, label='Observed years')

for _, row in df.iterrows():
    if row['structural_claim_count'] > 5000 or row['total_structural_real2025usd'] > 5e8:
        ax.annotate(str(int(row['year'])),
                    (row['structural_claim_count'], row['total_structural_real2025usd']),
                    textcoords="offset points", xytext=(6, 4), fontsize=8, color='dimgray')

x_log_line = np.logspace(np.log10(x.min()), np.log10(x.max()), 300)
ax.plot(x_log_line, a * x_log_line**b, 'r--', linewidth=1.5,
        label=f'Power law fit  R²={r2_log:.2f}\nLoss = {a:,.0f} × Claims^{b:.2f}')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel("Structural Claim Count (log scale)")
ax.set_ylabel("Total Structural Loss (2025 USD, log scale)")
ax.set_title("Claims vs Loss — Log-Log Scale")
ax.legend(fontsize=9)
ax.grid(True, which='both', alpha=0.3)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'${v/1e9:.1f}B' if v >= 1e9 else f'${v/1e6:.0f}M'))

fig.suptitle("Harris County: Structural Claims vs Total Loss (1978–2024)", fontsize=14)
plt.tight_layout()
plt.savefig("claims_vs_loss.png", dpi=150, bbox_inches='tight')
plt.show()
print("\nSaved: claims_vs_loss.png")