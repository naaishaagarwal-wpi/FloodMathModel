import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# -------------------------------
# 0. Create results folder
# -------------------------------
results_dir = "results_future_loss"
os.makedirs(results_dir, exist_ok=True)

# -------------------------------
# 1. Load the combined CSV with predicted future claims
# -------------------------------
df = pd.read_csv("final/results_future_claims7/harris_county_combined_1978_2060_with_predicted_claims.csv")

# -------------------------------
# 2. Power law coefficients from log-log regression
#    Loss (2025 USD) = a * Claims ^ b
# -------------------------------
a = 4712
b = 1.261

# -------------------------------
# 3. Apply power law to ALL years with claim counts
# -------------------------------
df_valid = df[df['structural_claim_count'] > 0].copy()
df_valid['predicted_loss_2025usd'] = a * df_valid['structural_claim_count'] ** b

# Split historical vs future
df_hist = df_valid[df_valid['year'] <= 2024].copy()
df_future = df_valid[df_valid['year'] >= 2025].copy()

# For historical rows, we also have actual loss to compare against
df_hist_actual = df_hist.dropna(subset=['total_structural_real2025usd'])

# -------------------------------
# 4. Print summary
# -------------------------------
print("=" * 55)
print("Power Law: Loss = 4,712 × Claims^1.261")
print("=" * 55)
print()
print("--- Historical: Actual vs Power Law Estimate ---")
print(df_hist_actual[['year', 'structural_claim_count',
                        'total_structural_real2025usd',
                        'predicted_loss_2025usd']]
      .to_string(index=False, float_format=lambda x: f"{x:,.0f}"))

print()
print("--- Future Predicted Loss (2025–2060) ---")
print(df_future[['year', 'structural_claim_count', 'predicted_loss_2025usd']]
      .to_string(index=False, float_format=lambda x: f"{x:,.0f}"))

print()
print(f"Total predicted future loss 2025–2060: "
      f"${df_future['predicted_loss_2025usd'].sum():,.0f}")
print(f"Average predicted annual loss 2025–2060: "
      f"${df_future['predicted_loss_2025usd'].mean():,.0f}")
print(f"Peak predicted future year: "
      f"{int(df_future.loc[df_future['predicted_loss_2025usd'].idxmax(), 'year'])} "
      f"(${df_future['predicted_loss_2025usd'].max():,.0f})")

# -------------------------------
# 5. Plot 1: Historical actual vs power law estimate
# -------------------------------
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(df_hist_actual['year'], df_hist_actual['total_structural_real2025usd'],
        'o-', color='steelblue', label='Actual Loss (2025 USD)')
ax.plot(df_hist_actual['year'], df_hist_actual['predicted_loss_2025usd'],
        'x--', color='steelblue', alpha=0.7, label='Power Law Estimate')
ax.set_xlabel("Year")
ax.set_ylabel("Total Structural Loss (2025 USD)")
ax.set_title("Historical: Actual vs Power Law Estimated Loss (1978–2024)")
ax.yaxis.set_major_formatter(plt.FuncFormatter(
    lambda v, _: f'${v/1e9:.1f}B' if v >= 1e9 else f'${v/1e6:.0f}M'))
ax.legend()
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "historical_actual_vs_estimated_loss.png"), dpi=150)
plt.close()

# -------------------------------
# 6. Plot 2: Future predicted loss
# -------------------------------
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(df_future['year'], df_future['predicted_loss_2025usd'],
        's-', color='orange', label='Predicted Future Loss')
ax.fill_between(df_future['year'], 0, df_future['predicted_loss_2025usd'],
                alpha=0.2, color='orange')
ax.set_xlabel("Year")
ax.set_ylabel("Predicted Total Structural Loss (2025 USD)")
ax.set_title("Predicted Structural Loss: 2025–2060")
ax.yaxis.set_major_formatter(plt.FuncFormatter(
    lambda v, _: f'${v/1e9:.1f}B' if v >= 1e9 else f'${v/1e6:.0f}M'))
ax.legend()
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "future_predicted_loss.png"), dpi=150)
plt.close()

# -------------------------------
# 7. Plot 3: Full timeline — historical actual + future predicted
# -------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6),
                                gridspec_kw={'width_ratios': [47, 36]})

ax1.plot(df_hist_actual['year'], df_hist_actual['total_structural_real2025usd'],
         'o-', color='steelblue', label='Actual Loss')
ax1.plot(df_hist_actual['year'], df_hist_actual['predicted_loss_2025usd'],
         'x--', color='steelblue', alpha=0.6, label='Power Law Estimate')
ax1.set_xlabel("Year")
ax1.set_ylabel("Total Structural Loss (2025 USD)")
ax1.set_title("Historical Loss (1978–2024)")
ax1.yaxis.set_major_formatter(plt.FuncFormatter(
    lambda v, _: f'${v/1e9:.1f}B' if v >= 1e9 else f'${v/1e6:.0f}M'))
ax1.legend()
ax1.grid(True, alpha=0.4)

ax2.plot(df_future['year'], df_future['predicted_loss_2025usd'],
         's-', color='orange', label='Predicted Loss')
ax2.fill_between(df_future['year'], 0, df_future['predicted_loss_2025usd'],
                 alpha=0.2, color='orange')
ax2.set_xlabel("Year")
ax2.set_ylabel("Total Structural Loss (2025 USD)")
ax2.set_title("Future Predicted Loss (2025–2060)")
ax2.yaxis.set_major_formatter(plt.FuncFormatter(
    lambda v, _: f'${v/1e9:.1f}B' if v >= 1e9 else f'${v/1e6:.0f}M'))
ax2.legend()
ax2.grid(True, alpha=0.4)

fig.suptitle("Harris County: Structural Loss 1978–2060 (2025 USD)", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "full_timeline_loss.png"), dpi=150, bbox_inches='tight')
plt.close()

# -------------------------------
# 8. Save results CSV
# -------------------------------
df_valid['predicted_loss_2025usd'] = (a * df_valid['structural_claim_count'] ** b).round(2)
output_csv = os.path.join(results_dir, "harris_county_1978_2060_with_predicted_loss.csv")
df_valid.to_csv(output_csv, index=False)
print(f"\nSaved CSV to {output_csv}")
print("Saved plots:")
print(f"  {results_dir}/historical_actual_vs_estimated_loss.png")
print(f"  {results_dir}/future_predicted_loss.png")
print(f"  {results_dir}/full_timeline_loss.png")