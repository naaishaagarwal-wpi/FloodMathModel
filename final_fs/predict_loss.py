import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# -------------------------------
# 0. Create results folder
# -------------------------------
results_dir = "final_fs/results_future_loss"
os.makedirs(results_dir, exist_ok=True)

# -------------------------------
# 1. Load future predictions CSV
# -------------------------------
df = pd.read_csv(
    "final_fs/visualizations/harris_county_future_predictions_year_only.csv"
)

# Keep only future years (safety filter)
df = df[df["year"] >= 2025].copy()

# -------------------------------
# 2. Power law coefficients
#    Loss (2025 USD) = a * Claims ^ b
# -------------------------------
a = 4712
b = 1.261

# -------------------------------
# 3. Compute predicted loss
# -------------------------------
df = df[df["predicted_claims"] > 0].copy()
df["predicted_loss_2025usd"] = a * df["predicted_claims"] ** b

# -------------------------------
# 4. Print future summary
# -------------------------------
print("=" * 55)
print("Future Structural Loss Projection (2025–2060)")
print("Power Law: Loss = 4,712 × Claims^1.261")
print("=" * 55)

print()
print(df[["year", "predicted_claims", "predicted_loss_2025usd"]]
      .to_string(index=False,
                 float_format=lambda x: f"{x:,.0f}"))

print()
print(f"Total projected loss (2025–2060): "
      f"${df['predicted_loss_2025usd'].sum():,.0f}")

print(f"Average annual projected loss: "
      f"${df['predicted_loss_2025usd'].mean():,.0f}")

peak_year = int(df.loc[df["predicted_loss_2025usd"].idxmax(), "year"])
peak_loss = df["predicted_loss_2025usd"].max()

print(f"Peak projected year: {peak_year} "
      f"(${peak_loss:,.0f})")

# -------------------------------
# 5. Plot: Future Predicted Loss
# -------------------------------
fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(df["year"], df["predicted_loss_2025usd"],
        "s-", color="orange", label="Predicted Loss")

ax.fill_between(df["year"], 0, df["predicted_loss_2025usd"],
                alpha=0.2, color="orange")

ax.set_xlabel("Year")
ax.set_ylabel("Predicted Total Structural Loss (2025 USD)")
ax.set_title("Projected Structural Flood Loss (2025–2060)")

ax.yaxis.set_major_formatter(
    plt.FuncFormatter(
        lambda v, _: f'${v/1e9:.1f}B' if v >= 1e9 else f'${v/1e6:.0f}M'
    )
)

ax.grid(True, alpha=0.4)
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(results_dir, "future_predicted_loss.png"), dpi=150)
plt.close()

# -------------------------------
# 6. Plot: Log-Scale Growth
# -------------------------------
fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(df["year"],
        np.log1p(df["predicted_loss_2025usd"]),
        "o-", color="darkred")

ax.set_xlabel("Year")
ax.set_ylabel("Log(Loss + 1)")
ax.set_title("Log-Scale Growth of Future Flood Loss")

ax.grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig(os.path.join(results_dir, "future_loss_log_growth.png"), dpi=150)
plt.close()

# -------------------------------
# 7. Save Future-Only CSV
# -------------------------------
df["predicted_loss_2025usd"] = df["predicted_loss_2025usd"].round(2)

output_csv = os.path.join(
    results_dir,
    "harris_county_future_2025_2060_predicted_loss.csv"
)

df.to_csv(output_csv, index=False)

print()
print(f"Saved future-only CSV to {output_csv}")
print("Saved plots:")
print(f"  {results_dir}/future_predicted_loss.png")
print(f"  {results_dir}/future_loss_log_growth.png")