#use this code as a starter to generate sensitivty
#might need to update with specifications

# =====================================================
# 10. Scenario-Based Sensitivity Analysis
# =====================================================

SENS_OUTPUT_DIR = "final_fs/sensitivity_analysis"
os.makedirs(SENS_OUTPUT_DIR, exist_ok=True)

# -------------------------------
# Baseline metrics
# -------------------------------

baseline_claims = df_future["predicted_claims"].copy()
baseline_mean = baseline_claims.mean()
baseline_total = baseline_claims.sum()
baseline_peak = baseline_claims.max()

# Define sensitivity intervals
rain_multipliers = [0.9, 1.1]      # ±10%
housing_multipliers = [0.9, 1.1]   # ±10%

sensitivity_results = []
scenario_yearly_results = []

# -------------------------------
# Function to run model scenario
# -------------------------------

def run_scenario(df_mod, rain_multiplier=None, housing_multiplier=None, rain_col=None):

    df_temp = df_mod.copy()

    # Apply rainfall shock
    if rain_multiplier is not None and rain_col is not None:
        df_temp[rain_col] *= rain_multiplier

    # Re-scale rainfall
    X_rain = df_temp[feature_cols].values
    X_scaled = scaler.transform(X_rain)

    X_temp = np.column_stack([X_scaled, county_codes])

    preds = gbdt.predict(X_temp)

    # Apply housing shock
    if housing_multiplier is not None:
        houses = df_temp["houses"].values * housing_multiplier
        exposure_ratio = houses / mean_houses_training
        preds = preds * exposure_ratio
    else:
        houses = df_temp["houses"].values
        exposure_ratio = houses / mean_houses_training
        preds = preds * exposure_ratio

    return preds


# -------------------------------
# Rainfall sensitivity
# -------------------------------

for feature in feature_cols:

    for m in rain_multipliers:

        preds = run_scenario(df_future, rain_multiplier=m, rain_col=feature)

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

        # Save yearly comparison
        for yr, val in zip(df_future["year"], preds):
            scenario_yearly_results.append({
                "year": yr,
                "scenario": f"{feature}_{int((m-1)*100)}pct",
                "predicted_claims": val
            })


# -------------------------------
# Housing sensitivity
# -------------------------------



for m in housing_multipliers:

    preds = run_scenario(df_future, housing_multiplier=m)

    mean_pred = preds.mean()
    total_pred = preds.sum()
    peak_pred = preds.max()

    sensitivity_results.append({
        "scenario": f"housing_{int((m-1)*100)}pct",
        "type": "housing",
        "feature": "housing_units",
        "multiplier": m,
        "mean_claims": mean_pred,
        "total_claims": total_pred,
        "peak_claims": peak_pred,
        "pct_change_mean": 100*(mean_pred-baseline_mean)/baseline_mean,
        "pct_change_total": 100*(total_pred-baseline_total)/baseline_total
    })

    for yr, val in zip(df_future["year"], preds):
        scenario_yearly_results.append({
            "year": yr,
            "scenario": f"housing_{int((m-1)*100)}pct",
            "predicted_claims": val
        })


# Convert to DataFrame
sensitivity_df = pd.DataFrame(sensitivity_results)
yearly_df = pd.DataFrame(scenario_yearly_results)

# Save metrics
sensitivity_df.to_csv(
    os.path.join(SENS_OUTPUT_DIR, "sensitivity_summary_metrics.csv"),
    index=False
)

yearly_df.to_csv(
    os.path.join(SENS_OUTPUT_DIR, "sensitivity_yearly_predictions.csv"),
    index=False
)

print("Sensitivity metrics saved.")

# =====================================================
# 11. Sensitivity Visualizations
# =====================================================

# --- 1. Percent change bar plot ---

plt.figure(figsize=(8,6))
sns.barplot(
    data=sensitivity_df,
    x="pct_change_mean",
    y="scenario"
)
plt.axvline(0, color="black")
plt.title("Sensitivity of Mean Predicted Claims (±10%)")
plt.xlabel("Percent Change vs Baseline")
plt.tight_layout()
plt.savefig(os.path.join(SENS_OUTPUT_DIR,
            "sensitivity_percent_change_mean.png"), dpi=300)
plt.close()


# --- 2. Total claims impact ---

plt.figure(figsize=(8,6))
sns.barplot(
    data=sensitivity_df,
    x="pct_change_total",
    y="scenario"
)
plt.axvline(0, color="black")
plt.title("Sensitivity of Total Future Claims")
plt.xlabel("Percent Change vs Baseline")
plt.tight_layout()
plt.savefig(os.path.join(SENS_OUTPUT_DIR,
            "sensitivity_percent_change_total.png"), dpi=300)
plt.close()


# --- 3. Scenario comparison vs baseline ---

plt.figure(figsize=(10,6))

plt.plot(df_future["year"], baseline_claims,
         label="Baseline", linewidth=3)

for scenario in yearly_df["scenario"].unique():
    df_s = yearly_df[yearly_df["scenario"] == scenario]
    plt.plot(df_s["year"], df_s["predicted_claims"],
             linestyle="--", alpha=0.6)

plt.legend(bbox_to_anchor=(1.05, 1))
plt.xlabel("Year")
plt.ylabel("Predicted Claims")
plt.title("Future Claims Under Sensitivity Scenarios")
plt.tight_layout()
plt.savefig(os.path.join(SENS_OUTPUT_DIR,
            "scenario_comparison_timeseries.png"), dpi=300)
plt.close()

print("Sensitivity visualizations saved.")