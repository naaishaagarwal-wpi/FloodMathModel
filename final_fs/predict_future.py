import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import lightgbm as lgb
import seaborn as sns
import os

# =====================================================
# 0. Setup
# =====================================================

OUTPUT_DIR = "final_fs/visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_fig(filename):
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300, bbox_inches="tight")
    plt.close()

# =====================================================
# 1. Load trained model + scaler
# =====================================================

gbdt = lgb.Booster(model_file="final_fs/gbdt_poisson_model.txt")
scaler = joblib.load("final_fs/gbdt_scaler.pkl")

# =====================================================
# 2. Rainfall conversion (robust)
# =====================================================

def timedelta_to_days(td_val):
    if pd.isna(td_val):
        return np.nan

    # If already numeric
    if isinstance(td_val, (int, float, np.number)):
        return float(td_val)

    # If pandas Timedelta
    if isinstance(td_val, pd.Timedelta):
        return td_val.total_seconds() / 86400.0

    # If string
    if isinstance(td_val, str):
        try:
            td = pd.to_timedelta(td_val)
            return td.total_seconds() / 86400.0
        except:
            return np.nan

    return np.nan

rainfall_cols = ['R1mm', 'R10mm', 'R20mm', 'R95pDAYS']
feature_cols  = ['R1mm_days', 'R10mm_days', 'R20mm_days', 'R95pDAYS_days']

# =====================================================
# 3. Rebuild EXACT training preprocessing
# =====================================================

df_train = pd.read_csv("data/county_year_with_housing.csv")

for col in rainfall_cols:
    df_train[col + '_days'] = df_train[col].apply(timedelta_to_days)

df_train = df_train[df_train['year'] <= 2024]
df_train = df_train.rename(columns={
    'housing_units':'houses',
    'num_claims':'structural_claim_count'
})

df_train = df_train.dropna(
    subset=feature_cols + ['houses','structural_claim_count','GEOID','state']
)

df_train = df_train[df_train['houses'] > 0]

mean_houses_training = df_train['houses'].mean()

county_categories = pd.Categorical(df_train['GEOID']).categories

# =====================================================
# 4. Load Future Data
# =====================================================

df_future = pd.read_csv("final_model/data_processed/future.csv")

HARRIS_GEOID = 48201
df_future["GEOID"] = HARRIS_GEOID

for col in rainfall_cols:
    df_future[col + "_days"] = df_future[col].apply(timedelta_to_days)

df_future = df_future.dropna(subset=feature_cols)

# =====================================================
# 5. Scale rainfall features
# =====================================================

X_rain = df_future[feature_cols].values
X_scaled = scaler.transform(X_rain)

# =====================================================
# 6. County encoding
# =====================================================

if HARRIS_GEOID not in county_categories:
    raise ValueError("Houston GEOID not found in training categories!")

houston_code = np.where(county_categories == HARRIS_GEOID)[0][0]
county_codes = np.full((len(df_future), 1), houston_code)

# =====================================================
# 7. Construct feature matrix
# =====================================================

X_future = np.column_stack([X_scaled, county_codes])

if X_future.shape[1] != gbdt.num_feature():
    raise ValueError("Feature count mismatch with trained model!")

# =====================================================
# 8. Predict raw claims
# =====================================================

raw_predictions = gbdt.predict(X_future)

# =====================================================
# 9. Exposure Adjustment
# =====================================================

if "housing_units" in df_future.columns:

    future_houses = df_future["houses"].values
    exposure_ratio = future_houses / mean_houses_training
    adjusted_predictions = raw_predictions * exposure_ratio

    df_future["predicted_claims"] = adjusted_predictions
else:
    df_future["predicted_claims"] = raw_predictions

print(df_future[["year", "predicted_claims"]])

# =====================================================
# 10. Feature Importance
# =====================================================

feature_names = feature_cols + ["county_code"]

importance_df = pd.DataFrame({
    "feature": feature_names,
    "gain": gbdt.feature_importance(importance_type="gain"),
    "split": gbdt.feature_importance(importance_type="split")
}).sort_values("gain", ascending=False)

# =====================================================
# 11. Core Plots
# =====================================================

plt.figure()
plt.plot(df_future["year"], df_future["predicted_claims"], marker='o')
plt.xlabel("Year")
plt.ylabel("Predicted Structural Claims")
plt.title("Predicted Structural Claims - Harris County")
plt.grid(True)
save_fig("houston_future_predictions.png")

plt.figure(figsize=(8,5))
sns.barplot(data=importance_df, x="gain", y="feature")
plt.title("Feature Importance (Gain)")
save_fig("feature_importance_gain.png")

plt.figure(figsize=(8,5))
sns.barplot(data=importance_df, x="split", y="feature")
plt.title("Feature Importance (Split Frequency)")
save_fig("feature_importance_split.png")

# =====================================================
# 12. Partial Dependence (corrected)
# =====================================================

for i, feature in enumerate(feature_cols):

    values = np.linspace(
        X_future[:, i].min(),
        X_future[:, i].max(),
        50
    )

    pdp_values = []

    for v in values:
        X_temp = X_future.copy()
        X_temp[:, i] = v
        preds = gbdt.predict(X_temp)

        if "housing_units" in df_future.columns:
            preds = preds * exposure_ratio

        pdp_values.append(np.mean(preds))

    plt.figure(figsize=(6,4))
    plt.plot(values, pdp_values)
    plt.xlabel(feature + " (scaled)")
    plt.ylabel("Predicted Claims")
    plt.title(f"Partial Dependence: {feature}")
    save_fig(f"pdp_{feature}.png")

# =====================================================
# 13. Stress Test (FIXED)
# =====================================================

stress_multipliers = np.linspace(0.5, 2.0, 10)
stress_results = []

for m in stress_multipliers:
    X_stress = X_future.copy()
    X_stress[:, feature_cols.index("R20mm_days")] *= m
    preds = gbdt.predict(X_stress)

    if "housing_units" in df_future.columns:
        preds = preds * exposure_ratio

    stress_results.append(np.mean(preds))

plt.figure(figsize=(6,4))
plt.plot(stress_multipliers, stress_results, marker='o')
plt.xlabel("Extreme Rainfall Multiplier (R20mm)")
plt.ylabel("Average Predicted Claims")
plt.title("Sensitivity to Extreme Rainfall")
save_fig("stress_test_extreme_rainfall.png")

# =====================================================
# 14. Additional Visuals
# =====================================================

plt.figure(figsize=(8,5))
plt.plot(df_future["year"], raw_predictions,
         label="No Exposure Adjustment", linestyle="--")
plt.plot(df_future["year"], df_future["predicted_claims"],
         label="Exposure Adjusted")
plt.legend()
plt.xlabel("Year")
plt.ylabel("Predicted Claims")
plt.title("Impact of Housing Exposure Adjustment")
save_fig("exposure_comparison.png")

plt.figure(figsize=(6,4))
sns.histplot(df_future["predicted_claims"], bins=15, kde=True)
plt.xlabel("Predicted Claims")
plt.title("Distribution of Future Predicted Claims")
save_fig("prediction_distribution.png")

plt.figure(figsize=(6,4))
plt.plot(df_future["year"],
         np.log1p(df_future["predicted_claims"]),
         marker='o')
plt.xlabel("Year")
plt.ylabel("Log(Claims + 1)")
plt.title("Log-Scale Growth of Predicted Risk")
save_fig("log_risk_growth.png")

# Summary Panel
fig, axs = plt.subplots(2,2, figsize=(12,8))

axs[0,0].plot(df_future["year"], df_future["predicted_claims"])
axs[0,0].set_title("Future Claims Forecast")

axs[0,1].hist(df_future["predicted_claims"], bins=10)
axs[0,1].set_title("Prediction Distribution")

axs[1,0].plot(df_future["year"], raw_predictions, linestyle="--")
axs[1,0].plot(df_future["year"], df_future["predicted_claims"])
axs[1,0].set_title("Exposure Adjustment Effect")

axs[1,1].plot(df_future["year"],
              np.log1p(df_future["predicted_claims"]))
axs[1,1].set_title("Log Risk Growth")

plt.tight_layout()
save_fig("model_summary_panel.png")

print("All visualizations saved successfully.")

print(df_future.columns)

# =====================================================
# 15. Save Year + Predictions CSV
# =====================================================

predictions_output_path = os.path.join(
    OUTPUT_DIR,
    "harris_county_future_predictions_year_only.csv"
)

# Ensure predictions are rounded and clean
predictions_df = df_future[["year", "predicted_claims"]].copy()
predictions_df["predicted_claims"] = (
    predictions_df["predicted_claims"]
    .round()
    .astype(int)
)

predictions_df.to_csv(predictions_output_path, index=False)

print(f"Saved year + predictions CSV to: {predictions_output_path}")
print("\nPreview:")
print(predictions_df.to_string(index=False))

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