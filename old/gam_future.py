import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pygam import PoissonGAM, s
import joblib
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error

# -------------------------------
# 0. Create results folder
# -------------------------------
results_dir = "results_future_claims2"
os.makedirs(results_dir, exist_ok=True)

# -------------------------------
# 1. Load future dataset
# -------------------------------
future_df = pd.read_csv("harris_county_combined_1978_2060.csv")

# -------------------------------
# 2. Convert rainfall timedelta strings to numeric days
# -------------------------------
def timedelta_to_days(td_str):
    if pd.isna(td_str):
        return np.nan
    parts = td_str.split()
    days = float(parts[0])
    if len(parts) > 1:
        time_part = parts[1]
        if ':' in time_part:
            h, m, s = map(float, time_part.split(":"))
            days += h/24 + m/1440 + s/86400
    return days

rainfall_cols = ['R1mm','R10mm','R20mm','R95pDAYS']
for col in rainfall_cols:
    future_df[col+'_days'] = future_df[col].apply(timedelta_to_days)

# -------------------------------
# 3. Load or fit GAM model
# -------------------------------
try:
    bundle = joblib.load("gam_claims_model.pkl")
    gam         = bundle['gam']
    scaler      = bundle['scaler']
    mean_houses = bundle['mean_houses']
    rate_cap    = bundle['rate_cap']
    feature_cols = bundle['feature_cols']
    print("Loaded existing GAM model.")
except:
    print("No saved GAM found, training new model from historical data.")
    df_hist = pd.read_csv("combined_data.csv")
    for col in rainfall_cols:
        df_hist[col+'_days'] = df_hist[col].apply(timedelta_to_days)
    df_hist = df_hist.dropna(subset=[col+'_days' for col in rainfall_cols] + ['houses','structural_claim_count'])
    df_hist = df_hist[df_hist['houses'] > 0]
    
    X_gam = df_hist[[col+'_days' for col in rainfall_cols]].values
    y_gam = df_hist['structural_claim_count'].values
    weights = df_hist['houses'].values
    gam = PoissonGAM(s(0)+s(1)+s(2)+s(3)).fit(X_gam, y_gam, weights=weights)
    joblib.dump(gam, "gam_claims_model.pkl")
    print("Trained and saved new GAM model.")

# -------------------------------
# 4. Predict claim counts for future years
# -------------------------------
future_predict_df = future_df[future_df['year'] >= 2025].copy()
future_predict_df['structural_claim_count'] = np.minimum(
    future_predict_df['structural_claim_count'],
    rate_cap * future_predict_df['houses'].values
)
X_future = future_predict_df[[col+'_days' for col in rainfall_cols]].values
future_predict_df['structural_claim_count'] = gam.predict(X_future)
future_predict_df['structural_claim_count'] = future_predict_df['structural_claim_count'].round().astype(int)
future_df.loc[future_df['year'] >= 2025, 'structural_claim_count'] = future_predict_df['structural_claim_count'].values

# -------------------------------
# 5. Evaluate GAM on historical data
# -------------------------------
df_hist_eval = pd.read_csv("combined_data.csv")
for col in rainfall_cols:
    df_hist_eval[col+'_days'] = df_hist_eval[col].apply(timedelta_to_days)
df_hist_eval = df_hist_eval.dropna(subset=[col+'_days' for col in rainfall_cols] + ['houses','structural_claim_count'])
df_hist_eval = df_hist_eval[df_hist_eval['houses'] > 0]

X_hist_eval = df_hist_eval[[col+'_days' for col in rainfall_cols]].values
y_hist_eval = df_hist_eval['structural_claim_count'].values
y_pred_hist = gam.predict(X_hist_eval)

mae = mean_absolute_error(y_hist_eval, y_pred_hist)
rmse = np.sqrt(mean_squared_error(y_hist_eval, y_pred_hist))
r2 = 1 - np.sum((y_hist_eval - y_pred_hist)**2) / np.sum((y_hist_eval - np.mean(y_hist_eval))**2)

# Save metrics to file
metrics_path = os.path.join(results_dir, "metrics.txt")
with open(metrics_path, "w") as f:
    f.write("--- GAM Evaluation Metrics ---\n")
    f.write(f"MAE: {mae:.2f}\n")
    f.write(f"RMSE: {rmse:.2f}\n")
    f.write(f"R²: {r2:.3f}\n")
print(f"Saved metrics to {metrics_path}")

# -------------------------------
# 6. Plot actual vs predicted claims (historical)
# -------------------------------
plt.figure(figsize=(12,6))
plt.plot(df_hist_eval['year'], y_hist_eval, 'o-', label='Actual Historical Claims')
plt.plot(df_hist_eval['year'], y_pred_hist, 'x-', label='GAM Predicted Historical Claims')
plt.xlabel("Year")
plt.ylabel("Structural Claim Count")
plt.title("Historical Claims: Actual vs GAM Predicted")
plt.legend()
plt.grid(True)
plt.tight_layout()
hist_plot_path = os.path.join(results_dir, "historical_claims_vs_pred.png")
plt.savefig(hist_plot_path)
plt.close()
print(f"Saved historical claims plot to {hist_plot_path}")

# -------------------------------
# 7. Plot future predicted claims
# -------------------------------
plt.figure(figsize=(12,6))
plt.plot(future_df['year'], future_df['structural_claim_count'], 'o-', color='orange', label='Predicted Future Claims')
plt.xlabel("Year")
plt.ylabel("Predicted Structural Claim Count")
plt.title("Predicted Structural Claims: 2025-2060")
plt.grid(True)
plt.legend()
plt.tight_layout()
future_plot_path = os.path.join(results_dir, "future_claims_predicted.png")
plt.savefig(future_plot_path)
plt.close()
print(f"Saved future claims plot to {future_plot_path}")

# -------------------------------
# 8. Save complete future dataset with predicted claims
# -------------------------------
future_csv_path = os.path.join(results_dir, "harris_county_combined_1978_2060_with_predicted_claims.csv")
future_df.to_csv(future_csv_path, index=False)
print(f"Saved complete dataset to {future_csv_path}")