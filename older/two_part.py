import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# -------------------------------
# 1. Load and preprocess dataset
# -------------------------------
df = pd.read_csv("houston_bbox_filtered_with_houses.csv")

rain_cols = ['R1mm','R10mm','R20mm','R95pDAYS']
for col in rain_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Mutually exclusive rainfall bands
df['low_days']      = (df['R1mm']  - df['R10mm']).clip(lower=0)
df['moderate_days'] = (df['R10mm'] - df['R20mm']).clip(lower=0)
df['high_days']     = (df['R20mm'] - df['R95pDAYS']).clip(lower=0)
df['extreme_days']  = df['R95pDAYS'].clip(lower=0)

feature_cols = ['low_days','moderate_days','high_days','extreme_days']

# Log exposure
df['log_houses'] = np.log(df['houses'])

# Temporal split
train_df = df[df['year'] < 2023].copy()
holdout_df = df[df['year'] == 2023].copy()

train_df = train_df.dropna(subset=feature_cols + ['houses','structural_claim_count'])
holdout_df = holdout_df.dropna(subset=feature_cols + ['houses','structural_claim_count'])

# -------------------------------
# Helper functions
# -------------------------------
def evaluate(y_true, y_pred, label="Dataset"):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{label} MAE={mae:.2f}, RMSE={rmse:.2f}, R²={r2:.3f}")

def train_xgb(X, y):
    model = xgb.XGBRegressor(
        objective='count:poisson',
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        gamma=1.0,
        random_state=42,
        verbosity=0
    )
    model.fit(X, y)
    return model

# -------------------------------
# 2. Two-Part Model
# -------------------------------
threshold = train_df['structural_claim_count'].quantile(0.95)

# Frequency: binary extreme flag
train_df['extreme_flag'] = (train_df['structural_claim_count'] > threshold).astype(int)
holdout_df['extreme_flag'] = (holdout_df['structural_claim_count'] > threshold).astype(int)

X_train = train_df[feature_cols + ['log_houses']]
X_holdout = holdout_df[feature_cols + ['log_houses']]

# Frequency model
freq_model = train_xgb(X_train, train_df['extreme_flag'])
freq_train_pred = freq_model.predict(X_train)
freq_holdout_pred = freq_model.predict(X_holdout)

# Severity model (positive claims)
sev_train_df = train_df[train_df['structural_claim_count'] > 0]
X_train_sev = sev_train_df[feature_cols + ['log_houses']]
y_train_sev = sev_train_df['structural_claim_count']

sev_model = train_xgb(X_train_sev, y_train_sev)

# Predictions
sev_train_pred = sev_model.predict(X_train_sev)
sev_holdout_pred = sev_model.predict(X_holdout)

# Combine: predicted extreme claim probability * mean severity
two_part_train_pred = freq_train_pred * sev_train_pred.mean()
two_part_holdout_pred = freq_holdout_pred * sev_holdout_pred.mean()

# -------------------------------
# 3. Evaluate
# -------------------------------
print("\n--- Two-Part Model ---")
evaluate(sev_train_df['structural_claim_count'], sev_train_pred, "Training (Severity)")
evaluate(holdout_df['structural_claim_count'], two_part_holdout_pred, "Holdout (Two-Part)")

# -------------------------------
# 4. Save models
# -------------------------------
joblib.dump({
    'freq_model': freq_model,
    'sev_model': sev_model,
    'feature_cols': feature_cols,
    'threshold': threshold
}, "two_part_xgb_model.pkl")

print("Saved Two-Part XGBoost model.")