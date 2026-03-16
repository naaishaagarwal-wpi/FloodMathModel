import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# -------------------------------
# 1. Load and preprocess dataset
# -------------------------------
df = pd.read_csv("houston_bbox_filtered_with_houses.csv")

# Convert rainfall columns to numeric
rain_cols = ['R1mm','R10mm','R20mm','R95pDAYS']
for col in rain_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Create mutually exclusive rainfall bands
df['low_days']      = (df['R1mm']  - df['R10mm']).clip(lower=0)
df['moderate_days'] = (df['R10mm'] - df['R20mm']).clip(lower=0)
df['high_days']     = (df['R20mm'] - df['R95pDAYS']).clip(lower=0)
df['extreme_days']  = df['R95pDAYS'].clip(lower=0)

feature_cols = ['low_days','moderate_days','high_days','extreme_days']

# Add log(houses) as exposure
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

def safe_expm1(x, max_val=20):
    return np.expm1(np.clip(x, None, max_val))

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
# 2. Winsorized model (cap 95th percentile)
# -------------------------------
cap_95 = train_df['structural_claim_count'].quantile(0.95)
train_df['claim_capped'] = train_df['structural_claim_count'].clip(upper=cap_95)

X_train = train_df[feature_cols + ['log_houses']]
y_train = train_df['claim_capped']
X_holdout = holdout_df[feature_cols + ['log_houses']]
y_holdout = holdout_df['structural_claim_count']

wins_model = train_xgb(X_train, y_train)
train_pred = wins_model.predict(X_train)
holdout_pred = wins_model.predict(X_holdout)

print("\n--- Winsorized Model ---")
evaluate(y_train, train_pred, "Training")
evaluate(y_holdout, holdout_pred, "Holdout")
# 5-fold CV
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_r2_list = []
for train_idx, test_idx in kf.split(X_train):
    fold_model = train_xgb(X_train.iloc[train_idx], y_train.iloc[train_idx])
    fold_pred = fold_model.predict(X_train.iloc[test_idx])
    cv_r2_list.append(r2_score(y_train.iloc[test_idx], fold_pred))
print(f"5-fold CV R²: {np.mean(cv_r2_list):.3f}")

# -------------------------------
# 3. Two-part model (frequency + severity)
# -------------------------------
threshold = train_df['structural_claim_count'].quantile(0.95)

# Step 1: Frequency (binary: extreme claim or not)
train_df['extreme_flag'] = (train_df['structural_claim_count'] > threshold).astype(int)
holdout_df['extreme_flag'] = (holdout_df['structural_claim_count'] > threshold).astype(int)

freq_model = train_xgb(X_train, train_df['extreme_flag'])
freq_train_pred = freq_model.predict(X_train)
freq_holdout_pred = freq_model.predict(X_holdout)

# Step 2: Severity (conditional on claim > 0)
sev_train = train_df[train_df['structural_claim_count'] > 0]
sev_X_train = sev_train[feature_cols + ['log_houses']]
sev_y_train = sev_train['structural_claim_count']

sev_model = train_xgb(sev_X_train, sev_y_train)
# Predictions
sev_train_pred = sev_model.predict(sev_X_train)
sev_holdout_pred = sev_model.predict(X_holdout)

# Combine frequency * severity
two_part_train_pred = freq_train_pred * sev_train_pred.mean()  # approximate combination
two_part_holdout_pred = freq_holdout_pred * sev_holdout_pred.mean()

print("\n--- Two-Part Model ---")
evaluate(sev_y_train, sev_train_pred, "Training (Severity)")
evaluate(y_holdout, two_part_holdout_pred, "Holdout (Two-Part)")

# -------------------------------
# 4. Log-transform with safe clipping
# -------------------------------
y_train_log = np.log1p(train_df['structural_claim_count'].clip(upper=5000))
y_holdout_log = np.log1p(holdout_df['structural_claim_count'].clip(upper=5000))

log_model = train_xgb(X_train, y_train_log)
train_pred_log = safe_expm1(log_model.predict(X_train))
holdout_pred_log = safe_expm1(log_model.predict(X_holdout))

print("\n--- Log-Transform + Clip Model ---")
evaluate(train_df['structural_claim_count'], train_pred_log, "Training")
evaluate(y_holdout, holdout_pred_log, "Holdout")

# -------------------------------
# 5. Save all models
# -------------------------------
joblib.dump({
    "winsorized": wins_model,
    "two_part": (freq_model, sev_model),
    "log_clip": log_model
}, "xgb_models_comparison.pkl")
print("\nSaved all models for comparison.")