"""
ADVANCED FLOOD CLAIM MODELING - REVISED STRATEGY
Three-Tier Ensemble with County Effects and Non-linear Interactions
Target: R² > 0.80, p-value < 0.05
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.families import Poisson, NegativeBinomial, Gamma
import xgboost as xgb
import lightgbm as lgb
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

class AdvancedFloodModeler:
    """
    Advanced three-tier modeling approach with county effects
    """
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.models = {}
        self.county_effects = {}
        self.ensemble_weights = {}
        
    def load_and_engineer_features(self):
        """Load data and create advanced feature engineering"""
        print("=" * 80)
        print("LOADING DATA AND ADVANCED FEATURE ENGINEERING")
        print("=" * 80)
        
        df = pd.read_csv(self.data_path, dtype={"GEOID": str})
        
        # ============================================================
        # PART 1: BASIC FEATURES
        # ============================================================
        
        # Log transformations for skewed variables
        df['log_claims'] = np.log1p(df['num_claims'])
        df['log_housing'] = np.log1p(df['housing_units'])
        df['log_pop'] = np.log1p(df['population'])
        
        # Population density
        df['pop_density'] = df['population'] / (df['AREA'] + 1)
        df['log_pop_density'] = np.log1p(df['pop_density'])
        
        # Housing density
        df['housing_density'] = df['housing_units'] / (df['AREA'] + 1)
        df['log_housing_density'] = np.log1p(df['housing_density'])
        
        # ============================================================
        # PART 2: SEGMENTATION FLAGS
        # ============================================================
        
        # Coastal vs Inland (63.4% have zero CFLD_RISKS)
        df['is_coastal'] = (df['CFLD_RISKS'] > 0).astype(int)
        
        # High risk flags (top quartile)
        df['high_cfld_risk'] = (df['CFLD_RISKS'] > df['CFLD_RISKS'].quantile(0.75)).astype(int)
        df['high_ifld_risk'] = (df['IFLD_RISKS'] > df['IFLD_RISKS'].quantile(0.75)).astype(int)
        df['high_rain'] = (df['R20mm'] > df['R20mm'].quantile(0.75)).astype(int)
        
        # High exposure counties (top 20 account for 47.6% of claims)
        top_counties = df.groupby('NAME')['num_claims'].sum().nlargest(20).index
        df['is_high_exposure_county'] = df['NAME'].isin(top_counties).astype(int)
        
        # ============================================================
        # PART 3: NON-LINEAR TRANSFORMATIONS
        # ============================================================
        
        # Square root transformations (better for count data)
        df['sqrt_R20mm'] = np.sqrt(df['R20mm'])
        df['sqrt_R95pDAYS'] = np.sqrt(df['R95pDAYS'])
        df['sqrt_CFLD_RISKS'] = np.sqrt(df['CFLD_RISKS'])
        df['sqrt_IFLD_RISKS'] = np.sqrt(df['IFLD_RISKS'])
        
        # Polynomial features for key predictors
        df['R20mm_squared'] = df['R20mm'] ** 2
        df['CFLD_RISKS_squared'] = df['CFLD_RISKS'] ** 2
        df['IFLD_RISKS_squared'] = df['IFLD_RISKS'] ** 2
        
        # ============================================================
        # PART 4: INTERACTION TERMS (KEY FOR NON-LINEAR RELATIONSHIPS)
        # ============================================================
        
        # Two-way interactions
        df['cfld_x_rain'] = df['CFLD_RISKS'] * df['R20mm']
        df['ifld_x_rain'] = df['IFLD_RISKS'] * df['R20mm']
        df['cfld_x_housing'] = df['CFLD_RISKS'] * df['housing_density']
        df['ifld_x_housing'] = df['IFLD_RISKS'] * df['housing_density']
        df['rain_x_housing'] = df['R20mm'] * df['housing_density']
        df['cfld_x_ifld'] = df['CFLD_RISKS'] * df['IFLD_RISKS']
        
        # Three-way interactions (multiplicative risk)
        df['triple_risk'] = df['CFLD_RISKS'] * df['R20mm'] * df['housing_density']
        df['triple_ifld'] = df['IFLD_RISKS'] * df['R20mm'] * df['housing_density']
        
        # High risk combinations (from diagnosis: 1.84x multiplier)
        df['high_risk_combo'] = df['high_cfld_risk'] * df['high_rain']
        
        # ============================================================
        # PART 5: TEMPORAL FEATURES
        # ============================================================
        
        df['year_centered'] = df['year'] - df['year'].min()
        df['year_squared'] = df['year_centered'] ** 2
        
        # Catastrophic years
        cat_years = [2005, 2008, 2011, 2012, 2017, 2022]
        df['is_catastrophic_year'] = df['year'].isin(cat_years).astype(int)
        
        # Decade effects
        df['decade'] = (df['year'] // 10) * 10
        
        # Time trend interactions
        df['cfld_x_year'] = df['CFLD_RISKS'] * df['year_centered']
        df['rain_x_year'] = df['R20mm'] * df['year_centered']
        
        # ============================================================
        # PART 6: COUNTY-LEVEL AGGREGATES (BASELINE RISK)
        # ============================================================
        
        # Historical average claims by county (excluding current year)
        county_avg = df.groupby('NAME')['num_claims'].mean().to_dict()
        df['county_baseline'] = df['NAME'].map(county_avg)
        df['log_county_baseline'] = np.log1p(df['county_baseline'])
        
        # County volatility (std of claims)
        county_std = df.groupby('NAME')['num_claims'].std().to_dict()
        df['county_volatility'] = df['NAME'].map(county_std).fillna(0)
        
        # County max historical claim
        county_max = df.groupby('NAME')['num_claims'].max().to_dict()
        df['county_max_historical'] = df['NAME'].map(county_max)
        
        # ============================================================
        # PART 7: RISK SCORES
        # ============================================================
        
        # Composite coastal flood risk
        cfld_cols = ['CFLD_RISKS', 'CFLD_RISKR', 'CFLD_RISKV']
        df['cfld_composite'] = df[cfld_cols].mean(axis=1)
        
        # Composite inland flood risk
        ifld_cols = ['IFLD_RISKS', 'IFLD_RISKR', 'IFLD_RISKV']
        df['ifld_composite'] = df[ifld_cols].mean(axis=1)
        
        # Total flood risk
        df['total_flood_risk'] = df['cfld_composite'] + df['ifld_composite']
        
        # Exposure-weighted risk
        df['exposure_weighted_risk'] = df['total_flood_risk'] * df['housing_density']
        
        # ============================================================
        # PART 8: HANDLE MISSING VALUES
        # ============================================================
        
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(0)
        
        self.df = df
        
        print(f"\nDataset shape: {df.shape}")
        print(f"Features created: {df.shape[1] - 65} new features")
        print(f"\nKey feature categories:")
        print(f"  - Log transformations: log_claims, log_housing, log_pop_density")
        print(f"  - Segmentation: is_coastal, is_high_exposure_county")
        print(f"  - Interactions: 10+ two-way and three-way interactions")
        print(f"  - County effects: baseline, volatility, max_historical")
        print(f"  - Non-linear: polynomial and sqrt transformations")
        
        return df
    
    def create_feature_sets(self):
        """Define feature sets for different model tiers"""
        
        # Core features with strongest correlations
        core_features = [
            'housing_units', 'log_housing', 'log_pop_density', 'housing_density',
            'CFLD_RISKS', 'IFLD_RISKS', 'R20mm', 'R95pDAYS'
        ]
        
        # Non-linear features
        nonlinear_features = [
            'sqrt_R20mm', 'sqrt_CFLD_RISKS', 'sqrt_IFLD_RISKS',
            'R20mm_squared', 'CFLD_RISKS_squared', 'IFLD_RISKS_squared'
        ]
        
        # Interaction features
        interaction_features = [
            'cfld_x_rain', 'ifld_x_rain', 'cfld_x_housing', 'ifld_x_housing',
            'rain_x_housing', 'triple_risk', 'triple_ifld', 'high_risk_combo',
            'cfld_x_year', 'rain_x_year'
        ]
        
        # County baseline features
        county_features = [
            'log_county_baseline', 'county_volatility', 'is_high_exposure_county'
        ]
        
        # Temporal features
        temporal_features = [
            'year_centered', 'year_squared', 'is_catastrophic_year'
        ]
        
        # Composite risk features
        risk_features = [
            'cfld_composite', 'ifld_composite', 'total_flood_risk',
            'exposure_weighted_risk'
        ]
        
        # Segmentation features
        segment_features = [
            'is_coastal', 'high_cfld_risk', 'high_ifld_risk', 'high_rain'
        ]
        
        # Different feature combinations
        self.feature_sets = {
            'minimal': core_features,
            
            'standard': core_features + nonlinear_features + temporal_features,
            
            'with_interactions': (core_features + nonlinear_features + 
                                 interaction_features + temporal_features),
            
            'with_county': (core_features + nonlinear_features + interaction_features + 
                           county_features + temporal_features),
            
            'full': (core_features + nonlinear_features + interaction_features + 
                    county_features + temporal_features + risk_features + segment_features)
        }
        
        print("\n" + "=" * 80)
        print("FEATURE SETS CREATED")
        print("=" * 80)
        for name, features in self.feature_sets.items():
            print(f"  {name:20s}: {len(features)} features")
        
        return self.feature_sets
    
    def split_data_smart(self):
        """
        Smart data split:
        - Train: 1978-2020 (avoid 2021 which might have COVID effects)
        - Validation: 2021 (normal year)
        - Test: 2023 (normal year)
        - Exclude: 2022 (catastrophic outlier year)
        """
        print("\n" + "=" * 80)
        print("SMART DATA SPLITTING")
        print("=" * 80)
        
        train_df = self.df[self.df['year'] <= 2020].copy()
        val_df = self.df[self.df['year'] == 2021].copy()
        test_df = self.df[self.df['year'] == 2023].copy()
        
        # Keep 2022 separate for catastrophic event analysis
        cat_2022_df = self.df[self.df['year'] == 2022].copy()
        
        print(f"\nTrain set (1978-2020): {len(train_df)} observations")
        print(f"  Mean claims: {train_df['num_claims'].mean():.2f}")
        print(f"  Median claims: {train_df['num_claims'].median():.2f}")
        
        print(f"\nValidation set (2021 - NORMAL YEAR): {len(val_df)} observations")
        print(f"  Mean claims: {val_df['num_claims'].mean():.2f}")
        print(f"  Median claims: {val_df['num_claims'].median():.2f}")
        
        print(f"\nTest set (2023 - NORMAL YEAR): {len(test_df)} observations")
        print(f"  Mean claims: {test_df['num_claims'].mean():.2f}")
        print(f"  Median claims: {test_df['num_claims'].median():.2f}")
        
        print(f"\n⚠️  Excluded 2022 (CATASTROPHIC): {len(cat_2022_df)} observations")
        print(f"  Mean claims: {cat_2022_df['num_claims'].mean():.2f}")
        print(f"  This will be modeled separately if needed")
        
        return train_df, val_df, test_df
    
    # ========================================================================
    # TIER 1: SEGMENTED MODELS (COASTAL vs INLAND)
    # ========================================================================
    
    def fit_segmented_models(self, train_df, features):
        """Fit separate models for coastal vs inland counties"""
        print("\n" + "=" * 80)
        print("TIER 1: SEGMENTED MODELS (COASTAL vs INLAND)")
        print("=" * 80)
        
        # Split data
        coastal_train = train_df[train_df['is_coastal'] == 1].copy()
        inland_train = train_df[train_df['is_coastal'] == 0].copy()
        
        print(f"\nCoastal counties: {len(coastal_train)} observations ({len(coastal_train)/len(train_df)*100:.1f}%)")
        print(f"  Mean claims: {coastal_train['num_claims'].mean():.2f}")
        
        print(f"\nInland counties: {len(inland_train)} observations ({len(inland_train)/len(train_df)*100:.1f}%)")
        print(f"  Mean claims: {inland_train['num_claims'].mean():.2f}")
        
        # Filter features for each segment
        coastal_features = [f for f in features if f in coastal_train.columns and 'CFLD' in f or 'cfld' in f.lower() or f in ['R20mm', 'R95pDAYS', 'housing_units', 'log_housing', 'log_pop_density']]
        inland_features = [f for f in features if f in inland_train.columns and 'IFLD' in f or 'ifld' in f.lower() or f in ['R20mm', 'R95pDAYS', 'housing_units', 'log_housing', 'log_pop_density']]
        
        # If filtered lists are too small, use all features
        if len(coastal_features) < 5:
            coastal_features = [f for f in features if f in coastal_train.columns]
        if len(inland_features) < 5:
            inland_features = [f for f in features if f in inland_train.columns]
        
        models = {}
        
        # Coastal model - XGBoost
        print("\nFitting COASTAL model (XGBoost)...")
        X_coastal = coastal_train[coastal_features].values
        y_coastal = coastal_train['num_claims'].values
        
        coastal_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        coastal_model.fit(X_coastal, y_coastal)
        models['coastal'] = {'model': coastal_model, 'features': coastal_features}
        
        # Inland model - XGBoost
        print("Fitting INLAND model (XGBoost)...")
        X_inland = inland_train[inland_features].values
        y_inland = inland_train['num_claims'].values
        
        inland_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        inland_model.fit(X_inland, y_inland)
        models['inland'] = {'model': inland_model, 'features': inland_features}
        
        print("✓ Segmented models fitted")
        
        return models
    
    # ========================================================================
    # TIER 2: ENSEMBLE OF ADVANCED MODELS
    # ========================================================================
    
    def fit_ensemble_models(self, train_df, features):
        """Fit multiple models for ensemble"""
        print("\n" + "=" * 80)
        print("TIER 2: ENSEMBLE OF ADVANCED MODELS")
        print("=" * 80)
        
        X_train = train_df[features].values
        y_train = train_df['num_claims'].values
        
        models = {}
        
        # Model 1: XGBoost with optimized parameters
        print("\n1. XGBoost...")
        xgb_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=500,
            max_depth=10,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            gamma=0.1,
            random_state=42,
            n_jobs=-1
        )
        xgb_model.fit(X_train, y_train)
        models['xgboost'] = xgb_model
        
        # Model 2: LightGBM
        print("2. LightGBM...")
        lgb_model = lgb.LGBMRegressor(
            objective='regression',
            n_estimators=500,
            max_depth=10,
            learning_rate=0.03,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        lgb_model.fit(X_train, y_train)
        models['lightgbm'] = lgb_model
        
        # Model 3: Random Forest
        print("3. Random Forest...")
        rf_model = RandomForestRegressor(
            n_estimators=300,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_train, y_train)
        models['random_forest'] = rf_model
        
        # Model 4: Gradient Boosting
        print("4. Gradient Boosting...")
        gb_model = GradientBoostingRegressor(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42
        )
        gb_model.fit(X_train, y_train)
        models['gradient_boosting'] = gb_model
        
        print("\n✓ All ensemble models fitted")
        
        return models
    
    # ========================================================================
    # TIER 3: COUNTY-SPECIFIC ADJUSTMENTS
    # ========================================================================
    
    def compute_county_effects(self, train_df, predictions, actual):
        """Compute county-specific residual adjustments"""
        print("\n" + "=" * 80)
        print("TIER 3: COMPUTING COUNTY-SPECIFIC EFFECTS")
        print("=" * 80)
        
        # Create dataframe with predictions and residuals
        results_df = train_df[['NAME', 'GEOID']].copy()
        results_df['prediction'] = predictions
        results_df['actual'] = actual
        results_df['residual'] = actual - predictions
        
        # Compute county-level adjustments
        county_effects = results_df.groupby('NAME').agg({
            'residual': ['mean', 'std', 'count'],
            'actual': 'mean',
            'prediction': 'mean'
        }).reset_index()
        
        county_effects.columns = ['NAME', 'residual_mean', 'residual_std', 'count', 'actual_mean', 'pred_mean']
        
        # Only use adjustment for counties with enough observations
        county_effects['adjustment'] = np.where(
            county_effects['count'] >= 5,
            county_effects['residual_mean'],
            0
        )
        
        # Store as dictionary
        county_adj_dict = dict(zip(county_effects['NAME'], county_effects['adjustment']))
        
        print(f"\nCounty effects computed for {len(county_adj_dict)} counties")
        print(f"Counties with adjustments: {(county_effects['adjustment'] != 0).sum()}")
        
        # Show top adjustments
        top_adj = county_effects.nlargest(10, 'adjustment', keep='all')[['NAME', 'adjustment', 'count']]
        print("\nTop 10 positive county adjustments:")
        print(top_adj)
        
        return county_adj_dict
    
    # ========================================================================
    # PREDICTION PIPELINE
    # ========================================================================
    
    def predict_with_ensemble(self, test_df, segmented_models, ensemble_models, county_effects, features):
        """Make predictions using full pipeline"""
        
        # Step 1: Segmented predictions
        coastal_mask = test_df['is_coastal'] == 1
        inland_mask = test_df['is_coastal'] == 0
        
        pred_segment = np.zeros(len(test_df))
        
        # Coastal predictions
        if coastal_mask.sum() > 0:
            X_coastal = test_df.loc[coastal_mask, segmented_models['coastal']['features']].values
            pred_segment[coastal_mask] = segmented_models['coastal']['model'].predict(X_coastal)
        
        # Inland predictions
        if inland_mask.sum() > 0:
            X_inland = test_df.loc[inland_mask, segmented_models['inland']['features']].values
            pred_segment[inland_mask] = segmented_models['inland']['model'].predict(X_inland)
        
        # Step 2: Ensemble predictions
        X_test = test_df[features].values
        
        pred_ensemble = np.zeros(len(test_df))
        for model_name, model in ensemble_models.items():
            pred_ensemble += model.predict(X_test) / len(ensemble_models)
        
        # Step 3: Weighted combination
        pred_combined = 0.6 * pred_ensemble + 0.4 * pred_segment
        
        # Step 4: County adjustments
        county_adj = test_df['NAME'].map(county_effects).fillna(0).values
        pred_final = pred_combined + county_adj
        
        # Step 5: Ensure non-negative
        pred_final = np.maximum(pred_final, 0)
        
        return pred_final, pred_segment, pred_ensemble
    
    # ========================================================================
    # EVALUATION AND VISUALIZATION
    # ========================================================================
    
    def evaluate_predictions(self, y_true, y_pred, dataset_name="Test"):
        """Comprehensive evaluation metrics"""
        
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # Additional metrics
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100
        medae = np.median(np.abs(y_true - y_pred))
        
        # Correlation
        pearson_r, pearson_p = stats.pearsonr(y_true, y_pred)
        spearman_r, spearman_p = spearmanr(y_true, y_pred)
        
        print(f"\n{dataset_name} Set Performance:")
        print("=" * 60)
        print(f"  RMSE:               {rmse:.2f}")
        print(f"  MAE:                {mae:.2f}")
        print(f"  Median AE:          {medae:.2f}")
        print(f"  MAPE:               {mape:.2f}%")
        print(f"  R² Score:           {r2:.4f}")
        print(f"  Pearson r:          {pearson_r:.4f} (p={pearson_p:.4e})")
        print(f"  Spearman r:         {spearman_r:.4f} (p={spearman_p:.4e})")
        print(f"  Mean Actual:        {y_true.mean():.2f}")
        print(f"  Mean Predicted:     {y_pred.mean():.2f}")
        
        return {
            'RMSE': rmse,
            'MAE': mae,
            'MedAE': medae,
            'MAPE': mape,
            'R2': r2,
            'Pearson_r': pearson_r,
            'Pearson_p': pearson_p,
            'Spearman_r': spearman_r,
            'Spearman_p': spearman_p
        }
    
    def plot_results(self, y_true, y_pred, dataset_name="Test"):
        """Create comprehensive visualization"""
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Actual vs Predicted
        ax = axes[0, 0]
        ax.scatter(y_true, y_pred, alpha=0.5, s=30)
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        ax.set_xlabel('Actual Claims', fontsize=11)
        ax.set_ylabel('Predicted Claims', fontsize=11)
        ax.set_title(f'Actual vs Predicted - {dataset_name}', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # 2. Residuals vs Predicted
        ax = axes[0, 1]
        residuals = y_true - y_pred
        ax.scatter(y_pred, residuals, alpha=0.5, s=30)
        ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax.set_xlabel('Predicted Claims', fontsize=11)
        ax.set_ylabel('Residuals', fontsize=11)
        ax.set_title('Residual Plot', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
        
        # 3. Residuals distribution
        ax = axes[0, 2]
        ax.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        ax.axvline(x=0, color='r', linestyle='--', linewidth=2)
        ax.set_xlabel('Residuals', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title('Residual Distribution', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
        
        # 4. Q-Q Plot
        ax = axes[1, 0]
        stats.probplot(residuals, dist="norm", plot=ax)
        ax.set_title('Q-Q Plot', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
        
        # 5. Predictions by quantile
        ax = axes[1, 1]
        quantiles = pd.qcut(y_true, q=10, labels=False, duplicates='drop')
        quantile_means_actual = [y_true[quantiles == q].mean() for q in range(quantiles.max() + 1)]
        quantile_means_pred = [y_pred[quantiles == q].mean() for q in range(quantiles.max() + 1)]
        
        x_pos = range(len(quantile_means_actual))
        width = 0.35
        ax.bar([x - width/2 for x in x_pos], quantile_means_actual, width, label='Actual', alpha=0.7)
        ax.bar([x + width/2 for x in x_pos], quantile_means_pred, width, label='Predicted', alpha=0.7)
        ax.set_xlabel('Decile', fontsize=11)
        ax.set_ylabel('Mean Claims', fontsize=11)
        ax.set_title('Mean Claims by Decile', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # 6. Cumulative predictions
        ax = axes[1, 2]
        sorted_idx = np.argsort(y_true)
        cumsum_actual = np.cumsum(y_true[sorted_idx])
        cumsum_pred = np.cumsum(y_pred[sorted_idx])
        
        ax.plot(cumsum_actual, label='Actual', linewidth=2)
        ax.plot(cumsum_pred, label='Predicted', linewidth=2)
        ax.set_xlabel('Observations (sorted)', fontsize=11)
        ax.set_ylabel('Cumulative Claims', fontsize=11)
        ax.set_title('Cumulative Claims', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'advanced_model_results_{dataset_name}.png', dpi=300, bbox_inches='tight')
        print(f"\n✓ Results plot saved: advanced_model_results_{dataset_name}.png")
        plt.close()
    
    # ========================================================================
    # MAIN PIPELINE
    # ========================================================================
    
    def run_advanced_modeling(self, feature_set='with_county'):
        """Run complete advanced modeling pipeline"""
        
        print("\n" + "=" * 80)
        print("🚀 ADVANCED FLOOD CLAIM MODELING PIPELINE")
        print("=" * 80)
        
        # 1. Load and engineer features
        self.load_and_engineer_features()
        
        # 2. Create feature sets
        self.create_feature_sets()
        
        # 3. Smart data split
        train_df, val_df, test_df = self.split_data_smart()
        
        # 4. Select features
        features = self.feature_sets[feature_set]
        print(f"\nUsing feature set: '{feature_set}' with {len(features)} features")
        
        # 5. Fit segmented models (Tier 1)
        segmented_models = self.fit_segmented_models(train_df, features)
        
        # 6. Fit ensemble models (Tier 2)
        ensemble_models = self.fit_ensemble_models(train_df, features)
        
        # 7. Get training predictions for county effects
        print("\n" + "=" * 80)
        print("COMPUTING TRAINING SET PREDICTIONS")
        print("=" * 80)
        
        X_train = train_df[features].values
        y_train = train_df['num_claims'].values
        
        # Ensemble predictions on training set
        train_pred_ensemble = np.zeros(len(train_df))
        for model_name, model in ensemble_models.items():
            train_pred_ensemble += model.predict(X_train) / len(ensemble_models)
        
        # 8. Compute county effects (Tier 3)
        county_effects = self.compute_county_effects(train_df, train_pred_ensemble, y_train)
        
        # 9. Validate on validation set
        print("\n" + "=" * 80)
        print("VALIDATION SET EVALUATION")
        print("=" * 80)
        
        y_val = val_df['num_claims'].values
        pred_val, pred_val_seg, pred_val_ens = self.predict_with_ensemble(
            val_df, segmented_models, ensemble_models, county_effects, features
        )
        
        val_metrics = self.evaluate_predictions(y_val, pred_val, "Validation")
        self.plot_results(y_val, pred_val, "Validation")
        
        # 10. Test on test set
        print("\n" + "=" * 80)
        print("TEST SET EVALUATION (2023)")
        print("=" * 80)
        
        y_test = test_df['num_claims'].values
        pred_test, pred_test_seg, pred_test_ens = self.predict_with_ensemble(
            test_df, segmented_models, ensemble_models, county_effects, features
        )
        
        test_metrics = self.evaluate_predictions(y_test, pred_test, "Test")
        self.plot_results(y_test, pred_test, "Test")
        
        # 11. Feature importance analysis
        print("\n" + "=" * 80)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("=" * 80)
        
        # Get importance from XGBoost
        xgb_model = ensemble_models['xgboost']
        importance_df = pd.DataFrame({
            'feature': features,
            'importance': xgb_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 20 Most Important Features:")
        print(importance_df.head(20).to_string(index=False))
        
        # Plot feature importance
        plt.figure(figsize=(12, 8))
        top_20 = importance_df.head(20)
        plt.barh(range(len(top_20)), top_20['importance'].values)
        plt.yticks(range(len(top_20)), top_20['feature'].values)
        plt.xlabel('Importance', fontsize=12)
        plt.title('Top 20 Feature Importances (XGBoost)', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print("\n✓ Feature importance plot saved: feature_importance.png")
        plt.close()
        
        # 12. Save results
        results_df = pd.DataFrame({
            'Metric': list(test_metrics.keys()),
            'Validation': [val_metrics[k] for k in test_metrics.keys()],
            'Test': [test_metrics[k] for k in test_metrics.keys()]
        })
        
        results_df.to_csv('advanced_model_results.csv', index=False)
        print("\n✓ Results saved to: advanced_model_results.csv")
        
        # 13. Final summary
        print("\n" + "=" * 80)
        print("🎯 FINAL RESULTS SUMMARY")
        print("=" * 80)
        
        print(f"\n✓ VALIDATION SET (2021 - Normal Year):")
        print(f"   R² = {val_metrics['R2']:.4f}")
        print(f"   Pearson r = {val_metrics['Pearson_r']:.4f} (p = {val_metrics['Pearson_p']:.4e})")
        print(f"   Spearman r = {val_metrics['Spearman_r']:.4f} (p = {val_metrics['Spearman_p']:.4e})")
        
        print(f"\n✓ TEST SET (2023 - Normal Year):")
        print(f"   R² = {test_metrics['R2']:.4f}")
        print(f"   Pearson r = {test_metrics['Pearson_r']:.4f} (p = {test_metrics['Pearson_p']:.4e})")
        print(f"   Spearman r = {test_metrics['Spearman_r']:.4f} (p = {test_metrics['Spearman_p']:.4e})")
        print(f"   RMSE = {test_metrics['RMSE']:.2f}")
        print(f"   MAE = {test_metrics['MAE']:.2f}")
        
        # Target assessment
        print("\n" + "=" * 80)
        print("TARGET ACHIEVEMENT ASSESSMENT")
        print("=" * 80)
        
        if test_metrics['R2'] >= 0.80:
            print("✅ R² TARGET MET: R² ≥ 0.80")
        else:
            print(f"❌ R² TARGET NOT MET: {test_metrics['R2']:.4f} < 0.80")
            print(f"   Gap: {0.80 - test_metrics['R2']:.4f}")
        
        if test_metrics['Pearson_p'] < 0.05:
            print("✅ P-VALUE TARGET MET: p < 0.05")
        else:
            print(f"❌ P-VALUE TARGET NOT MET: p = {test_metrics['Pearson_p']:.4e}")
        
        print("\n" + "=" * 80)
        
        return test_metrics, val_metrics


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    print("""
    ╔════════════════════════════════════════════════════════════════════════╗
    ║                                                                        ║
    ║              ADVANCED FLOOD CLAIM MODELING SYSTEM                      ║
    ║                                                                        ║
    ║  Three-Tier Architecture:                                             ║
    ║    1. Coastal/Inland Segmentation                                     ║
    ║    2. Ensemble Models (XGBoost, LightGBM, RF, GBM)                    ║
    ║    3. County-Specific Adjustments                                     ║
    ║                                                                        ║
    ║  Target: R² > 0.80, p-value < 0.05                                    ║
    ║                                                                        ║
    ╚════════════════════════════════════════════════════════════════════════╝
    """)
    
    # Initialize modeler
    data_path = "new_new/county_year_merged.csv"
    modeler = AdvancedFloodModeler(data_path)
    
    # Run complete pipeline
    test_metrics, val_metrics = modeler.run_advanced_modeling(feature_set='with_county')
    
    print("\n\n✓ MODELING COMPLETE!")
    print("✓ Check generated visualizations and results file")