"""
Comprehensive Flood Claim Modeling Framework - MTFC Competition
Implements multiple model structures with cross-validation and sensitivity analysis
Customized for county_year_merged.csv dataset
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.families import Poisson, NegativeBinomial, Gamma, Tweedie
from statsmodels.discrete.discrete_model import NegativeBinomial as NBModel
import xgboost as xgb
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

# For hurdle models
from scipy.special import logsumexp
from statsmodels.discrete.discrete_model import Logit

class FloodClaimModeler:
    """
    Complete modeling framework for flood structural claims
    Customized for MTFC competition data
    """
    
    def __init__(self, data_path):
        """Initialize with data"""
        self.data_path = data_path
        self.df = None
        self.models = {}
        self.results = {}
        self.cv_results = {}
        self.sensitivity_results = {}
        
        # Define variable groups from your specification
        self.rain_vars = ['R1mm', 'R10mm', 'R20mm', 'R95pDAYS']
        
        self.flood_vars = [
            'CFLD_AFREQ', 'CFLD_EXP_AREA', 'CFLD_EXPB', 'CFLD_EXPP', 'CFLD_EXPPE', 
            'CFLD_EXPT', 'CFLD_HLRB', 'CFLD_HLRP', 'CFLD_HLRR', 'CFLD_EALB', 
            'CFLD_EALP', 'CFLD_EALPE', 'CFLD_EALT', 'CFLD_EALS', 'CFLD_EALR', 
            'CFLD_ALRB', 'CFLD_ALRP', 'CFLD_ALR_NPCTL', 'CFLD_RISKV', 'CFLD_RISKS', 
            'CFLD_RISKR', 'IFLD_EVNTS', 'IFLD_AFREQ', 'IFLD_EXP_AREA', 'IFLD_EXPB', 
            'IFLD_EXPP', 'IFLD_EXPPE', 'IFLD_EXPA', 'IFLD_EXPT', 'IFLD_HLRB', 
            'IFLD_HLRP', 'IFLD_HLRA', 'IFLD_HLRR', 'IFLD_EALB', 'IFLD_EALP', 
            'IFLD_EALPE', 'IFLD_EALA', 'IFLD_EALT', 'IFLD_EALS', 'IFLD_EALR', 
            'IFLD_ALRB', 'IFLD_ALRP', 'IFLD_ALRA', 'IFLD_ALR_NPCTL', 'IFLD_RISKV', 
            'IFLD_RISKS', 'IFLD_RISKR'
        ]
        
        self.demographics = ['population', 'AREA']
        self.temporal = ['year']
        self.target = 'num_claims'
        
    def load_and_preprocess_data(self):
        """Load and preprocess the dataset"""
        print("=" * 80)
        print("LOADING AND PREPROCESSING DATA")
        print("=" * 80)
        
        # Load data
        df = pd.read_csv(self.data_path, dtype={"GEOID": str})
        print(f"\nOriginal dataset shape: {df.shape}")
        print(f"Date range: {df['year'].min()} - {df['year'].max()}")
        print(f"Number of unique counties: {df['GEOID'].nunique()}")
        
        # Define exposure (log housing units)
        df['log_housing_units'] = np.log(df['housing_units'])
        
        # Handle missing values in flood/rain variables
        all_predictors = self.rain_vars + self.flood_vars + self.demographics
        for col in all_predictors:
            if col in df.columns:
                df[col] = df[col].fillna(0)
        
        # Store original data
        self.df_original = df.copy()
        self.df = df
        
        print(f"\nTarget variable ({self.target}) statistics:")
        print(f"  Mean: {df[self.target].mean():.2f}")
        print(f"  Median: {df[self.target].median():.2f}")
        print(f"  Std: {df[self.target].std():.2f}")
        print(f"  Max: {df[self.target].max():.0f}")
        print(f"  Overdispersion ratio: {df[self.target].var() / df[self.target].mean():.2f}")
        
        return df
    
    def engineer_features(self):
        """Feature engineering and variable selection"""
        print("\n" + "=" * 80)
        print("FEATURE ENGINEERING")
        print("=" * 80)
        
        df = self.df.copy()
        
        # 1. Population density
        df['pop_density'] = df['population'] / (df['AREA'] + 0.001)  # Add small constant to avoid division by zero
        df['log_pop_density'] = np.log1p(df['pop_density'])
        
        # 2. Composite flood risk scores
        # Coastal flood risk composite
        cfld_risk_cols = ['CFLD_RISKS', 'CFLD_RISKR', 'CFLD_RISKV']
        cfld_risk_available = [c for c in cfld_risk_cols if c in df.columns]
        if len(cfld_risk_available) > 0:
            df['cfld_composite'] = df[cfld_risk_available].mean(axis=1)
        else:
            df['cfld_composite'] = 0
        
        # Inland flood risk composite
        ifld_risk_cols = ['IFLD_RISKS', 'IFLD_RISKR', 'IFLD_RISKV']
        ifld_risk_available = [c for c in ifld_risk_cols if c in df.columns]
        if len(ifld_risk_available) > 0:
            df['ifld_composite'] = df[ifld_risk_available].mean(axis=1)
        else:
            df['ifld_composite'] = 0
        
        # Combined flood risk
        df['flood_risk_total'] = df['cfld_composite'] + df['ifld_composite']
        
        # 3. Extreme rainfall index
        # Use R20mm and R95pDAYS as they have highest correlation with claims
        df['extreme_rain_index'] = 0.6 * df['R20mm'] + 0.4 * df['R95pDAYS']
        
        # 4. Vulnerability index (exposure × hazard × elements at risk)
        df['vulnerability_index'] = (
            df['log_pop_density'] * 
            df['flood_risk_total'] * 
            df['extreme_rain_index']
        )
        df['vulnerability_index'] = df['vulnerability_index'].fillna(0)
        
        # 5. Temporal features
        df['year_centered'] = df['year'] - df['year'].min()
        df['year_squared'] = df['year_centered'] ** 2
        
        # Catastrophic years from your analysis
        cat_years = [2005, 2008, 2011, 2012, 2017, 2022]
        df['is_catastrophic_year'] = df['year'].isin(cat_years).astype(int)
        
        # Decade indicators
        df['decade'] = (df['year'] // 10) * 10
        
        # 6. Interaction terms
        df['cfld_rain_interact'] = df['cfld_composite'] * df['R20mm']
        df['ifld_rain_interact'] = df['ifld_composite'] * df['R20mm']
        df['flood_exposure_interact'] = df['flood_risk_total'] * df['CFLD_EXP_AREA']
        
        # 7. Expected annual loss features (important actuarial metrics)
        eal_cols = [c for c in df.columns if 'EAL' in c]
        if len(eal_cols) > 0:
            df['total_eal'] = df[eal_cols].sum(axis=1)
            df['log_total_eal'] = np.log1p(df['total_eal'])
        
        # 8. Frequency features
        freq_cols = [c for c in df.columns if 'AFREQ' in c or 'EVNTS' in c]
        if len(freq_cols) > 0:
            df['total_freq'] = df[freq_cols].sum(axis=1)
        
        # 9. Log transformations for skewed variables
        df['log_population'] = np.log1p(df['population'])
        df['log_area'] = np.log1p(df['AREA'])
        
        # Handle any infinite or NaN values
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(0)
        
        self.df = df
        
        print(f"\nEngineered features added. New dataset shape: {df.shape}")
        print("\nKey engineered features:")
        print("  - pop_density, log_pop_density")
        print("  - cfld_composite, ifld_composite, flood_risk_total")
        print("  - extreme_rain_index")
        print("  - vulnerability_index")
        print("  - temporal features (year_centered, is_catastrophic_year)")
        print("  - interaction terms (cfld_rain_interact, etc.)")
        
        return df
    
    def select_features_by_correlation(self, threshold=0.8):
        """
        Remove highly correlated features to avoid multicollinearity
        Based on your correlation analysis showing R1mm, R10mm, R20mm highly correlated
        """
        print("\n" + "=" * 80)
        print("FEATURE SELECTION - HANDLING MULTICOLLINEARITY")
        print("=" * 80)
        
        # Get all numeric predictor columns
        all_predictors = self.rain_vars + self.flood_vars + self.demographics
        available_predictors = [c for c in all_predictors if c in self.df.columns]
        
        # Add engineered features
        engineered_features = [
            'pop_density', 'log_pop_density', 'cfld_composite', 'ifld_composite',
            'flood_risk_total', 'extreme_rain_index', 'vulnerability_index',
            'year_centered', 'year_squared', 'is_catastrophic_year',
            'cfld_rain_interact', 'ifld_rain_interact', 'flood_exposure_interact'
        ]
        
        if 'total_eal' in self.df.columns:
            engineered_features.extend(['total_eal', 'log_total_eal'])
        if 'total_freq' in self.df.columns:
            engineered_features.append('total_freq')
        
        all_features = available_predictors + engineered_features
        available_features = [f for f in all_features if f in self.df.columns]
        
        # Calculate correlation matrix
        corr_matrix = self.df[available_features].corr().abs()
        
        # Find highly correlated pairs
        upper_tri = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        # Remove one feature from each highly correlated pair
        to_drop = []
        for column in upper_tri.columns:
            correlated_features = upper_tri.index[upper_tri[column] > threshold].tolist()
            if correlated_features:
                # Keep the feature with higher correlation to target
                target_corrs = self.df[[column] + correlated_features + [self.target]].corr()[self.target].abs()
                features_to_compare = [column] + correlated_features
                keep_feature = target_corrs[features_to_compare].idxmax()
                
                for feat in correlated_features:
                    if feat != keep_feature and feat not in to_drop:
                        to_drop.append(feat)
        
        print(f"\nRemoving {len(to_drop)} highly correlated features (threshold={threshold}):")
        for feat in to_drop:
            print(f"  - {feat}")
        
        # Create feature sets
        selected_features = [f for f in available_features if f not in to_drop]
        
        return selected_features
    
    def create_feature_sets(self):
        """Define different feature sets for modeling"""
        print("\n" + "=" * 80)
        print("CREATING FEATURE SETS")
        print("=" * 80)
        
        # Get all available features with multicollinearity handled
        all_selected = self.select_features_by_correlation(threshold=0.85)
        
        # Basic features - most important based on correlation analysis
        basic_features = [
            'housing_units', 'population', 'R20mm', 'R95pDAYS',
            'CFLD_RISKS', 'IFLD_RISKS', 'year_centered'
        ]
        basic_features = [f for f in basic_features if f in self.df.columns]
        
        # Extended features - add composite indicators
        extended_features = basic_features + [
            'pop_density', 'cfld_composite', 'ifld_composite',
            'extreme_rain_index', 'is_catastrophic_year'
        ]
        extended_features = [f for f in extended_features if f in self.df.columns]
        
        # Full features - all selected features including interactions
        full_features = [f for f in all_selected if f in self.df.columns]
        
        # Actuarial features - focus on risk and loss metrics
        actuarial_features = [
            'housing_units', 'population', 'CFLD_RISKS', 'CFLD_RISKR', 'CFLD_RISKV',
            'IFLD_RISKS', 'IFLD_RISKR', 'IFLD_RISKV', 'R20mm', 'R95pDAYS',
            'flood_risk_total', 'extreme_rain_index', 'year_centered', 
            'is_catastrophic_year'
        ]
        if 'total_eal' in self.df.columns:
            actuarial_features.append('log_total_eal')
        if 'total_freq' in self.df.columns:
            actuarial_features.append('total_freq')
        actuarial_features = [f for f in actuarial_features if f in self.df.columns]
        
        self.feature_sets = {
            'basic': basic_features,
            'extended': extended_features,
            'actuarial': actuarial_features,
            'full': full_features
        }
        
        print("\nFeature sets created:")
        for name, features in self.feature_sets.items():
            print(f"  {name}: {len(features)} features")
        
        return self.feature_sets
    
    def split_data(self, test_year=2023, validation_year=2022):
        """Time-based train/validation/test split"""
        print("\n" + "=" * 80)
        print("SPLITTING DATA")
        print("=" * 80)
        
        train_df = self.df[self.df['year'] < validation_year].copy()
        val_df = self.df[self.df['year'] == validation_year].copy()
        test_df = self.df[self.df['year'] >= test_year].copy()
        
        print(f"\nTrain set: {len(train_df)} observations ({train_df['year'].min()}-{train_df['year'].max()})")
        print(f"  Counties: {train_df['GEOID'].nunique()}")
        print(f"  Total claims: {train_df[self.target].sum():.0f}")
        
        print(f"\nValidation set: {len(val_df)} observations (year {validation_year})")
        print(f"  Counties: {val_df['GEOID'].nunique()}")
        print(f"  Total claims: {val_df[self.target].sum():.0f}")
        
        print(f"\nTest set: {len(test_df)} observations (year {test_year})")
        print(f"  Counties: {test_df['GEOID'].nunique()}")
        print(f"  Total claims: {test_df[self.target].sum():.0f}")
        
        return train_df, val_df, test_df
    
    # ========================================================================
    # MODEL 1: NEGATIVE BINOMIAL REGRESSION
    # ========================================================================
    
    def fit_negative_binomial(self, train_df, features, offset=True, verbose=True):
        """Fit Negative Binomial GLM"""
        if verbose:
            print("\n" + "=" * 80)
            print("MODEL 1: NEGATIVE BINOMIAL REGRESSION")
            print("=" * 80)
        
        X = train_df[features].copy()
        y = train_df[self.target].copy()
        
        # Add constant
        X = sm.add_constant(X)
        
        # Add offset (log of housing units)
        if offset and 'housing_units' in train_df.columns:
            exposure = train_df['housing_units'].values
            exposure = np.maximum(exposure, 1)  # Avoid log(0)
        else:
            exposure = np.ones(len(train_df))
        
        try:
            # Fit negative binomial model
            model = sm.GLM(y, X, family=NegativeBinomial(), 
                          offset=np.log(exposure))
            result = model.fit()
            
            if verbose:
                print("\nModel Summary:")
                print(f"  Deviance: {result.deviance:.2f}")
                print(f"  AIC: {result.aic:.2f}")
                print(f"  BIC: {result.bic:.2f}")
                print(f"\nTop 10 coefficients (by magnitude):")
                coef_df = pd.DataFrame({
                    'coefficient': result.params,
                    'abs_coef': np.abs(result.params)
                }).sort_values('abs_coef', ascending=False).head(10)
                print(coef_df[['coefficient']])
            
            return result, model
        
        except Exception as e:
            print(f"Error fitting Negative Binomial: {e}")
            return None, None
    
    # ========================================================================
    # MODEL 2: TWO-PART HURDLE MODEL
    # ========================================================================
    
    def fit_hurdle_model(self, train_df, features, threshold=50, verbose=True):
        """Fit two-part hurdle model"""
        if verbose:
            print("\n" + "=" * 80)
            print(f"MODEL 2: HURDLE MODEL (threshold={threshold})")
            print("=" * 80)
        
        # Part 1: Logistic regression for occurrence (claims > threshold)
        if verbose:
            print("\nPart 1: Logistic Regression (Occurrence)")
            print("-" * 40)
        
        train_df_copy = train_df.copy()
        train_df_copy['high_claims'] = (train_df_copy[self.target] > threshold).astype(int)
        
        X_logit = train_df_copy[features].copy()
        X_logit = sm.add_constant(X_logit)
        y_logit = train_df_copy['high_claims']
        
        try:
            logit_model = Logit(y_logit, X_logit)
            logit_result = logit_model.fit(disp=0)
            
            if verbose:
                print(f"  Pseudo R²: {logit_result.prsquared:.4f}")
                print(f"  AIC: {logit_result.aic:.2f}")
            
        except Exception as e:
            print(f"Error in logistic regression: {e}")
            logit_result = None
        
        # Part 2: Gamma GLM for severity (claims | claims > threshold)
        if verbose:
            print("\nPart 2: Gamma GLM (Severity)")
            print("-" * 40)
        
        severe_df = train_df_copy[train_df_copy[self.target] > threshold].copy()
        
        if len(severe_df) > 50:
            X_gamma = severe_df[features].copy()
            X_gamma = sm.add_constant(X_gamma)
            y_gamma = severe_df[self.target]
            
            try:
                gamma_model = sm.GLM(y_gamma, X_gamma, family=Gamma(link=sm.families.links.Log()))
                gamma_result = gamma_model.fit()
                
                if verbose:
                    print(f"  Deviance: {gamma_result.deviance:.2f}")
                    print(f"  AIC: {gamma_result.aic:.2f}")
                
            except Exception as e:
                print(f"Error in Gamma GLM: {e}")
                gamma_result = None
        else:
            if verbose:
                print(f"Not enough severe events ({len(severe_df)}) for Gamma model")
            gamma_result = None
        
        return {'logit': logit_result, 'gamma': gamma_result, 'threshold': threshold}
    
    # ========================================================================
    # MODEL 3: POISSON REGRESSION (BASELINE)
    # ========================================================================
    
    def fit_poisson(self, train_df, features, offset=True, verbose=True):
        """Fit Poisson GLM as baseline"""
        if verbose:
            print("\n" + "=" * 80)
            print("MODEL 3: POISSON REGRESSION (BASELINE)")
            print("=" * 80)
        
        X = train_df[features].copy()
        y = train_df[self.target].copy()
        X = sm.add_constant(X)
        
        if offset and 'housing_units' in train_df.columns:
            exposure = np.maximum(train_df['housing_units'].values, 1)
        else:
            exposure = np.ones(len(train_df))
        
        try:
            model = sm.GLM(y, X, family=Poisson(), offset=np.log(exposure))
            result = model.fit()
            
            if verbose:
                print("\nPoisson Model Summary:")
                print(f"  Deviance: {result.deviance:.2f}")
                print(f"  Pearson chi2: {result.pearson_chi2:.2f}")
                print(f"  Overdispersion: {result.pearson_chi2 / result.df_resid:.2f}")
                print(f"  AIC: {result.aic:.2f}")
            
            return result, model
            
        except Exception as e:
            print(f"Error fitting Poisson: {e}")
            return None, None
    
    # ========================================================================
    # MODEL 4: XGBOOST WITH POISSON DEVIANCE
    # ========================================================================
    
    def fit_xgboost(self, train_df, features, params=None, verbose=True):
        """Fit XGBoost with Poisson objective"""
        if verbose:
            print("\n" + "=" * 80)
            print("MODEL 4: XGBOOST (POISSON DEVIANCE)")
            print("=" * 80)
        
        X_train = train_df[features].values
        y_train = train_df[self.target].values
        
        if params is None:
            params = {
                'objective': 'count:poisson',
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 200,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'min_child_weight': 5,
                'gamma': 0.1,
                'random_state': 42,
                'n_jobs': -1
            }
        
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, verbose=False)
        
        # Feature importance
        if verbose:
            print("\nTop 10 Feature Importances:")
            importance_df = pd.DataFrame({
                'feature': features,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            print(importance_df.head(10).to_string(index=False))
        
        return model
    
    # ========================================================================
    # MODEL 5: TWEEDIE GLM
    # ========================================================================
    
    def fit_tweedie(self, train_df, features, offset=True, verbose=True):
        """Fit Tweedie GLM (compound Poisson-Gamma)"""
        if verbose:
            print("\n" + "=" * 80)
            print("MODEL 5: TWEEDIE GLM")
            print("=" * 80)
        
        X = train_df[features].copy()
        y = train_df[self.target].copy()
        X = sm.add_constant(X)
        
        if offset and 'housing_units' in train_df.columns:
            exposure = np.maximum(train_df['housing_units'].values, 1)
        else:
            exposure = np.ones(len(train_df))
        
        try:
            # Tweedie with power parameter between 1 and 2
            model = sm.GLM(y, X, family=Tweedie(var_power=1.5, link=sm.families.links.Log()),
                          offset=np.log(exposure))
            result = model.fit()
            
            if verbose:
                print("\nTweedie Model Summary:")
                print(f"  Deviance: {result.deviance:.2f}")
                print(f"  AIC: {result.aic:.2f}")
                print(f"  BIC: {result.bic:.2f}")
            
            return result, model
            
        except Exception as e:
            print(f"Error fitting Tweedie: {e}")
            return None, None
    
    # ========================================================================
    # PREDICTION HELPER
    # ========================================================================
    
    def _predict_model(self, model_result, model_type, test_df, features):
        """Helper to make predictions for different model types"""
        
        if model_type in ['NegBin', 'Poisson', 'Tweedie']:
            X_test = sm.add_constant(test_df[features])
            if 'const' not in X_test.columns:
                X_test.insert(0, 'const', 1)
            exposure = np.maximum(test_df['housing_units'].values, 1)
            return model_result.predict(X_test, offset=np.log(exposure))
        
        elif model_type == 'XGBoost':
            X_test = test_df[features].values
            return model_result.predict(X_test)
        
        elif model_type == 'Hurdle':
            if model_result['logit'] is None or model_result['gamma'] is None:
                return np.zeros(len(test_df))
            
            X_test = sm.add_constant(test_df[features])
            if 'const' not in X_test.columns:
                X_test.insert(0, 'const', 1)
            
            # Predict occurrence probability
            prob_occurrence = model_result['logit'].predict(X_test)
            
            # Predict severity
            pred_severity = model_result['gamma'].predict(X_test)
            
            # Combined prediction
            return prob_occurrence * pred_severity
        
        else:
            return np.zeros(len(test_df))
    
    # ========================================================================
    # CROSS-VALIDATION
    # ========================================================================
    
    def cross_validate_models(self, feature_set='actuarial', n_folds=5):
        """Perform time-series cross-validation on all models"""
        print("\n" + "=" * 80)
        print("CROSS-VALIDATION (Time Series Split)")
        print("=" * 80)
        
        # Use TimeSeriesSplit for temporal data
        tscv = TimeSeriesSplit(n_splits=n_folds)
        
        features = self.feature_sets[feature_set]
        print(f"\nUsing feature set: {feature_set} ({len(features)} features)")
        
        cv_results = {
            'NegBin': {'rmse': [], 'mae': [], 'r2': []},
            'Poisson': {'rmse': [], 'mae': [], 'r2': []},
            'XGBoost': {'rmse': [], 'mae': [], 'r2': []},
            'Hurdle': {'rmse': [], 'mae': [], 'r2': []},
            'Tweedie': {'rmse': [], 'mae': [], 'r2': []}
        }
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(self.df)):
            print(f"\nFold {fold + 1}/{n_folds}")
            print("-" * 40)
            
            train_fold = self.df.iloc[train_idx].copy()
            val_fold = self.df.iloc[val_idx].copy()
            
            print(f"  Train: years {train_fold['year'].min()}-{train_fold['year'].max()}")
            print(f"  Val: years {val_fold['year'].min()}-{val_fold['year'].max()}")
            
            y_val = val_fold[self.target].values
            
            # Negative Binomial
            try:
                nb_result, _ = self.fit_negative_binomial(train_fold, features, offset=True, verbose=False)
                if nb_result:
                    pred_nb = self._predict_model(nb_result, 'NegBin', val_fold, features)
                    cv_results['NegBin']['rmse'].append(np.sqrt(mean_squared_error(y_val, pred_nb)))
                    cv_results['NegBin']['mae'].append(mean_absolute_error(y_val, pred_nb))
                    cv_results['NegBin']['r2'].append(r2_score(y_val, pred_nb))
            except Exception as e:
                print(f"  NegBin error: {e}")
            
            # Poisson
            try:
                pois_result, _ = self.fit_poisson(train_fold, features, offset=True, verbose=False)
                if pois_result:
                    pred_pois = self._predict_model(pois_result, 'Poisson', val_fold, features)
                    cv_results['Poisson']['rmse'].append(np.sqrt(mean_squared_error(y_val, pred_pois)))
                    cv_results['Poisson']['mae'].append(mean_absolute_error(y_val, pred_pois))
                    cv_results['Poisson']['r2'].append(r2_score(y_val, pred_pois))
            except Exception as e:
                print(f"  Poisson error: {e}")
            
            # XGBoost
            try:
                xgb_model = self.fit_xgboost(train_fold, features, verbose=False)
                pred_xgb = self._predict_model(xgb_model, 'XGBoost', val_fold, features)
                cv_results['XGBoost']['rmse'].append(np.sqrt(mean_squared_error(y_val, pred_xgb)))
                cv_results['XGBoost']['mae'].append(mean_absolute_error(y_val, pred_xgb))
                cv_results['XGBoost']['r2'].append(r2_score(y_val, pred_xgb))
            except Exception as e:
                print(f"  XGBoost error: {e}")
            
            # Hurdle Model
            try:
                hurdle_models = self.fit_hurdle_model(train_fold, features, threshold=50, verbose=False)
                if hurdle_models['logit'] and hurdle_models['gamma']:
                    pred_hurdle = self._predict_model(hurdle_models, 'Hurdle', val_fold, features)
                    cv_results['Hurdle']['rmse'].append(np.sqrt(mean_squared_error(y_val, pred_hurdle)))
                    cv_results['Hurdle']['mae'].append(mean_absolute_error(y_val, pred_hurdle))
                    cv_results['Hurdle']['r2'].append(r2_score(y_val, pred_hurdle))
            except Exception as e:
                print(f"  Hurdle error: {e}")
            
            # Tweedie
            try:
                tweedie_result, _ = self.fit_tweedie(train_fold, features, offset=True, verbose=False)
                if tweedie_result:
                    pred_tweedie = self._predict_model(tweedie_result, 'Tweedie', val_fold, features)
                    cv_results['Tweedie']['rmse'].append(np.sqrt(mean_squared_error(y_val, pred_tweedie)))
                    cv_results['Tweedie']['mae'].append(mean_absolute_error(y_val, pred_tweedie))
                    cv_results['Tweedie']['r2'].append(r2_score(y_val, pred_tweedie))
            except Exception as e:
                print(f"  Tweedie error: {e}")
        
        # Summarize CV results
        print("\n" + "=" * 80)
        print("CROSS-VALIDATION RESULTS SUMMARY")
        print("=" * 80)
        
        cv_summary = {}
        for model_name, metrics in cv_results.items():
            if len(metrics['rmse']) > 0:
                cv_summary[model_name] = {
                    'Mean RMSE': np.mean(metrics['rmse']),
                    'Std RMSE': np.std(metrics['rmse']),
                    'Mean MAE': np.mean(metrics['mae']),
                    'Std MAE': np.std(metrics['mae']),
                    'Mean R²': np.mean(metrics['r2']),
                    'Std R²': np.std(metrics['r2'])
                }
        
        cv_df = pd.DataFrame(cv_summary).T
        cv_df = cv_df.sort_values('Mean RMSE')
        print("\n", cv_df.round(4))
        
        self.cv_results = cv_results
        self.cv_summary = cv_df
        
        return cv_df
    
    # ========================================================================
    # SENSITIVITY ANALYSIS
    # ========================================================================
    
    def sensitivity_analysis(self, model_result, model_type, features, test_df, n_top=10):
        """
        Perform sensitivity analysis by perturbing each feature
        """
        print("\n" + "=" * 80)
        print(f"SENSITIVITY ANALYSIS: {model_type}")
        print("=" * 80)
        
        baseline_pred = self._predict_model(model_result, model_type, test_df, features)
        baseline_mean = baseline_pred.mean()
        
        sensitivity_results = {}
        perturbations = [-20, -10, 10, 20]  # Percentage changes
        
        print(f"\nBaseline mean prediction: {baseline_mean:.2f}")
        print(f"\nAnalyzing {len(features)} features...")
        
        for i, feature in enumerate(features):
            if (i + 1) % 10 == 0:
                print(f"  Processed {i+1}/{len(features)} features...")
            
            feature_sensitivity = {}
            
            for pct in perturbations:
                test_perturbed = test_df.copy()
                
                # Perturb feature
                original_values = test_perturbed[feature].values
                test_perturbed[feature] = original_values * (1 + pct/100)
                
                # Predict with perturbed feature
                try:
                    perturbed_pred = self._predict_model(model_result, model_type, test_perturbed, features)
                    
                    # Calculate change in predictions
                    if baseline_mean > 0:
                        pred_change = ((perturbed_pred.mean() - baseline_mean) / baseline_mean) * 100
                    else:
                        pred_change = 0
                    
                    feature_sensitivity[f'{pct:+d}%'] = pred_change
                except:
                    feature_sensitivity[f'{pct:+d}%'] = 0
                
            sensitivity_results[feature] = feature_sensitivity
        
        # Create sensitivity dataframe
        sens_df = pd.DataFrame(sensitivity_results).T
        
        # Show top sensitive features
        sens_df['max_impact'] = sens_df.abs().max(axis=1)
        top_sens = sens_df.nlargest(n_top, 'max_impact')
        
        print(f"\nTop {n_top} Most Sensitive Features:")
        print("=" * 60)
        for feat in top_sens.index:
            print(f"\n{feat}:")
            for pct in perturbations:
                change = sens_df.loc[feat, f'{pct:+d}%']
                print(f"  {pct:+3d}% → {change:+6.2f}% change in claims")
        
        # Plot top sensitive features
        self._plot_sensitivity(top_sens.drop('max_impact', axis=1), model_type)
        
        return sens_df
    
    def _plot_sensitivity(self, sens_df, model_type):
        """Plot sensitivity analysis results"""
        
        plt.figure(figsize=(12, max(8, len(sens_df) * 0.4)))
        
        # Create heatmap
        sns.heatmap(sens_df, annot=True, fmt='.1f', cmap='RdBu_r', 
                   center=0, cbar_kws={'label': '% Change in Predictions'},
                   linewidths=0.5)
        
        plt.title(f'Sensitivity Analysis: {model_type}\nTop Most Influential Features', 
                 fontsize=14, fontweight='bold')
        plt.xlabel('Feature Perturbation (%)', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'sensitivity_{model_type}.png', dpi=300, bbox_inches='tight')
        print(f"\nSensitivity plot saved: sensitivity_{model_type}.png")
        plt.close()
    
    # ========================================================================
    # MODEL COMPARISON AND EVALUATION
    # ========================================================================
    
    def evaluate_models(self, test_df, features):
        """Evaluate all models on test set"""
        print("\n" + "=" * 80)
        print("FINAL MODEL EVALUATION ON TEST SET")
        print("=" * 80)
        
        y_test = test_df[self.target].values
        
        results_summary = {}
        predictions_dict = {}
        
        # Evaluate each model
        for model_name, model_result in self.models.items():
            if model_result is None:
                continue
                
            print(f"\n{model_name}:")
            print("-" * 40)
            
            try:
                predictions = self._predict_model(model_result, model_name, test_df, features)
                predictions_dict[model_name] = predictions
                
                rmse = np.sqrt(mean_squared_error(y_test, predictions))
                mae = mean_absolute_error(y_test, predictions)
                r2 = r2_score(y_test, predictions)
                
                # Calculate additional metrics
                # MAPE (avoid division by zero)
                mape = np.mean(np.abs((y_test - predictions) / (y_test + 1))) * 100
                
                # Median Absolute Error
                medae = np.median(np.abs(y_test - predictions))
                
                # Pearson correlation
                correlation = np.corrcoef(y_test, predictions)[0, 1]
                
                # Mean Absolute Percentage Error for non-zero actual values
                non_zero_mask = y_test > 0
                if non_zero_mask.sum() > 0:
                    mape_nonzero = np.mean(np.abs((y_test[non_zero_mask] - predictions[non_zero_mask]) / 
                                                   y_test[non_zero_mask])) * 100
                else:
                    mape_nonzero = np.nan
                
                results_summary[model_name] = {
                    'RMSE': rmse,
                    'MAE': mae,
                    'MedAE': medae,
                    'MAPE': mape,
                    'MAPE_nonzero': mape_nonzero,
                    'R²': r2,
                    'Correlation': correlation,
                    'Mean_Pred': predictions.mean(),
                    'Mean_Actual': y_test.mean()
                }
                
                print(f"  RMSE: {rmse:.2f}")
                print(f"  MAE: {mae:.2f}")
                print(f"  Median AE: {medae:.2f}")
                print(f"  MAPE: {mape:.2f}%")
                print(f"  R²: {r2:.4f}")
                print(f"  Correlation: {correlation:.4f}")
                print(f"  Mean prediction: {predictions.mean():.2f}")
                print(f"  Mean actual: {y_test.mean():.2f}")
                
            except Exception as e:
                print(f"Error evaluating {model_name}: {e}")
        
        # Create comparison dataframe
        results_df = pd.DataFrame(results_summary).T
        results_df = results_df.sort_values('RMSE')
        
        print("\n" + "=" * 80)
        print("MODEL COMPARISON SUMMARY (Sorted by RMSE)")
        print("=" * 80)
        print("\n", results_df.round(3))
        
        # Plot comparison
        self._plot_model_comparison(results_df)
        
        # Plot actual vs predicted for top 3 models
        self._plot_actual_vs_predicted(y_test, predictions_dict, results_df)
        
        return results_df
    
    def _plot_model_comparison(self, results_df):
        """Plot model comparison"""
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        metrics = ['RMSE', 'MAE', 'MedAE', 'MAPE', 'R²', 'Correlation']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx // 3, idx % 3]
            
            if metric not in results_df.columns:
                continue
            
            data = results_df[metric].sort_values(ascending=(metric not in ['R²', 'Correlation']))
            colors = plt.cm.viridis(np.linspace(0, 1, len(data)))
            
            bars = ax.barh(range(len(data)), data.values, color=colors)
            ax.set_yticks(range(len(data)))
            ax.set_yticklabels(data.index)
            ax.set_xlabel(metric, fontsize=11)
            ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
            
            # Add value labels
            for i, (bar, val) in enumerate(zip(bars, data.values)):
                ax.text(val, i, f' {val:.3f}', va='center', fontsize=9)
        
        plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        print("\nModel comparison plot saved: model_comparison.png")
        plt.close()
    
    def _plot_actual_vs_predicted(self, y_test, predictions_dict, results_df):
        """Plot actual vs predicted for top models"""
        
        top_models = results_df.head(3).index.tolist()
        
        fig, axes = plt.subplots(1, len(top_models), figsize=(6*len(top_models), 5))
        if len(top_models) == 1:
            axes = [axes]
        
        for idx, model_name in enumerate(top_models):
            if model_name not in predictions_dict:
                continue
            
            predictions = predictions_dict[model_name]
            
            ax = axes[idx]
            
            # Scatter plot
            ax.scatter(y_test, predictions, alpha=0.5, s=20)
            
            # Perfect prediction line
            max_val = max(y_test.max(), predictions.max())
            ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
            
            # Calculate R²
            r2 = results_df.loc[model_name, 'R²']
            rmse = results_df.loc[model_name, 'RMSE']
            
            ax.set_xlabel('Actual Claims', fontsize=11)
            ax.set_ylabel('Predicted Claims', fontsize=11)
            ax.set_title(f'{model_name}\nR² = {r2:.4f}, RMSE = {rmse:.2f}', 
                        fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('actual_vs_predicted.png', dpi=300, bbox_inches='tight')
        print("Actual vs Predicted plot saved: actual_vs_predicted.png")
        plt.close()
    
    def plot_residual_diagnostics(self, model_result, model_type, test_df, features):
        """Plot residual diagnostics"""
        
        y_test = test_df[self.target].values
        predictions = self._predict_model(model_result, model_type, test_df, features)
        residuals = y_test - predictions
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Residuals vs Fitted
        axes[0, 0].scatter(predictions, residuals, alpha=0.5, s=20)
        axes[0, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0, 0].set_xlabel('Fitted Values')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].set_title('Residuals vs Fitted')
        axes[0, 0].grid(alpha=0.3)
        
        # 2. Q-Q Plot
        stats.probplot(residuals, dist="norm", plot=axes[0, 1])
        axes[0, 1].set_title('Q-Q Plot')
        axes[0, 1].grid(alpha=0.3)
        
        # 3. Scale-Location
        standardized_residuals = residuals / (np.std(residuals) + 1e-10)
        axes[1, 0].scatter(predictions, np.sqrt(np.abs(standardized_residuals)), alpha=0.5, s=20)
        axes[1, 0].set_xlabel('Fitted Values')
        axes[1, 0].set_ylabel('√|Standardized Residuals|')
        axes[1, 0].set_title('Scale-Location')
        axes[1, 0].grid(alpha=0.3)
        
        # 4. Residuals histogram
        axes[1, 1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        axes[1, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[1, 1].set_xlabel('Residuals')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Residuals Distribution')
        axes[1, 1].grid(alpha=0.3)
        
        plt.suptitle(f'Residual Diagnostics: {model_type}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'diagnostics_{model_type}.png', dpi=300, bbox_inches='tight')
        print(f"\nDiagnostic plots saved: diagnostics_{model_type}.png")
        plt.close()
    
    # ========================================================================
    # MAIN PIPELINE
    # ========================================================================
    
    def run_complete_analysis(self, feature_set='actuarial'):
        """Run complete modeling pipeline"""
        
        print("\n" + "=" * 80)
        print("FLOOD CLAIM MODELING - COMPLETE ANALYSIS PIPELINE")
        print("MTFC Competition - Structural Claim Count Prediction")
        print("=" * 80)
        
        # 1. Load and preprocess data
        self.load_and_preprocess_data()
        
        # 2. Engineer features
        self.engineer_features()
        
        # 3. Create feature sets
        self.create_feature_sets()
        
        # 4. Split data
        train_df, val_df, test_df = self.split_data(test_year=2023, validation_year=2022)
        
        # Select features
        features = self.feature_sets[feature_set]
        print(f"\n\nUsing feature set: '{feature_set}' with {len(features)} features")
        
        # 5. Fit all models on training data
        print("\n" + "=" * 80)
        print("FITTING ALL MODELS ON TRAINING DATA")
        print("=" * 80)
        
        # Model 1: Negative Binomial
        nb_result, _ = self.fit_negative_binomial(train_df, features)
        if nb_result:
            self.models['NegBin'] = nb_result
        
        # Model 2: Hurdle
        hurdle_result = self.fit_hurdle_model(train_df, features, threshold=50)
        if hurdle_result['logit'] and hurdle_result['gamma']:
            self.models['Hurdle'] = hurdle_result
        
        # Model 3: Poisson
        pois_result, _ = self.fit_poisson(train_df, features)
        if pois_result:
            self.models['Poisson'] = pois_result
        
        # Model 4: XGBoost
        xgb_model = self.fit_xgboost(train_df, features)
        self.models['XGBoost'] = xgb_model
        
        # Model 5: Tweedie
        tweedie_result, _ = self.fit_tweedie(train_df, features)
        if tweedie_result:
            self.models['Tweedie'] = tweedie_result
        
        # 6. Cross-validation (use validation set approach instead of CV for speed)
        print("\n" + "=" * 80)
        print("VALIDATION SET EVALUATION")
        print("=" * 80)
        
        val_results = {}
        y_val = val_df[self.target].values
        
        for model_name, model_result in self.models.items():
            try:
                pred_val = self._predict_model(model_result, model_name, val_df, features)
                val_rmse = np.sqrt(mean_squared_error(y_val, pred_val))
                val_mae = mean_absolute_error(y_val, pred_val)
                val_r2 = r2_score(y_val, pred_val)
                
                val_results[model_name] = {
                    'Val_RMSE': val_rmse,
                    'Val_MAE': val_mae,
                    'Val_R²': val_r2
                }
                
                print(f"{model_name}: RMSE={val_rmse:.2f}, MAE={val_mae:.2f}, R²={val_r2:.4f}")
            except Exception as e:
                print(f"{model_name} validation error: {e}")
        
        # 7. Evaluate on test set
        results_df = self.evaluate_models(test_df, features)
        
        # 8. Sensitivity analysis for top 3 models
        print("\n" + "=" * 80)
        print("PERFORMING SENSITIVITY ANALYSIS ON TOP 3 MODELS")
        print("=" * 80)
        
        top_models = results_df.head(3).index.tolist()
        
        for model_name in top_models:
            if model_name in self.models:
                try:
                    sens_df = self.sensitivity_analysis(
                        self.models[model_name], 
                        model_name, 
                        features, 
                        test_df,
                        n_top=10
                    )
                    self.sensitivity_results[model_name] = sens_df
                    
                    # Save sensitivity results
                    sens_df.to_csv(f'sensitivity_{model_name}.csv')
                    print(f"Sensitivity results saved: sensitivity_{model_name}.csv")
                except Exception as e:
                    print(f"Error in sensitivity analysis for {model_name}: {e}")
        
        # 9. Residual diagnostics for best model
        best_model_name = results_df.index[0]
        print(f"\n\nGenerating diagnostics for best model: {best_model_name}")
        try:
            self.plot_residual_diagnostics(
                self.models[best_model_name],
                best_model_name,
                test_df,
                features
            )
        except Exception as e:
            print(f"Error in diagnostics: {e}")
        
        # 10. Final summary
        print("\n" + "=" * 80)
        print("ANALYSIS COMPLETE!")
        print("=" * 80)
        print(f"\nBest performing model: {best_model_name}")
        print(f"Test RMSE: {results_df.loc[best_model_name, 'RMSE']:.2f}")
        print(f"Test MAE: {results_df.loc[best_model_name, 'MAE']:.2f}")
        print(f"Test R²: {results_df.loc[best_model_name, 'R²']:.4f}")
        
        print("\n\nGenerated outputs:")
        print("  - model_comparison.png")
        print("  - actual_vs_predicted.png")
        print("  - sensitivity_*.png (for top 3 models)")
        print("  - sensitivity_*.csv (for top 3 models)")
        print("  - diagnostics_*.png (for best model)")
        print("  - model_evaluation_results.csv")
        
        # Save results
        results_df.to_csv('model_evaluation_results.csv')
        print("\nFinal results saved to: model_evaluation_results.csv")
        
        return results_df


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    print("""
    ╔════════════════════════════════════════════════════════════════════════╗
    ║                                                                        ║
    ║         FLOOD STRUCTURAL CLAIMS MODELING - MTFC COMPETITION           ║
    ║                                                                        ║
    ║  Comprehensive framework implementing multiple mathematical models    ║
    ║  with cross-validation and sensitivity analysis                       ║
    ║                                                                        ║
    ╚════════════════════════════════════════════════════════════════════════╝
    """)
    
    # Initialize modeler with your data
    data_path = "new_new/county_year_merged.csv"
    
    modeler = FloodClaimModeler(data_path)
    
    # Run complete analysis
    # You can choose: 'basic', 'extended', 'actuarial', or 'full'
    final_results = modeler.run_complete_analysis(feature_set='actuarial')
    
    print("\n\n✓ All analyses complete!")
    print("✓ Check the generated PNG files and CSV outputs")
    print("✓ Best model results are in model_evaluation_results.csv")