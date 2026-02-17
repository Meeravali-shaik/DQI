import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
import logging

logger = logging.getLogger(__name__)

class MetaModelTrainer:
    def __init__(self):
        self.meta_models = {
            'RF': RandomForestRegressor(random_state=42),
            'XGB': XGBRegressor(random_state=42),
            'GBR': GradientBoostingRegressor(random_state=42),
            'SVR': SVR(),
            'Ridge': Ridge()
        }

    def train_and_evaluate(self, meta_dataset_path="data/meta_dataset.csv"):
        df = pd.read_csv(meta_dataset_path)
        
        # Identify meta-features and targets
        # Targets are columns ending in _acc
        targets = [col for col in df.columns if col.endswith('_acc')]
        # Meta-features are columns that are NOT dataset, nor end in _acc or _std
        meta_features = [col for col in df.columns if col not in targets and not col.endswith('_std') and col != 'dataset']
        
        X = df[meta_features]
        
        overall_results = []
        
        for target in targets:
            y = df[target]
            logger.info(f"Training meta-models for target: {target}")
            
            for mm_name, model in self.meta_models.items():
                cv = KFold(n_splits=min(5, len(df)), shuffle=True, random_state=42)
                scoring = {
                    'r2': 'r2',
                    'mae': 'neg_mean_absolute_error',
                    'mse': 'neg_mean_squared_error'
                }
                
                # Check for NaNs and drop
                valid_idx = y.notna()
                if not valid_idx.all():
                    X_valid = X[valid_idx]
                    y_valid = y[valid_idx]
                else:
                    X_valid = X
                    y_valid = y

                if len(X_valid) < 5:
                    logger.warning(f"Not enough samples to train meta-model for {target}")
                    continue

                scores = cross_validate(model, X_valid, y_valid, cv=cv, scoring=scoring)
                
                res = {
                    'target_model': target.replace('_acc', ''),
                    'meta_model': mm_name,
                    'R2': np.mean(scores['test_r2']),
                    'MAE': -np.mean(scores['test_mae']),
                    'RMSE': np.sqrt(-np.mean(scores['test_mse']))
                }
                overall_results.append(res)
        
        results_df = pd.DataFrame(overall_results)
        return results_df

if __name__ == "__main__":
    # This would be called from main.py
    pass
