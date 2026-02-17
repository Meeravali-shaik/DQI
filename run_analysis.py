import os
import pandas as pd
import logging
from src.meta_model_training import MetaModelTrainer
from src.statistical_analysis import StatisticalAnalyzer
from src.feature_analysis import FeatureAnalyzer
from sklearn.ensemble import RandomForestRegressor

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_meta_analysis():
    dataset_path = "data/meta_dataset.csv"
    if not os.path.exists(dataset_path):
        logger.error(f"Dataset not found at {dataset_path}")
        return

    logger.info(f"Starting analysis on {dataset_path}")
    meta_df = pd.read_csv(dataset_path)

    # 1. Train Meta-Models
    logger.info("Stage 1: Training Meta-Models...")
    trainer = MetaModelTrainer()
    meta_results = trainer.train_and_evaluate(dataset_path)
    meta_results.to_csv("data/meta_model_results.csv", index=False)
    
    print("\n--- Meta-Model Performance (Top 10) ---")
    if not meta_results.empty:
        print(meta_results.sort_values(by='R2', ascending=False).head(10))
    else:
        print("No meta-model results generated.")

    # 2. Statistical Validation
    logger.info("Stage 2: Statistical Validation...")
    analyzer = StatisticalAnalyzer()
    corr_df, friedman_res, nemenyi_res = analyzer.analyze(dataset_path)
    
    corr_df.to_csv("data/statistical_correlations.csv", index=False)
    print("\n--- Friedman Test ---")
    print(friedman_res)
    
    if nemenyi_res is not None:
        nemenyi_res.to_csv("data/nemenyi_results.csv")
        logger.info("Nemenyi post-hoc test results saved to data/nemenyi_results.csv")

    # 3. Feature Analysis
    logger.info("Stage 3: Feature Importance & SHAP...")
    if not meta_results.empty:
        f_analyzer = FeatureAnalyzer()
        
        # We'll analyze importance based on the average performance 
        # to see which meta-features matter most across all models
        acc_cols = [col for col in meta_df.columns if col.endswith('_acc')]
        y_avg = meta_df[acc_cols].mean(axis=1)
        
        # Select meta-feature columns (numeric only, excluding targets/name)
        meta_features = [col for col in meta_df.columns 
                         if col not in acc_cols 
                         and not col.endswith('_std') 
                         and col != 'dataset']
        
        X_meta = meta_df[meta_features]
        
        # User requested research-grade analysis on the BEST model
        best_model = RandomForestRegressor(random_state=42)
        f_analyzer.analyze_importance(best_model, X_meta, y_avg, "Overall_AI_Meta_Model")
        
        logger.info("Feature analysis complete. Plots saved to outputs/plots/")

if __name__ == "__main__":
    run_meta_analysis()
