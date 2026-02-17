import os
import pandas as pd
import logging
from src.data_loader import DataLoader
from src.meta_features import MetaFeatureExtractor
from src.benchmark_models import Benchmarker
from src.meta_model_training import MetaModelTrainer
from src.statistical_analysis import StatisticalAnalyzer
from src.feature_analysis import FeatureAnalyzer
from sklearn.ensemble import RandomForestRegressor

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def run_pipeline(limit=None):
    logger.info("Starting Research-Grade Meta-Learning Pipeline")
    
    # Initialize components
    loader = DataLoader()
    extractor = MetaFeatureExtractor()
    benchmarker = Benchmarker()
    
    meta_data_records = []
    
    # Check if we have partial results to resume
    if os.path.exists("data/meta_dataset_partial.csv"):
        try:
            temp_df = pd.read_csv("data/meta_dataset_partial.csv")
            meta_data_records = temp_df.to_dict('records')
            processed_names = [r['dataset'] for r in meta_data_records]
            logger.info(f"Resuming pipeline. {len(processed_names)} datasets already processed.")
        except:
            processed_names = []
    else:
        processed_names = []

    # Iterate through datasets map and process one by one
    newly_processed_count = 0
    for name, dataset_id in loader.dataset_map.items():
        if limit is not None and newly_processed_count >= limit:
            logger.info(f"Reached limit of {limit} new datasets. Stopping batch.")
            break

        if name in processed_names:
            continue
            
        logger.info(f"--- Fetching dataset: {name} (ID: {dataset_id}) ---")
        X, y, d_name, info = loader.fetch_dataset(name, dataset_id)
        
        if X is None:
            logger.warning(f"Skipping {name} due to fetch error.")
            continue
            
        logger.info(f"Processing dataset: {d_name} {X.shape}")
        
        try:
            # 2. Extract Meta-Features
            m_features = extractor.extract(X, y, d_name, info)
            
            # 3. Benchmark Models
            b_results = benchmarker.benchmark(X, y, d_name)
            
            # Merge results
            record = {**m_features, **b_results}
            meta_data_records.append(record)
            
            # Save intermediate CSV
            temp_df = pd.DataFrame(meta_data_records)
            temp_df.to_csv("data/meta_dataset_partial.csv", index=False)
            logger.info(f"Saved progress for {d_name} to data/meta_dataset_partial.csv")
            
            newly_processed_count += 1
            
        except Exception as e:
            logger.error(f"Error processing {name}: {e}")
            continue

    if newly_processed_count == 0 and limit is not None:
        logger.info("No new datasets processed in this batch.")

    # 4. Build Final Meta-Dataset
    if not meta_data_records:
        logger.error("No data collected. Exiting.")
        return

    meta_df = pd.DataFrame(meta_data_records)
    if not os.path.exists("data"):
        os.makedirs("data")
    meta_df.to_csv("data/meta_dataset.csv", index=False)
    logger.info("Final meta-dataset saved to data/meta_dataset.csv")

    # Only run training and analysis if we have enough datasets (e.g., >= 2)
    if len(meta_df) < 2:
        logger.warning("Not enough datasets for meta-model training and statistical analysis. Need at least 2.")
        return

    # 5. Train Meta-Models
    trainer = MetaModelTrainer()
    meta_results = trainer.train_and_evaluate("data/meta_dataset.csv")
    meta_results.to_csv("data/meta_model_results.csv", index=False)
    logger.info("Meta-model training complete. Results saved to data/meta_model_results.csv")
    if not meta_results.empty:
        print("\n--- Meta-Model Performance ---")
        print(meta_results.sort_values(by='R2', ascending=False).head(10))

    # 6. Statistical Validation
    analyzer = StatisticalAnalyzer()
    corr_df, friedman_res, nemenyi_res = analyzer.analyze("data/meta_dataset.csv")
    
    corr_df.to_csv("data/statistical_correlations.csv", index=False)
    logger.info("Statistical analysis complete. Correlations saved.")
    print("\n--- Friedman Test ---")
    print(friedman_res)
    
    if nemenyi_res is not None:
        nemenyi_res.to_csv("data/nemenyi_results.csv")
        logger.info("Nemenyi post-hoc test results saved.")

    # 7. Feature Analysis for the Best Meta-Model
    if not meta_results.empty:
        best_row = meta_results.sort_values(by='R2', ascending=False).iloc[0]
        logger.info(f"Best meta-model: {best_row['meta_model']} for target {best_row['target_model']}")
        
        f_analyzer = FeatureAnalyzer()
        
        acc_cols = [col for col in meta_df.columns if col.endswith('_acc')]
        y_avg = meta_df[acc_cols].mean(axis=1)
        meta_features = [col for col in meta_df.columns if col not in acc_cols and not col.endswith('_std') and col != 'dataset']
        X_meta = meta_df[meta_features]
        
        best_model = RandomForestRegressor(random_state=42)
        f_analyzer.analyze_importance(best_model, X_meta, y_avg, "Overall_RF_Meta_Model")

    logger.info("Pipeline Execution Finished Successfully")

if __name__ == "__main__":
    # Process 1 dataset at a time
    run_pipeline(limit=1)
