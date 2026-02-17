
import pandas as pd
import numpy as np
import openml
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
import warnings
from tqdm import tqdm
import os

from src.profiler import DatasetProfiler
from src.meta_learning import MetaLearningModel
from src.meta_features_advanced import extract_advanced_meta_features

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def get_real_datasets(num_datasets=50):
    """
    Downloads datasets from OpenML-CC18 benchmark suite (ID 99).
    This suite contains curated classification tasks.
    """
    print(f"Fetching task list for OpenML-CC18 benchmark suite...")
    # Get tasks from OpenML-CC18 (suite_id=99)
    # Tasks define train/test splits, target, etc.
    try:
        benchmark_suite = openml.study.get_suite(suite_id=99)
        tasks = openml.tasks.list_tasks(
            task_id=benchmark_suite.tasks, 
            output_format="dataframe"
        )
    except Exception as e:
        print(f"Error fetching suite: {e}")
        return []

    print(f"Found {len(tasks)} tasks. Processing top {num_datasets}...")
    return tasks.head(num_datasets)

def build_pipeline():
    """Simple robust pipeline for baseline performance evaluation."""
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    # We delay setting columns until fit time if possible, or build dynamically
    # Sklearn now supports auto-detection with make_column_selector but let's do it manually per dataset
    return None # We'll build per dataset

def process_dataset(task_id):
    try:
        task = openml.tasks.get_task(task_id)
        dataset = task.get_dataset()
        target_name = dataset.default_target_attribute
        
        # Load Data
        X, y, categorical_indicator, attribute_names = dataset.get_data(
            target=dataset.default_target_attribute,
            dataset_format='dataframe'
        )
        
        # 1. Profile Data (Basic Meta-Features)
        # Create full dataframe for profiler to mimic user upload
        df_full = X.copy()
        df_full[target_name] = y
        
        profiler = DatasetProfiler(df_full)
        metrics = profiler.get_profile(target_column=target_name)
        
        # 1.5 Extract Advanced Meta-Features
        advanced_metrics = extract_advanced_meta_features(df_full, target_name)
        metrics.update(advanced_metrics)
        
        # 2. Train Baseline Model (Get Ground Truth Accuracy)
        # Identify types
        numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
        categorical_features = X.select_dtypes(include=['object', 'category']).columns
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler())]
                ), numeric_features),
                ('cat', Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='most_frequent')),
                    ('encoder', OneHotEncoder(handle_unknown='ignore'))]
                ), categorical_features)
            ])
            
        clf = Pipeline(steps=[('preprocessor', preprocessor),
                              ('classifier', RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1))])
        
        # 5-fold CV accuracy
        scores = cross_val_score(clf, X, y, cv=5, scoring='accuracy', error_score='raise')
        metrics['actual_accuracy'] = scores.mean()
        metrics['dataset_name'] = dataset.name
        
        return metrics

    except Exception as e:
        # print(f"Error processing task {task_id}: {e}")
        return None

def main():
    tasks_df = get_real_datasets(num_datasets=10) # Change to higher number for better results
    if len(tasks_df) == 0:
        return

    results = []
    print("Processing datasets... (This may take a while)")
    
    for task_id in tqdm(tasks_df['tid']):
        metrics = process_dataset(task_id)
        if metrics:
            results.append(metrics)
            
    if not results:
        print("No datasets successfully processed.")
        return

    # Convert to DataFrame
    meta_df = pd.DataFrame(results)
    
    # Save meta-data for future reference
    os.makedirs('data', exist_ok=True)
    meta_df.to_csv('data/meta_learning_dataset.csv', index=False)
    print("Saved meta-learning training data to data/meta_learning_dataset.csv")

    # Train the Meta-Model
    print("Training the Meta-Learning Model...")
    
    # Prepare X (meta-features) and y (performance)
    # Automatically select all columns that are not metadata about the dataset itself
    exclude_cols = ['dataset_name', 'actual_accuracy']
    feature_cols = [c for c in meta_df.columns if c not in exclude_cols]
    
    print(f"Using {len(feature_cols)} meta-features: {feature_cols}")
    
    # Fill NAs in meta features (e.g. correlation might be NaN if no numeric cols) with 0
    X_meta = meta_df[feature_cols].fillna(0)
    y_perf = meta_df['actual_accuracy']
    
    model = MetaLearningModel()
    model.train(X_meta, y_perf)
    print("Meta-Model successfully re-trained on real world data!")

if __name__ == "__main__":
    main()
