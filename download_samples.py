import seaborn as sns
import pandas as pd
import os
from sklearn.datasets import load_iris, load_breast_cancer, load_wine

def save_sklearn_dataset(loader, name, target_col='target'):
    data = loader(as_frame=True)
    df = data.frame
    # For some sklearn versions, target is separate
    if 'target' not in df.columns:
        df[target_col] = data.target
    
    path = f'data/{name}.csv'
    df.to_csv(path, index=False)
    print(f"Saved {name} to {path}")

def save_seaborn_dataset(name):
    try:
        df = sns.load_dataset(name)
        path = f'data/{name}.csv'
        df.to_csv(path, index=False)
        print(f"Saved {name} to {path}")
    except Exception as e:
        print(f"Could not load {name}: {e}")

if __name__ == "__main__":
    os.makedirs('data', exist_ok=True)
    
    # 1. Iris - The "Perfect" Dataset (High DQI)
    # Small, balanced, no missing values.
    save_sklearn_dataset(load_iris, 'iris_clean')

    # 2. Titaninc - The "Messy" Dataset (Lower DQI)
    # Has missing values (Age, Deck), categorical data, duplicates potential.
    save_seaborn_dataset('titanic')

    # 3. Breast Cancer - Correlated Features
    # High correlation between features (radius vs area), slight imbalance.
    save_sklearn_dataset(load_breast_cancer, 'breast_cancer')
    
    # 4. Tips - Skewed Data
    # Good for checking skewness detection (tip amounts usually skewed).
    save_seaborn_dataset('tips')

    print("\nAll sample datasets downloaded to /data folder.")
