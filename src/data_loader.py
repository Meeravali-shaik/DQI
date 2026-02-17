import openml
import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import LabelEncoder
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataLoader:
    def __init__(self, data_dir="data/datasets"):
        self.data_dir = data_dir
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
        
        # Mapping of requested names to OpenML IDs
        self.dataset_map = {
            "Adult": 1590,
            "Bank Marketing": 1461,
            "German Credit": 31,
            "Heart Disease": 51,
            "Ionosphere": 59,
            "Sonar": 40,
            "Pima Indians Diabetes": 37,
            "Wine Quality Red": 1492,
            "Wine Quality White": 1491,
            "Glass": 41,
            "Vehicle": 54,
            "Phoneme": 1489,
            "Credit Card Fraud": 1597,
            "Oil Spill": 1567,
            "Mammography": 310,
            "Thyroid": 1593,
            "KDD Cup 1999": 41138,
            "Madelon": 1485,
            "Arcene": 1458,
            "Gisette": 1457,
            "MNIST": 554,
            "Pendigits": 32,
            "Letter Recognition": 6,
            "Satimage": 182,
            "Segment": 36,
            "Car Evaluation": 21,
            "Covertype": 150,
            "Balance Scale": 11,
            "Zoo": 62,
            "Haberman": 43,
            "Breast Cancer Original": 15,
            "Seeds": 1493,
            "Spambase": 44,
            "Waveform": 60,
            "Twonorm": 1507,
            "Ringnorm": 1494,
            "Chess KR vs KP": 3
        }

    def fetch_dataset(self, name, dataset_id):
        try:
            logger.info(f"Fetching dataset: {name} (ID: {dataset_id})")
            dataset = openml.datasets.get_dataset(dataset_id)
            X, y, categorical_indicator, attribute_names = dataset.get_data(
                target=dataset.default_target_attribute,
                dataset_format="dataframe"
            )
            
            # Basic stats before processing
            num_instances = X.shape[0]
            num_attributes = X.shape[1]
            num_categorical = sum(categorical_indicator)
            num_numeric = num_attributes - num_categorical
            
            if num_instances < 100:
                logger.warning(f"Dataset {name} is too small ({num_instances} instances), skipping.")
                return None, None, None, None
            
            if num_instances > 50000:
                logger.warning(f"Dataset {name} has {num_instances} instances, sampling down to 50,000.")
                X = X.sample(50000, random_state=42)
                y = y.loc[X.index]
            
            # Handle missing values
            missing_ratio = X.isnull().sum().sum() / (num_instances * num_attributes)
            if X.isnull().values.any():
                logger.info(f"Handling missing values for {name}")
                for col in X.columns:
                    if X[col].isnull().any():
                        if pd.api.types.is_numeric_dtype(X[col]): # Numeric
                            X[col] = X[col].fillna(X[col].median())
                        else: # Categorical or Object
                            # Convert to string to avoid Categorical type restrictions
                            X[col] = X[col].astype(str).replace('nan', str(X[col].mode()[0] if not X[col].mode().empty else 'missing'))
            
            # Encode categorical features and target
            le = LabelEncoder()
            if not pd.api.types.is_numeric_dtype(y):
                y = le.fit_transform(y.astype(str))
            
            for col in X.columns:
                if not pd.api.types.is_numeric_dtype(X[col]):
                    X[col] = le.fit_transform(X[col].astype(str))
            
            info = {
                'num_categorical': num_categorical,
                'num_numeric': num_numeric,
                'missing_ratio': missing_ratio
            }
            
            return X, y, name, info
            
        except Exception as e:
            import traceback
            logger.error(f"Error fetching dataset {name}: {e}")
            logger.error(traceback.format_exc())
            return None, None, None, None

    def load_all_datasets(self):
        datasets = []
        for name, dataset_id in self.dataset_map.items():
            X, y, name, info = self.fetch_dataset(name, dataset_id)
            if X is not None:
                datasets.append((X, y, name, info))
                logger.info(f"Successfully loaded {name}: {X.shape}")
        
        return datasets

if __name__ == "__main__":
    loader = DataLoader()
    loader.load_all_datasets()
