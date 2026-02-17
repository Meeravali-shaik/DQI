from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import numpy as np
import joblib
import os

class MetaLearningModel:
    def __init__(self, model_path='models/meta_model.pkl'):
        self.model_path = model_path
        self.model = None
        self.is_trained = False
        
        if os.path.exists(self.model_path):
            self.load_model()
        else:
            # Initialize a new model
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)
            # Create dummy training data if model doesn't exist so we can predict immediately for demo
            self._train_dummy()

    def _train_dummy(self):
        """
        Trains a dummy model on synthetic data to ensure the system is functional 
        out-of-the-box for the user.
        In a real scenario, this would be trained on 100+ UCI datasets.
        """
        print("Training synthetic meta-model...")
        # Synthetic Meta-Features
        # Columns: missing, imbalance, corr, skew, dupe, samples_to_features
        X_train = np.random.rand(100, 6) 
        # Adjust samples_to_features to be realistic (0-100)
        X_train[:, 5] = X_train[:, 5] * 100 
        
        # Synthetic Targets (Accuracy 0-1)
        # Heuristic ground truth for synthetic data: 
        # High missing (-), High imbalance (-), High Skew (-), High samples (+)
        y_train = []
        for row in X_train:
            score = 0.8  # Base accuracy
            score -= row[0] * 0.3 # missing
            score -= row[1] * 0.2 # imbalance
            score -= row[3] * 0.1 # skew
            score += min(row[5]/50, 0.1) # more data is good
            score += np.random.normal(0, 0.05) # noise
            y_train.append(max(0.1, min(0.99, score)))
            
        self.model.fit(X_train, y_train)
        self.is_trained = True
        self.save_model()

    def train(self, X_meta, y_performance):
        """
        Train the model with real meta-dataset.
        X_meta: DataFrame or array of meta-features
        y_performance: Array of performance metrics (e.g. Accuracy)
        """
        self.model.fit(X_meta, y_performance)
        self.is_trained = True
        self.save_model()

    def predict_performance(self, metrics):
        """
        Predicts expected accuracy based on single dataset metrics.
        metrics: dict from profiler
        """
        # Feature vector must match training order
        features = [
            metrics.get('missing_ratio', 0),
            metrics.get('imbalance_score', 0),
            metrics.get('avg_correlation', 0),
            metrics.get('avg_skewness', 0),
            metrics.get('duplicate_ratio', 0),
            metrics.get('samples_to_features', 0)
        ]
        
        features_array = np.array(features).reshape(1, -1)
        # Handle NaN if any
        features_array = np.nan_to_num(features_array)
        
        prediction = self.model.predict(features_array)[0]
        return prediction

    def save_model(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump(self.model, self.model_path)

    def load_model(self):
        self.model = joblib.load(self.model_path)
        self.is_trained = True
