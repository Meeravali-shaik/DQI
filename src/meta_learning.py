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
            self.feature_names = ['missing_ratio', 'imbalance_score', 'avg_correlation', 'avg_skewness', 'duplicate_ratio', 'samples_to_features']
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
        X_meta: DataFrame of meta-features
        y_performance: Series or array of performance metrics
        """
        self.feature_names = list(X_meta.columns)
        self.model.fit(X_meta, y_performance)
        self.is_trained = True
        
        # Print feature importance
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1]
        print("\nFeature Ranking:")
        for f in range(min(10, X_meta.shape[1])):
            print(f"{f + 1}. {self.feature_names[indices[f]]}: {importances[indices[f]]:.4f}")
            
        self.save_model()

    def predict_performance(self, metrics_dict):
        """
        Predicts expected accuracy based on dataset metrics.
        metrics_dict: dictionary containing all meta-features
        """
        # If model is not trained or feature_names not loaded, can't predict accurately
        if not hasattr(self, 'feature_names'):
            # Fallback for dummy model or old version
            # Map old keys for backward compatibility if possible, or fail
            # For now, let's try to infer or use fixed list if attributes missing
            # But ideally, we load feature_names from saved model sidebar. 
            # We will handle this by saving feature_names with the model object (joblib saves the whole object state)
            pass

        # Ensure we have a DataFrame with columns matching training data
        if hasattr(self, 'feature_names'):
            # Create a 1-row DataFrame
            input_data = pd.DataFrame([metrics_dict])
            
            # Add missing columns with 0
            for col in self.feature_names:
                if col not in input_data.columns:
                    input_data[col] = 0
            
            # Reorder columns
            input_data = input_data[self.feature_names]
            
            # Handle NaNs
            input_data = input_data.fillna(0)
            
            prediction = self.model.predict(input_data)[0]
            return prediction
        else:
             # Backward compatibility fallback
            features = [
                metrics_dict.get('missing_ratio', 0),
                metrics_dict.get('imbalance_score', 0),
                metrics_dict.get('avg_correlation', 0),
                metrics_dict.get('avg_skewness', 0),
                metrics_dict.get('duplicate_ratio', 0),
                metrics_dict.get('samples_to_features', 0)
            ]
            features_array = np.array(features).reshape(1, -1)
            features_array = np.nan_to_num(features_array)
            return self.model.predict(features_array)[0]

    def save_model(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        data = {
            'model': self.model,
            'feature_names': getattr(self, 'feature_names', [])
        }
        joblib.dump(data, self.model_path)

    def load_model(self):
        data = joblib.load(self.model_path)
        if isinstance(data, dict):
            self.model = data.get('model')
            self.feature_names = data.get('feature_names', [])
        else:
            # Legacy support for when only model was saved
            self.model = data
            self.feature_names = ['missing_ratio', 'imbalance_score', 'avg_correlation', 'avg_skewness', 'duplicate_ratio', 'samples_to_features']
        self.is_trained = True
