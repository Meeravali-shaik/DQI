import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import mutual_info_classif
import logging

logger = logging.getLogger(__name__)

class MetaFeatureExtractor:
    def __init__(self):
        pass

    def extract(self, X, y, name="dataset", info=None):
        logger.info(f"Extracting meta-features for {name}")
        features = {}

        # Basic stats
        n_inst = X.shape[0]
        n_attr = X.shape[1]
        
        # Structural Features
        features['nrInst'] = n_inst
        features['nrAttr'] = n_attr
        features['instToAttr'] = n_inst / n_attr if n_attr > 0 else 0
        features['attrToInst'] = n_attr / n_inst if n_inst > 0 else 0
        
        if info:
            features['pctNumeric'] = info['num_numeric'] / n_attr if n_attr > 0 else 0
            features['pctCategorical'] = info['num_categorical'] / n_attr if n_attr > 0 else 0
            features['catToNum'] = info['num_categorical'] / info['num_numeric'] if info['num_numeric'] > 0 else 0
            features['missing_ratio'] = info['missing_ratio']
        else:
            features['pctNumeric'] = 1.0 
            features['pctCategorical'] = 0.0
            features['catToNum'] = 0.0
            features['missing_ratio'] = 0.0

        # Class Distribution
        classes, counts = np.unique(y, return_counts=True)
        probs = counts / n_inst
        features['class_entropy'] = -np.sum(probs * np.log2(probs + 1e-10))
        features['majority_class_ratio'] = np.max(probs)
        features['minority_class_ratio'] = np.min(probs)
        features['imbalance_ratio'] = np.max(counts) / np.min(counts) if np.min(counts) > 0 else 0

        # Information Theory
        try:
            mi = mutual_info_classif(X, y)
            features['mutual_information_mean'] = np.mean(mi)
            features['mutual_information_max'] = np.max(mi)
        except:
            features['mutual_information_mean'] = 0
            features['mutual_information_max'] = 0
            
        # Entropy of features
        entropies = []
        for col in X.columns:
            _, c = np.unique(X[col], return_counts=True)
            p = c / n_inst
            entropies.append(-np.sum(p * np.log2(p + 1e-10)))
        features['mean_feature_entropy'] = np.mean(entropies)

        # Statistical
        features['mean_skewness'] = np.mean([skew(X[col]) for col in X.columns])
        features['mean_kurtosis'] = np.mean([kurtosis(X[col]) for col in X.columns])
        
        # Correlation
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        features['mean_correlation'] = upper.stack().mean() if not upper.stack().empty else 0
        
        features['missing_ratio'] = 0.0 # Handled in data_loader
        features['duplicate_ratio'] = 1.0 - (len(X.drop_duplicates()) / n_inst)

        # Landmarkers (5-fold CV)
        landmarkers = {
            'landmarker_LR': LogisticRegression(max_iter=1000),
            'landmarker_GNB': GaussianNB(),
            'landmarker_1NN': KNeighborsClassifier(n_neighbors=1),
            'landmarker_DT_depth1': DecisionTreeClassifier(max_depth=1)
        }

        for l_name, model in landmarkers.items():
            try:
                scores = cross_val_score(model, X, y, cv=5)
                features[l_name] = np.mean(scores)
            except Exception as e:
                logger.warning(f"Landmarker {l_name} failed for {name}: {e}")
                features[l_name] = 0

        return features

if __name__ == "__main__":
    # Test with dummy data
    from sklearn.datasets import load_iris
    data = load_iris()
    X = pd.DataFrame(data.data)
    y = data.target
    extractor = MetaFeatureExtractor()
    print(extractor.extract(X, y, "Iris"))
