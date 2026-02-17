import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
import logging

logger = logging.getLogger(__name__)

class Benchmarker:
    def __init__(self):
        self.models = {
            'LR': LogisticRegression(max_iter=1000),
            'SVM': SVC(kernel='rbf', probability=True),
            'KNN': KNeighborsClassifier(),
            'GNB': GaussianNB(),
            'DT': DecisionTreeClassifier(),
            'RF': RandomForestClassifier(),
            'ET': ExtraTreesClassifier(),
            'AdaBoost': AdaBoostClassifier(),
            'XGB': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
            'MLP': MLPClassifier(max_iter=1000)
        }

    def benchmark(self, X, y, name="dataset"):
        logger.info(f"Benchmarking models for {name}")
        results = {'dataset': name}
        
        for m_name, model in self.models.items():
            try:
                scores = cross_val_score(model, X, y, cv=5)
                results[f'{m_name}_acc'] = np.mean(scores)
                results[f'{m_name}_std'] = np.std(scores)
            except Exception as e:
                logger.error(f"Error benchmarking {m_name} on {name}: {e}")
                results[f'{m_name}_acc'] = np.nan
                results[f'{m_name}_std'] = np.nan
        
        return results

if __name__ == "__main__":
    from sklearn.datasets import load_iris
    data = load_iris()
    X = pd.DataFrame(data.data)
    y = data.target
    benchmarker = Benchmarker()
    print(benchmarker.benchmark(X, y, "Iris"))
