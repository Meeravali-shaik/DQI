import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr, friedmanchisquare
import scikit_posthocs as sp
import logging

logger = logging.getLogger(__name__)

class StatisticalAnalyzer:
    def __init__(self):
        pass

    def analyze(self, meta_dataset_path="data/meta_dataset.csv"):
        df = pd.read_csv(meta_dataset_path)
        
        # Identify targets
        acc_cols = [col for col in df.columns if col.endswith('_acc')]
        # Average accuracy across all models as a baseline
        df['avg_accuracy'] = df[acc_cols].mean(axis=1)
        
        # Meta-features
        meta_features = [col for col in df.columns if col not in acc_cols and not col.endswith('_std') and col not in ['dataset', 'avg_accuracy']]
        
        # 1. & 2. Pearson and Spearman Correlation (using avg_accuracy as proxy for "DQI success")
        # Or if "DQI" is specific, we can define it. Let's compute correlations for all meta-features.
        correlations = []
        for mf in meta_features:
            p_corr, p_p = pearsonr(df[mf], df['avg_accuracy'])
            s_corr, s_p = spearmanr(df[mf], df['avg_accuracy'])
            correlations.append({
                'feature': mf,
                'pearson_r': p_corr,
                'pearson_p': p_p,
                'spearman_rho': s_corr,
                'spearman_p': s_p
            })
        
        corr_df = pd.DataFrame(correlations)
        
        # 3. Friedman Test across base models
        # Null Hypothesis: All base models perform the same
        model_scores = [df[col].dropna().values for col in acc_cols]
        stat, p_value = friedmanchisquare(*model_scores)
        
        friedman_results = {
            'statistic': stat,
            'p_value': p_value
        }
        
        # 4. Nemenyi post-hoc test (if significant)
        nemenyi_results = None
        if p_value < 0.05:
            # posthoc_nemenyi_friedman expects a 2D array where each row is a block (dataset)
            # and each column is a group (model)
            nemenyi_results = sp.posthoc_nemenyi_friedman(
                df[acc_cols].values
            )
            # Rename columns back to model names
            nemenyi_results.columns = [c.replace('_acc', '') for c in acc_cols]
            nemenyi_results.index = [c.replace('_acc', '') for c in acc_cols]

        return corr_df, friedman_results, nemenyi_results

if __name__ == "__main__":
    pass
