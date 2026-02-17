import pandas as pd
import numpy as np
from scipy.stats import skew

class DatasetProfiler:
    def __init__(self, df):
        """
        Initialize with a pandas DataFrame.
        """
        self.df = df
        self.stats = {}

    def analyze_missing_values(self):
        total_cells = self.df.size
        missing_cells = self.df.isnull().sum().sum()
        return missing_cells / total_cells if total_cells > 0 else 0

    def analyze_imbalance(self, target_column=None):
        """
        Analyzes class imbalance. 
        If target_column is None, attempts to identify the target (e.g., last column or object column with few unique values).
        Returns a simplified imbalance score (0 to 1, where 0 is balanced).
        """
        if self.df.empty:
            return 0
            
        # Heuristic: if no target specified, assume the last column if it's categorical 
        # or has few unique values relative to rows.
        target = target_column
        if target is None:
            # Try last column
            possible_target = self.df.columns[-1]
            if self.df[possible_target].dtype == 'object' or self.df[possible_target].nunique() < 20:
                target = possible_target
            else:
                # If we truly can't find a classification target, return 0 (assume regression or unsupervised/balanced)
                return 0

        counts = self.df[target].value_counts()
        if len(counts) < 2:
            return 0 # Only 1 class or empty
        
        # Imbalance Ratio (IR) - simple metric: (Max - Min) / Max? 
        # Or Gini coefficient? 
        # Let's use Normalized Entropy or just (Max_Class_Prop - 1/N_Classes)
        n_classes = len(counts)
        max_class_prop = counts.max() / counts.sum()
        expected_prop = 1 / n_classes
        
        # Normalize to 0-1 range roughly. 
        # Max possible prop is 1.0. Min is 1/N.
        imbalance_score = (max_class_prop - expected_prop) / (1 - expected_prop)
        return max(0, imbalance_score)

    def analyze_correlation(self):
        """
        Returns average absolute correlation between numerical features.
        """
        num_df = self.df.select_dtypes(include=[np.number])
        if num_df.shape[1] < 2:
            return 0
        
        corr_matrix = num_df.corr().abs()
        # Select upper triangle to avoid duplicates and self-correlation
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        return upper.mean().mean() # Average of correlation coefficients

    def analyze_skewness(self):
        """
        Returns average absolute skewness of numerical features.
        """
        num_df = self.df.select_dtypes(include=[np.number])
        if num_df.empty:
            return 0
        skews = num_df.apply(lambda x: abs(skew(x.dropna())))
        return skews.mean()

    def analyze_duplicates(self):
        if self.df.empty:
            return 0
        return self.df.duplicated().sum() / len(self.df)

    def get_profile(self, target_column=None):
        """
        Returns a dictionary of all metrics.
        """
        self.stats['missing_ratio'] = self.analyze_missing_values()
        self.stats['imbalance_score'] = self.analyze_imbalance(target_column)
        self.stats['avg_correlation'] = self.analyze_correlation()
        
        # Normalize skewness: usually skew > 1 is high. 
        # We want a 0-1 metric. Let's cap average skew at 3 for '1.0' penalty score.
        raw_skew = self.analyze_skewness()
        self.stats['avg_skewness'] = raw_skew
        
        self.stats['duplicate_ratio'] = self.analyze_duplicates()
        self.stats['rows'] = len(self.df)
        self.stats['features'] = len(self.df.columns)
        
        # Samples to features ratio (can be very large, so we treat it separately)
        self.stats['samples_to_features'] = self.stats['rows'] / self.stats['features'] if self.stats['features'] > 0 else 0
        
        return self.stats
