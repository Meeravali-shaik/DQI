import pandas as pd

class DQICalculator:
    def __init__(self):
        pass

    def calculate_score(self, metrics):
        """
        Computes DQI score (0-100) based on metrics.
        DQI = 100 - (P_missing + P_imbalance + P_corr + P_skew + P_dupe)
        We assign weights to each component to sum up to max penalty of 100.
        """
        
        # Define Weights (Sum = 100)
        w_miss = 25
        w_imb = 15
        w_corr = 15
        w_skew = 15
        w_dupe = 15
        # Remaining 15 points could be for 'data sufficiency' (rows/features ratio)
        w_suff = 15

        # 1. Missing Score
        # metric: ratio 0-1. Penalty = ratio * weight
        p_miss = metrics['missing_ratio'] * w_miss

        # 2. Imbalance Score
        # metric: score 0-1. Penalty = score * weight
        p_imb = metrics['imbalance_score'] * w_imb

        # 3. Correlation Score
        # metric: avg_corr 0-1. Penalty = avg_corr * weight
        # Only penalize if correlation is high. 0.5 correlation isn't "bad", but 0.9 is. 
        # Let's simple linear for now.
        if pd.isna(metrics['avg_correlation']):
            metrics['avg_correlation'] = 0
            
        p_corr = metrics['avg_correlation'] * w_corr

        # 4. Skewness Score
        # metric: avg_skew (unbounded). Map [0, 3] -> [0, 1]
        skew_norm = min(metrics['avg_skewness'] / 3.0, 1.0)
        p_skew = skew_norm * w_skew

        # 5. Duplicates Score
        # metric: ratio 0-1. 
        p_dupe = metrics['duplicate_ratio'] * w_dupe

        # 6. Sufficiency Score (Rows vs Features)
        # Rule of thumb: Need 10x rows per feature? 
        # If ratio < 10, penalize.
        ratio = metrics['samples_to_features']
        if ratio >= 10:
            p_suff = 0
        else:
            # 0 to 10 scale map to 1 to 0 factor
            # linear decay: if ratio is 0 (empty), penalty max. if 10, penalty 0.
            factor = (10 - ratio) / 10
            p_suff = factor * w_suff

        total_penalty = p_miss + p_imb + p_corr + p_skew + p_dupe + p_suff
        dqi = 100 - total_penalty
        
        return max(0, dqi)  # Ensure non-negative
