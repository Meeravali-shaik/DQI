class Recommender:
    def __init__(self):
        pass

    def get_recommendations(self, metrics):
        """
        Returns a list of strings with recommendations based on metrics.
        """
        recs = []
        
        # Missing Values
        if metrics['missing_ratio'] > 0.05:
            recs.append(f"⚠️ **High Missing Values ({metrics['missing_ratio']:.1%})**: Consider using imputation techniques like Mean/Median or KNN Imputation.")
        elif metrics['missing_ratio'] > 0:
            recs.append(f"ℹ️ **Minor Missing Values**: Drop rows or simple imputation recommended.")

        # Imbalance
        if metrics['imbalance_score'] > 0.4:
            recs.append("⚠️ **Severe Class Imbalance**: Model may be biased. Use SMOTE, ADASYN (Oversampling) or Undersampling.")
        elif metrics['imbalance_score'] > 0.2:
            recs.append("ℹ️ **Moderate Imbalance**: Consider using class weights in your model.")

        # Correlation
        if metrics['avg_correlation'] > 0.7:
            recs.append("⚠️ **High Feature Correlation**: Redundant features detected. Use PCA or Drop Correlated Features to reduce noise.")

        # Skewness
        if metrics['avg_skewness'] > 1.5:
            recs.append("⚠️ **Skewed Distribution**: Features are not normal. Apply Log Transformation, Box-Cox, or Power Transformer.")

        # Duplicates
        if metrics['duplicate_ratio'] > 0.05:
            recs.append(f"⚠️ **Duplicate Records ({metrics['duplicate_ratio']:.1%})**: Remove duplicates to prevent data leakage or bias.")

        # Data Sufficiency
        if metrics['samples_to_features'] < 10:
            recs.append("⚠️ **Low Samples-to-Feature Ratio**: High risk of overfitting. Collect more data or perform strict Feature Selection.")

        if not recs:
            recs.append("✅ **Dataset looks healthy!** No major preprocessing needed.")

        return recs
