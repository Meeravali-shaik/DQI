import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os
import logging

logger = logging.getLogger(__name__)

class FeatureAnalyzer:
    def __init__(self, output_dir="outputs/plots"):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def analyze_importance(self, model, X, y, model_name="Best_Meta_Model"):
        logger.info(f"Analyzing feature importance for {model_name}")
        
        # Fit model first if not fitted
        model.fit(X, y)
        
        # 1. Feature Importance (Built-in for trees)
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)
            
            plt.figure(figsize=(10, 8))
            feat_imp.head(15).plot(kind='barh')
            plt.title(f"Top 15 Meta-Features - {model_name}")
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, f"importance_{model_name}.png"))
            plt.close()
        
        # 2. SHAP Analysis
        try:
            logger.info("Applying SHAP explanation")
            explainer = shap.Explainer(model, X)
            shap_values = explainer(X)
            
            plt.figure()
            shap.summary_plot(shap_values, X, show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, f"shap_summary_{model_name}.png"))
            plt.close()
            
            plt.figure()
            shap.plots.bar(shap_values, max_display=15, show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, f"shap_bar_{model_name}.png"))
            plt.close()
            
        except Exception as e:
            logger.error(f"SHAP analysis failed: {e}")

if __name__ == "__main__":
    pass
