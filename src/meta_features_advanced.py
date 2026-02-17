import pandas as pd
import numpy as np
from scipy.stats import entropy
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

def _safe_entropy(series):
    """Compute Shannon entropy of a series. Handles NaNs by dropping them."""
    counts = series.value_counts(normalize=True, dropna=True)
    return entropy(counts)

def _get_landmarker_accuracy(model, X, y):
    """
    Compute 5-fold CV accuracy for a given model.
    Returns 0.0 on failure to prevent crashes.
    """
    try:
        # 5-fold CV, or fewer if dataset is small
        cv = min(5, len(y)) if len(y) > 5 else 2
        if cv < 2: return 0.0 # Too small data
        
        scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
        return np.mean(scores)
    except Exception:
        return 0.0

def extract_advanced_meta_features(df, target_column):
    """
    Extracts advanced meta-features for meta-learning.
    
    Args:
        df (pd.DataFrame): The dataset.
        target_column (str): The name of the target column.
        
    Returns:
        dict: A dictionary of meta-features.
    """
    meta_features = {}
    
    # -----------------------------------
    # Preprocessing
    # -----------------------------------
    if target_column not in df.columns:
        return {} # Should raise error or return empty? Returning empty for safety.

    y = df[target_column]
    X = df.drop(columns=[target_column])
    
    # Identify types
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns
    
    # -----------------------------------
    # PART 1 — Dataset Structural Features
    # -----------------------------------
    nrInst = len(df)
    nrAttr = len(X.columns)
    
    meta_features['nrInst'] = nrInst
    meta_features['nrAttr'] = nrAttr
    meta_features['instToAttr'] = nrInst / nrAttr if nrAttr > 0 else 0
    meta_features['attrToInst'] = nrAttr / nrInst if nrInst > 0 else 0
    
    n_num = len(numeric_cols)
    n_cat = len(categorical_cols)
    
    meta_features['catToNum'] = n_cat / n_num if n_num > 0 else 0
    meta_features['pctCategorical'] = n_cat / nrAttr if nrAttr > 0 else 0
    meta_features['pctNumeric'] = n_num / nrAttr if nrAttr > 0 else 0

    # -----------------------------------
    # PART 2 — Entropy & Information Theory
    # -----------------------------------
    # Class Entropy
    meta_features['class_entropy'] = _safe_entropy(y)
    
    # Mean Feature Entropy (Categorical only usually, or binned numeric. 
    # Standard practice: Mean entropy of nominal attributes)
    if len(categorical_cols) > 0:
        entropies = [_safe_entropy(X[col]) for col in categorical_cols]
        meta_features['mean_feature_entropy'] = np.mean(entropies)
    else:
        meta_features['mean_feature_entropy'] = 0.0

    # Mutual Information
    # Requires encoding for categorical features and imputation
    try:
        # Prepare X for MI/Landmarkers
        X_encoded = X.copy()
        
        # Simple Imputation for Numeric
        if len(numeric_cols) > 0:
            imp_num = SimpleImputer(strategy='mean')
            X_encoded[numeric_cols] = imp_num.fit_transform(X_encoded[numeric_cols])

        # Label Encode Categorical (handling NaNs by treating them as a category string first)
        for col in categorical_cols:
            X_encoded[col] = X_encoded[col].astype(str)
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X_encoded[col])
        
        # Prepare y
        y_encoded = y.astype(str)
        le_y = LabelEncoder()
        y_encoded = le_y.fit_transform(y_encoded)
        
        # Calculate MI (discrete features need to be specified, but auto-detection works okay often)
        # We treat all as discrete for simplicity in this context or let sklearn decide
        mi_scores = mutual_info_classif(X_encoded, y_encoded, discrete_features='auto', random_state=42)
        
        meta_features['mutual_information_mean'] = np.mean(mi_scores) if len(mi_scores) > 0 else 0
        meta_features['mutual_information_max'] = np.max(mi_scores) if len(mi_scores) > 0 else 0
        
    except Exception as e:
        # Fallback
        meta_features['mutual_information_mean'] = 0.0
        meta_features['mutual_information_max'] = 0.0

    # -----------------------------------
    # PART 3 — Class Balance Measures
    # -----------------------------------
    counts = y.value_counts()
    if len(counts) > 0:
        majority = counts.max()
        minority = counts.min()
        total = counts.sum()
        
        meta_features['majority_class_ratio'] = majority / total
        meta_features['minority_class_ratio'] = minority / total
        meta_features['imbalance_ratio'] = majority / minority if minority > 0 else majority
    else:
        meta_features['majority_class_ratio'] = 0
        meta_features['minority_class_ratio'] = 0
        meta_features['imbalance_ratio'] = 0

    # -----------------------------------
    # PART 4 — Simple Landmarkers
    # -----------------------------------
    # Using X_encoded and y_encoded from previous step
    if 'X_encoded' in locals() and 'y_encoded' in locals() and len(X_encoded) > 10: 
        # Only run landmarkers if we have enough data to avoid errors
        
        # 1. Logistic Regression
        meta_features['landmarker_lr'] = _get_landmarker_accuracy(
            LogisticRegression(solver='liblinear', max_iter=100), 
            X_encoded, y_encoded
        )
        
        # 2. Gaussian Naive Bayes
        meta_features['landmarker_gnb'] = _get_landmarker_accuracy(
            GaussianNB(), X_encoded, y_encoded
        )
        
        # 3. 1-Nearest Neighbor
        meta_features['landmarker_1nn'] = _get_landmarker_accuracy(
            KNeighborsClassifier(n_neighbors=1), X_encoded, y_encoded
        )
        
        # 4. Decision Tree (depth=1, "Decision Stump")
        meta_features['landmarker_dt1'] = _get_landmarker_accuracy(
            DecisionTreeClassifier(max_depth=1, random_state=42), X_encoded, y_encoded
        )
    else:
        meta_features['landmarker_lr'] = 0.0
        meta_features['landmarker_gnb'] = 0.0
        meta_features['landmarker_1nn'] = 0.0
        meta_features['landmarker_dt1'] = 0.0

    return meta_features
