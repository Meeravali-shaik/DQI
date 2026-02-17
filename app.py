import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from src.profiler import DatasetProfiler
from src.dqi import DQICalculator
from src.meta_learning import MetaLearningModel
from src.recommender import Recommender
from src.meta_features_advanced import extract_advanced_meta_features

st.set_page_config(page_title="DQI Framework", layout="wide")

st.title("🛡️ Automated Framework for Dataset Quality Assessment")
st.markdown("### & Meta-Learning-Driven Performance Prediction")

st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload your tabular data (CSV)", type=['csv'])

if uploaded_file is not None:
    # Load Data
    try:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} cols")
    except Exception as e:
        st.error(f"Error loading file: {e}")
        st.stop()

    # Target Column Selection (Optional)
    target_col = st.sidebar.selectbox("Select Target Column (for Imbalance & Meta-Features)", ["Auto-Detect"] + list(df.columns))
    target = None if target_col == "Auto-Detect" else target_col
    
    # Auto-detect target if needed for advanced features
    if target is None:
         # Simple heuristic: last column
         target = df.columns[-1]

    # Initialize Modules
    with st.spinner("Analyzing Dataset (including advanced meta-features)..."):
        profiler = DatasetProfiler(df)
        metrics = profiler.get_profile(target_column=target)
        
        # Advanced Meta-Features
        if target in df.columns:
            adv_metrics = extract_advanced_meta_features(df, target)
            metrics.update(adv_metrics)
        
        dqi_calc = DQICalculator()
        dqi_score = dqi_calc.calculate_score(metrics)
        
        meta_model = MetaLearningModel()
        predicted_acc = meta_model.predict_performance(metrics)
        
        recommender = Recommender()
        recommendations = recommender.get_recommendations(metrics)

    # --- Dashboard Layout ---
    
    # 1. Top Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("DQI Score", f"{dqi_score:.1f}/100", delta_color="normal")
    col2.metric("Predicted Accuracy", f"{predicted_acc:.1%}")
    col3.metric("Examples", metrics['rows'])
    col4.metric("Features", metrics['features'])

    st.divider()

    # 2. Detailed Analysis Columns
    left_col, right_col = st.columns([2, 1])

    with left_col:
        st.subheader("📊 Dataset Profile")
        
        # Categorized Metrics
        tab1, tab2, tab3 = st.tabs(["Core Metrics", "Information Theory", "Landmarkers"])
        
        with tab1:
            c1, c2 = st.columns(2)
            with c1:
                st.write("**Data Quality**")
                st.write(f"- Missing Ratio: {metrics['missing_ratio']:.2%}")
                st.write(f"- Duplicate Ratio: {metrics['duplicate_ratio']:.2%}")
                st.write(f"- Imbalance Ratio: {metrics.get('imbalance_ratio', 0):.2f}")
            with c2:
                st.write("**Structural**")
                st.write(f"- Samples/Feature: {metrics['samples_to_features']:.2f}")
                st.write(f"- % Categorical: {metrics.get('pctCategorical', 0):.1%}")
                st.write(f"- Avg Correlation: {metrics['avg_correlation']:.2f}")

        with tab2:
            st.write("**Symbolic Complexity**")
            st.write(f"- Class Entropy: {metrics.get('class_entropy', 0):.3f} bits")
            st.write(f"- Mean Feature Entropy: {metrics.get('mean_feature_entropy', 0):.3f}")
            st.write(f"- Max Mutual Info: {metrics.get('mutual_information_max', 0):.3f}")
            st.info("High mutual info indicates strong signal between features and target.")

        with tab3:
            st.write("**Landmarker Probe Accuracy (5-fold CV)**")
            lc1, lc2 = st.columns(2)
            lc1.write(f"- Logistic Regression: {metrics.get('landmarker_lr', 0):.1%}")
            lc1.write(f"- Gaussian NB: {metrics.get('landmarker_gnb', 0):.1%}")
            lc2.write(f"- 1-Nearest Neighbor: {metrics.get('landmarker_1nn', 0):.1%}")
            lc2.write(f"- Decision Stump: {metrics.get('landmarker_dt1', 0):.1%}")

        st.subheader("💡 Recommendations")
        for rec in recommendations:
            st.markdown(rec)
        
        # New: Explainability section
        if hasattr(meta_model, 'feature_names') and meta_model.is_trained:
            with st.expander("🔍 Why this prediction? (Meta-Model Feature Importance)"):
                st.write("These features had the most impact on determining the predicted accuracy:")
                importances = meta_model.model.feature_importances_
                feat_importances = pd.Series(importances, index=meta_model.feature_names)
                st.bar_chart(feat_importances.sort_values(ascending=False).head(10))

    with right_col:
        st.subheader("Visualizations")
        
        # Missing Values Heatmap (if small enough)
        if metrics['missing_ratio'] > 0:
            st.write("**Missing Values Pattern**")
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap='viridis', ax=ax)
            st.pyplot(fig)
        
        # Correlation Matrix
        if metrics['features'] < 30:
            st.write("**Correlation Matrix**")
            fig, ax = plt.subplots(figsize=(5, 4))
            numeric_df = df.select_dtypes(include=[np.number])
            if not numeric_df.empty:
                sns.heatmap(numeric_df.corr(), cmap='coolwarm', ax=ax)
                st.pyplot(fig)
            else:
                st.info("No numeric features for correlation.")

    # 3. Data Preview
    with st.expander("Preview Raw Data"):
        st.dataframe(df.head())

else:
    st.info("Please upload a CSV file to begin analysis.")
    st.markdown("""
    #### How it works:
    1. **Upload** your dataset.
    2. **Profiler** extracts quality metrics (Imbalance, Missingness, Noise).
    3. **DQI Index** gives you a 0-100 quality score.
    4. **Meta-Learner** predicts how well a Random Forest would perform on this data *before* you even train one.
    5. **Recommendations** suggest fixes.
    """)
