import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from src.profiler import DatasetProfiler
from src.dqi import DQICalculator
from src.meta_learning import MetaLearningModel
from src.recommender import Recommender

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
    target_col = st.sidebar.selectbox("Select Target Column (for Imbalance Check)", ["Auto-Detect"] + list(df.columns))
    target = None if target_col == "Auto-Detect" else target_col

    # Initialize Modules
    with st.spinner("Analyzing Dataset..."):
        profiler = DatasetProfiler(df)
        metrics = profiler.get_profile(target_column=target)
        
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
        
        # Display Metrics Dictionary as a simple dataframe
        display_metrics = {
            "Missing Ratio": f"{metrics['missing_ratio']:.2%}",
            "Imbalance Score (0-1)": f"{metrics['imbalance_score']:.2f}",
            "Avg Correlation": f"{metrics['avg_correlation']:.2f}",
            "Avg Skewness": f"{metrics['avg_skewness']:.2f}",
            "Duplicate Ratio": f"{metrics['duplicate_ratio']:.2%}",
            "Samples/Feature": f"{metrics['samples_to_features']:.2f}"
        }
        st.json(display_metrics)
        
        st.subheader("💡 Recommendations")
        for rec in recommendations:
            st.markdown(rec)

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
