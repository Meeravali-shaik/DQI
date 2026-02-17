# Automated DQI Framework & Performance Prediction

This project implements an intelligent framework for assessing dataset quality and predicting machine learning performance **before users write a single line of training code**.  

It uses a **Meta-Learning** approach: the system has been trained on real-world datasets (from the OpenML benchmark) to learn the complex relationship between a dataset's "messiness" (missing values, imbalance, etc.) and the final accuracy of a machine learning model.

## 🚀 How It Works

### 1. Dataset Profiling
When you upload a CSV file, the **Profiler** engine instantly scans the data without modifying it. It extracts key "Meta-Features" that describe the dataset's complexity:
- **Missing Values Ratio**: How much data is absent?
- **Class Imbalance Score**: Is one target class dominating others?
- **Feature Correlation**: Are features redundant?
- **Skewness**: Is the data distribution normal or distorted?
- **Data Sufficiency**: Do we have enough rows per feature?

### 2. Dataset Quality Index (DQI)
The system calculates a single, interpretable score (0-100) based on these metrics.
- **Score > 80**: Excellent quality, ready for training.
- **Score < 50**: Poor quality, requires significant cleaning.

### 3. Meta-Learning Performance Prediction
Instead of guessing, the app uses a **pre-trained Regression Model (Random Forest)**.
- This meta-model has "studied" many real-world datasets (like *Breast Cancer*, *Titanic*, *Letter Recognition*).
- It knows, for example, that *high class imbalance + low sample size* usually leads to a 15-20% drop in accuracy.
- Using this knowledge, it **predicts the expected accuracy** your model will achieve on the uploaded data.

### 4. Smart Recommendations
Based on the specific flaws detected, the **Recommendation Engine** provides targeted advice:
- *“High Correlation detected → Use PCA or feature selection.”*
- *“Severe Imbalance → Apply SMOTE oversampling.”*

---

## 🛠️ Installation & Usage

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Application**:
   ```bash
   streamlit run app.py
   ```

3. **(Optional) Re-Train the Meta-Model**:
   To make the AI smarter by learning from more datasets, run:
   ```bash
   python build_real_meta_model.py
   ```
   This will download fresh datasets from OpenML, profile them, and update the prediction brain.

## 📂 Project Structure
- `src/profiler.py`: Extracts statistical meta-features.
- `src/dqi.py`: Computes the 0-100 quality score.
- `src/meta_learning.py`: The AI brain that predicts performance.
- `build_real_meta_model.py`: Script to fetch real data and train the AI.
- `app.py`: The interactive Streamlit dashboard.
