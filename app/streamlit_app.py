import streamlit as st
import pandas as pd
import os
import sys
import joblib

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils import load_model
from src.preprocessing import preprocess_data
from src.predict import predict_from_raw
from src.evaluate import (
    evaluate_model,
    plot_confusion_matrix,
    plot_roc_curve
)

# Set Streamlit config
st.set_page_config(
    page_title="Telco Churn Prediction Dashboard",
    layout="wide",
    page_icon="📊"
)

st.title("📊 Telco Churn Prediction Dashboard")
st.markdown("""
Explore churn patterns, visualize insights, and predict customer churn using a trained ML model.
""")

# === Load local dataset ===
DATA_PATH = os.path.join("..", "data", "telco_churn.csv")
try:
    df_raw = pd.read_csv(DATA_PATH)
except Exception as e:
    st.error(f"❌ Failed to load dataset: {e}")
    st.stop()

# === Tab layout ===
tabs = st.tabs(["🔍 EDA", "🧪 Train/Evaluate", "📈 Visualizations", "📤 Prediction"])

# === 1. EDA Tab ===
with tabs[0]:
    st.header("🔍 Exploratory Data Analysis")
    st.subheader("Data Preview")
    st.dataframe(df_raw.head())

    st.subheader("Summary Statistics")
    st.dataframe(df_raw.describe(include='all'))

    st.subheader("Missing Values")
    st.dataframe(df_raw.isnull().sum())

# === 2. Train/Evaluate Tab ===
with tabs[1]:
    st.header("🧪 Model Evaluation")

    if 'Churn' in df_raw.columns:
        try:
            scaler = joblib.load('../models/scaler.pkl')
            X_processed, y_true = preprocess_data(df_raw, scaler=scaler, fit_scaler=False)
            model = load_model()

            st.subheader("Evaluation Metrics")
            metrics = evaluate_model(model, X_processed, y_true)
            st.json(metrics)

        except Exception as e:
            st.error(f"Error during evaluation: {e}")
    else:
        st.warning("Ground truth 'Churn' column not found in dataset.")

# === 3. Visualizations Tab ===
with tabs[2]:
    st.header("📈 Visualizations")

    if 'Churn' in df_raw.columns:
        scaler = joblib.load(os.path.join(os.path.dirname(__file__), '..', 'models', 'scaler.pkl'))
        X_processed, y_true = preprocess_data(df_raw, scaler=scaler, fit_scaler=False)
        model = load_model()

        st.subheader("🌀 Confusion Matrix")
        fig1 = plot_confusion_matrix(model, X_processed, y_true)
        if fig1:
            st.pyplot(fig1)

        st.subheader("📊 ROC Curve")
        fig2 = plot_roc_curve(model, X_processed, y_true)
        if fig2:
            st.pyplot(fig2)
    else:
        st.info("Ground truth 'Churn' column required for evaluation plots.")

# === 4. Prediction Tab ===
with tabs[3]:
    st.header("📤 Predict Churn (Internal Dataset)")

    try:
        df_result = predict_from_raw(df_raw)
        st.subheader("🔮 Predictions")
        st.dataframe(df_result[['Churn_Prediction', 'Churn_Probability']].head())

        churn_rate = df_result['Churn_Prediction'].mean()
        st.metric("Predicted Churn Rate", f"{churn_rate*100:.2f}%")

        csv = df_result.to_csv(index=False).encode('utf-8')
        st.download_button("Download Predictions CSV", csv, "churn_predictions.csv", "text/csv")

    except Exception as e:
        st.error(f"❌ Prediction Error: {e}")
