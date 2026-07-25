import streamlit as st
import joblib
import numpy as np
import pandas as pd

# 1. Page Configuration
st.set_page_config(page_title="Breast Cancer Detection App", page_icon="🎗️", layout="centered")

st.title("🎗️ Smart Breast Cancer Diagnosis System")
st.write("This application utilizes an optimized XGBoost pipeline to assist medical professionals in classifying breast tumors.")

# 2. Load the Saved Pipeline Components
@st.cache_resource
def load_pipeline():
    try:
        # تحميل الملف الذي يحتوي على (الموديل، الـ Scaler، وأسماء الميزات)
        saved_data = joblib.load('breast_cancer_xgb_pipeline.joblib')
        return saved_data
    except FileNotFoundError:
        st.error("❌ Saved model file 'breast_cancer_xgb_pipeline.joblib' not found. Please ensure it is in the same folder as app.py.")
        return None

pipeline_data = load_pipeline()

if pipeline_data is not None:
    model = pipeline_data['model']
    scaler = pipeline_data['scaler']
    features = pipeline_data['features']

    st.sidebar.header("📋 Clinical Feature Inputs")
    st.sidebar.write("Please enter the measurements for the required features:")

    # 3. Dynamically create input fields ONLY for the filtered features
    input_values = []
    for feat in features:
        # تحويل اسم الميزة ليكون منسقاً بشكل جميل في الواجهة
        display_name = feat.replace('_', ' ').title()
        val = st.sidebar.number_input(f"{display_name}", min_value=0.0, max_value=5000.0, value=1.0, step=0.1)
        input_values.append(val)
    
    # 4. Diagnosis and Prediction Button
    if st.button("🔄 Run Diagnostic Analysis"):
        # تحويل المدخلات إلى مصفوفة وتطبيق الـ Scaler المحفوظ عليها تلقائياً
        raw_input = np.array([input_values])
        scaled_input = scaler.transform(raw_input)

        # عمل التوقع باستخدام موديل XGBoost
        prediction = model.predict(scaled_input)
        probabilities = model.predict_proba(scaled_input)[0]
        
        malignant_prob = probabilities[1] * 100
        benign_prob = probabilities[0] * 100

        # 5. Display Results
        st.subheader("📊 Predicted Medical Outcome:")
        
        if prediction[0] == 1: 
            st.error(f"⚠️ High Probability of Malignant Tumor")
            st.metric(label="Malignancy Confidence Level", value=f"{malignant_prob:.2f}%")
            st.write("🔴 **Recommendation:** Immediate further laboratory analysis and histological confirmation are highly recommended.")
        else:
            st.success(f"✅ High Probability of Benign Tumor")
            st.metric(label="Benign Confidence Level", value=f"{benign_prob:.2f}%")
            st.write("🟢 **Recommendation:** Clinical metrics indicate stability. Please continue with routine periodic monitoring.")

st.markdown("---")
st.caption("Disclaimer: This application is a decision-support tool powered by machine learning and does not replace professional medical advice.")