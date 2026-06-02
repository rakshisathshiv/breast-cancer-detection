import streamlit as st
import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer

# Load model and data
model = joblib.load("breast_cancer_model.pkl")
data = load_breast_cancer()
features = data.feature_names

st.set_page_config(page_title="Breast Cancer Predictor", layout="wide")
st.title("🩺 Breast Cancer Prediction App")
st.markdown("Enter the tumor features to predict if it's **malignant** or **benign**.")

# Inputs
user_input = []
cols = st.columns(2)  # Two-column layout
for i, feature in enumerate(features):
    with cols[i % 2]:
        val = st.slider(
            f"{feature}",
            float(data.data[:, i].min()),
            float(data.data[:, i].max()),
            float(data.data[:, i].mean())
        )
        user_input.append(val)

# Prediction
if st.button("🔍 Predict"):
    input_array = np.array(user_input).reshape(1, -1)
    prediction = model.predict(input_array)[0]
    prob = model.predict_proba(input_array)[0][prediction]
    result = "🔴 Malignant" if prediction == 1 else "🟢 Benign"
    st.subheader(f"Prediction: {result}")
    st.write(f"Confidence: **{prob:.2%}**")
