import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

# 1. MODEL AUR SCALER LOAD KAREIN
@st.cache_resource
def load_model_files():
    try:
        model = joblib.load('random_forest_model.pkl')
        scaler = joblib.load('scaler.pkl')
        return model, scaler
    except Exception as e:
        st.error(f"Model files load nahi ho sakeen: {e}")
        return None, None

model, scaler = load_model_files()

# Interface Coding
st.title("💳 Credit Card Fraud Detection System")
st.write("Enter the transaction PCA components (V1 - V28) and the Amount to analyze.")
st.write("---")

if model is not None and scaler is not None:
    st.subheader("Input Transaction Features")
    
    # 4 Columns Grid
    cols = st.columns(4)
    v_inputs = []

    for i in range(1, 29):
        col_idx = (i - 1) % 4
        with cols[col_idx]:
            val = st.number_input(f"Feature V{i}", value=0.0, step=0.1, key=f"v{i}")
            v_inputs.append(val)

    st.write("---")
    st.subheader("Transaction Amount")
    amount = st.number_input("Amount ($)", value=10.0, step=1.0)

    st.write("---")

    # Prediction Button
    if st.button("Analyse Transaction", type="primary", use_container_width=True):
        # Time feature ko default 0.0 de rahe hain taake total 30 features poore ho jayein
        default_time = 0.0
        
        # Sequence: Time + V1 to V28 + Amount = 30 features
        features_list = [default_time] + v_inputs + [amount]
        
        # Data prepare karein
        input_data = np.array(features_list).reshape(1, -1)
        
        # Scale karein
        input_scaled = scaler.transform(input_data)
        
        # Predict karein
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]
        fraud_prob = probabilities[1]

        # Result display
        st.write("---")
        if prediction == 1:
            st.error(f"🚨 ALERT: This transaction is predicted as **FRAUD**! (Fraud Probability: {fraud_prob:.2%})")
        else:
            st.success(f"✅ SAFE: This transaction appears to be **NORMAL**. (Fraud Probability: {fraud_prob:.2%})")
else:
    st.warning("Pehle 'train.py' chala kar model file banayein.")