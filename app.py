import streamlit as st
import joblib
import numpy as np

model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("💳 Credit Card Fraud Detection System")
st.write("Enter transaction details to predict if it is Fraud or Legit.")

time = st.number_input("Time")
amount = st.number_input("Amount")

v_features = []
for i in range(1, 29):
    v_features.append(st.number_input(f"V{i}"))

if st.button("Predict"):
    amount_scaled = scaler.transform([[amount]])[0][0]
    input_data = np.array([[time] + v_features + [amount_scaled]])

    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Fraud Transaction Detected! Probability: {prob:.2f}")
    else:
        st.success(f"✅ Legit Transaction. Fraud Probability: {prob:.2f}")
