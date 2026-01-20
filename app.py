import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("model/wine_cultivar_model.pkl")
scaler = joblib.load("model/scaler.pkl")

st.title("🍷 Wine Cultivar Origin Prediction System")

st.write("Enter the wine's chemical properties:")

# User inputs
alcohol = st.number_input("Alcohol", 10.0, 15.0, 13.0)
malic_acid = st.number_input("Malic Acid", 0.5, 6.0, 2.0)
ash = st.number_input("Ash", 1.0, 3.5, 2.3)
alcalinity = st.number_input("Alcalinity of Ash", 10.0, 30.0, 18.0)
color_intensity = st.number_input("Color Intensity", 1.0, 13.0, 5.0)
proline = st.number_input("Proline", 300, 1700, 750)

# Predict
if st.button("Predict Cultivar"):
    input_data = np.array([[alcohol, malic_acid, ash, alcalinity, color_intensity, proline]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    st.success(f"Predicted Wine Cultivar: **Cultivar {prediction + 1}**")
