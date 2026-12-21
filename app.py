import streamlit as st
import pandas as pd
import numpy as np
import joblib

import matplotlib.pyplot as plt
import seaborn as sns
# Load trained model
model = joblib.load("heart_disease_model.pkl")

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️"
)

st.title("❤️ Heart Disease Prediction System")

st.write(
    "Enter the dataset attributes to demonstrate "
    "the machine learning prediction."
)

# Patient information
age = st.number_input("Age", 20, 100, 45)

sex = st.selectbox("Sex code", [0, 1])

cp = st.selectbox("Chest pain type", [1, 2, 3, 4])

trestbps = st.number_input(
    "Resting blood pressure", 80, 250, 120
)

chol = st.number_input(
    "Cholesterol", 100, 600, 200
)

fbs = st.selectbox("Fasting blood sugar code", [0, 1])

restecg = st.selectbox("Resting ECG code", [0, 1, 2])

thalach = st.number_input(
    "Maximum heart rate", 50, 250, 150
)

exang = st.selectbox("Exercise-induced angina", [0, 1])

oldpeak = st.number_input(
    "Oldpeak", 0.0, 10.0, 1.0
)

slope = st.selectbox("Slope", [1, 2, 3])

ca = st.selectbox("Number of major vessels", [0, 1, 2, 3])

thal = st.selectbox("Thal category", [3, 6, 7])


if st.button("Predict"):

    patient_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    prediction = model.predict(patient_data)[0]

    probability = model.predict_proba(
        patient_data
    )[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error(
            "The model classified this record "
            "as heart disease."
        )

    else:

        st.success(
            "The model classified this record "
            "as no heart disease."
        )

    st.write(
        f"Model-estimated positive-class probability: "
        f"{probability * 100:.2f}%"
    )

    st.warning(
        "Educational demonstration only. "
        "This prediction is not a medical diagnosis "
        "or a substitute for a doctor's evaluation."
    )
