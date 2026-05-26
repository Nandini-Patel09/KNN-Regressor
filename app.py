import streamlit as st
import pickle
import numpy as np

# Load model and scaler
model = pickle.load(open("models/knn_model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

st.title("Heart Disease Prediction using KNN")

st.write("Enter patient details below:")

# Input fields
age = st.number_input("Age", min_value=1, max_value=120, value=25)

sex = st.selectbox(
    "Sex",
    ["Male", "Female"]
)

sex = 1 if sex == "Male" else 0

cp = st.selectbox(
    "Chest Pain Type",
    [0, 1, 2, 3]
)

trestbps = st.number_input(
    "Resting Blood Pressure",
    value=120
)

chol = st.number_input(
    "Cholesterol",
    value=200
)

fbs = st.selectbox(
    "Fasting Blood Sugar > 120",
    [0, 1]
)

restecg = st.selectbox(
    "Rest ECG",
    [0, 1, 2]
)

thalach = st.number_input(
    "Maximum Heart Rate",
    value=150
)

exang = st.selectbox(
    "Exercise Induced Angina",
    [0, 1]
)

oldpeak = st.number_input(
    "Old Peak",
    value=1.0
)

slope = st.selectbox(
    "Slope",
    [0, 1, 2]
)

ca = st.selectbox(
    "Number of Major Vessels",
    [0, 1, 2, 3]
)

thal = st.selectbox(
    "Thal",
    [0, 1, 2, 3]
)

# Prediction button
if st.button("Predict"):

    features = np.array([[
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalach,
        exang,
        oldpeak,
        slope,
        ca,
        thal
    ]])

    # Scale input
    scaled_features = scaler.transform(features)

    # Prediction
    prediction = model.predict(scaled_features)

    st.success(f"Predicted Value: {prediction[0]:.2f}")