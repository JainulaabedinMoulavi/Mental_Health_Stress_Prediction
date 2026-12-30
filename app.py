import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Mental Health Stress Prediction",
    page_icon="🧠"
)
st.title("🧠 Mental Health Stress Prediction")
st.write("Predict your stress level using Machine Learning.")

##Load model
model_data = joblib.load("mental_health_model.pkl")

model = model_data["model"]
scaler = model_data["Scaler"]
features = model_data["features"]

st.success("Machine Learning Model Loaded successfully")

##User input fields
st.subheader("Enter your Details")

user_input = {}

for feature in features:
    user_input[feature] = st.number_input(
        feature,
        value=0,
        step=1
    )

# Create predict button
st.subheader("stress Prediction")
if st.button("Predict stress level"):

    input_df = pd.DataFrame([user_input])

    input_df = input_df[features]

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)

    stress_level = prediction[0]

    if stress_level == 0:
        st.success("Low Stress Level")

    elif stress_level == 1:
        st.success("Medium Stress Level")

    elif stress_level == 2:
        st.success("High Stress Level")
