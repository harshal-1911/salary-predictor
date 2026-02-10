import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("salary_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Salary Prediction App", layout="centered")

st.title("🎓 Campus Placement Salary Predictor")
st.write("Predict salary (LPA) for **placed students** using Linear Regression")

tier_mapping = {
    "Tier 1": 3,
    "Tier 2": 2,
    "Tier 3": 1
}



# Input fields
hsc = st.number_input("HSC Percentage", 0.0, 100.0, 70.0)
degree = st.number_input("Degree Percentage", 0.0, 100.0, 70.0)
ssc = st.number_input("SSC Percentage", 0.0, 100.0, 70.0)
work_exp = st.number_input("Work Experience (Months)", 0, 60, 6)
tech = st.slider("Technical Skills Score", 0.0, 10.0, 7.0)
soft = st.slider("Soft Skills Score", 0.0, 10.0, 7.0)
comm = st.slider("Communication Score", 0.0, 10.0, 7.0)
internships = st.number_input("Internships Count", 0, 10, 1)
aptitude = st.slider("Aptitude Score", 0.0, 10.0, 7.0)
college_tier = st.selectbox(   "College Tier", ["Tier 1", "Tier 2", "Tier 3"])

college_tier_encoded = tier_mapping[college_tier]

# Predict button
if st.button("Predict Salary"):
    input_data = np.array([[
        hsc,
        degree,
        ssc,
        work_exp,
        tech,
        soft,
        comm,
        internships,
        aptitude,
        college_tier_encoded
    ]])


    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    st.success(f"💰 Predicted Salary: **₹ {prediction:.2f} LPA**")
