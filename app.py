"""Streamlit app - Wellness Tourism Package purchase prediction.

Loads the model committed to the repository by the pipeline
(tourism_project/deployment/best_model.joblib), collects inputs, stores them
in a DataFrame and shows the predicted purchase probability.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="Wellness Package Predictor", page_icon="🧳")


@st.cache_resource
def load_model():
    return joblib.load(HERE / "best_model.joblib")


model = load_model()
meta_path = HERE / "metrics.json"
threshold = json.loads(meta_path.read_text()).get("threshold", 0.5) if meta_path.exists() else 0.5

st.title("🧳 Wellness Tourism Package Predictor")
st.caption("Visit with Us - estimate whether a customer will buy the Wellness Tourism Package.")

with st.form("customer"):
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age", 18, 80, 35)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital = st.selectbox("Marital status", ["Married", "Single", "Divorced", "Unmarried"])
        occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
        designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
        income = st.number_input("Monthly income", 1000, 200000, 22000, step=500)
        city = st.selectbox("City tier", [1, 2, 3])
        persons = st.number_input("Number of persons visiting", 1, 10, 3)
        children = st.number_input("Children under 5 visiting", 0, 5, 0)
        trips = st.number_input("Trips per year", 0, 25, 3)
    with c2:
        passport = st.selectbox("Valid passport?", ["Yes", "No"])
        own_car = st.selectbox("Owns a car?", ["Yes", "No"])
        star = st.selectbox("Preferred property star", [3.0, 4.0, 5.0])
        contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
        product = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
        duration = st.number_input("Duration of pitch (min)", 1, 130, 15)
        followups = st.number_input("Number of follow-ups", 0, 10, 4)
        pitch_score = st.slider("Pitch satisfaction score", 1, 5, 3)
    submitted = st.form_submit_button("Predict")

if submitted:
    # inputs saved into a DataFrame using the exact training column names
    row = pd.DataFrame([{
        "Age": age, "TypeofContact": contact, "CityTier": city, "DurationOfPitch": duration,
        "Occupation": occupation, "Gender": gender, "NumberOfPersonVisiting": persons,
        "NumberOfFollowups": followups, "ProductPitched": product, "PreferredPropertyStar": star,
        "MaritalStatus": marital, "NumberOfTrips": trips, "Passport": int(passport == "Yes"),
        "PitchSatisfactionScore": pitch_score, "OwnCar": int(own_car == "Yes"),
        "NumberOfChildrenVisiting": children, "Designation": designation, "MonthlyIncome": income,
    }])
    st.subheader("Input data")
    st.dataframe(row)
    proba = float(model.predict_proba(row)[0, 1])
    st.metric("Purchase probability", f"{proba:.1%}")
    if proba >= threshold:
        st.success("Likely to purchase - prioritise this customer for the campaign.")
    else:
        st.warning("Unlikely to purchase - lower priority for the campaign.")
