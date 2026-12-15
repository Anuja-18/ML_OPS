import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "best_machine_failure_model_v1.joblib")
model = joblib.load(model_path)

st.title("Wellness Tourism Package Purchase Prediction")
st.write("""
This application predicts the likelihood of a customer purchasing the new Wellness Tourism Package.
Fill in the customer attributes below to make a prediction.
""")

# Group inputs into columns for clean presentation
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
    typeof_contact = st.selectbox("Type of Contact", ["Self Inquiry", "Company Invited"])
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    duration_pitch = st.number_input("Duration of Pitch (mins)", min_value=0, max_value=120, value=15, step=1)
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    num_person = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=3, step=1)
    prop_star = st.selectbox("Preferred Property Star Rating", [3, 4, 5])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])

with col2:
    num_trips = st.number_input("Number of Annual Trips", min_value=1, max_value=20, value=3, step=1)
    passport = st.selectbox("Holds Valid Passport?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    own_car = st.selectbox("Owns a Car?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    num_children = st.number_input("Number of Children Visiting", min_value=0, max_value=5, value=1, step=1)
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    monthly_income = st.number_input("Monthly Income (INR)", min_value=0, max_value=200000, value=25000, step=1000)
    satisfaction = st.slider("Pitch Satisfaction Score", 1, 5, 3)
    product_pitched = st.selectbox("Product Pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
    followups = st.number_input("Number of Follow-ups", min_value=0, max_value=10, value=3, step=1)

# Match features list with training
input_data = pd.DataFrame([{
    "Age": age,
    "TypeofContact": typeof_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": num_person,
    "PreferredPropertyStar": prop_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": num_trips,
    "Passport": passport,
    "OwnCar": own_car,
    "NumberOfChildrenVisiting": num_children,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
    "PitchSatisfactionScore": satisfaction,
    "ProductPitched": product_pitched,
    "NumberOfFollowups": followups
}])

if st.button("Predict Wellness Package Purchase"):
    prediction = model.predict(input_data)[0]
    result = "Will Purchase Wellness Package" if prediction == 1 else "Will Not Purchase Wellness Package"
    
    st.subheader("Prediction Result:")
    if prediction == 1:
        st.success(f"🎯 Prediction: **{result}**")
    else:
        st.warning(f"❌ Prediction: **{result}**")
