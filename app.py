import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page configuration
st.set_page_config(
    page_title="Indian House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

# Load Trained Model
@st.cache_resource
def load_model():
    return joblib.load('house_price_model.pkl')

try:
    model = load_model()
except Exception as e:
    st.error("Model file 'house_price_model.pkl' not found. Please train the model first in notebook.")
    st.stop()

# Title and Description
st.title("🏠 Indian House Price Prediction System")
st.write("Predict estimated property prices across major Indian tech cities using Machine Learning.")

st.markdown("---")

# Input Form
st.sidebar.header("📍 Property Details")

# Available choices based on our dataset
cities_locations = {
    "Bengaluru": ["Electronic City", "Whitefield", "Indiranagar", "Marathahalli", "HSR Layout"],
    "Mumbai": ["Andheri West", "Bandra West", "Thane West", "Powai", "Borivali"],
    "Delhi": ["Dwarka", "Rohini", "Vasant Kunj", "Lajpat Nagar"],
    "Noida": ["Sector 62", "Sector 150", "Sector 18"],
    "Hyderabad": ["Gachibowli", "HITEC City", "Kondapur"],
    "Chennai": ["Velachery", "OMR"],
    "Chandigarh": ["Sector 17"],
    "Dehradun": ["Rajpur Road"],
    "Indore": ["Vijay Nagar"]
}

# User Selection Inputs
selected_city = st.sidebar.selectbox("Select City", list(cities_locations.keys()))
selected_location = st.sidebar.selectbox("Select Location", cities_locations[selected_city])

total_sqft = st.sidebar.number_input("Total Area (in Sq. Ft.)", min_value=300, max_value=10000, value=1200, step=50)
bhk = st.sidebar.slider("Number of Bedrooms (BHK)", min_value=1, max_value=6, value=2)
bath = st.sidebar.slider("Number of Bathrooms", min_value=1, max_value=6, value=2)

# Main Screen Prediction
st.subheader("📋 Input Summary")
col1, col2, col3 = st.columns(3)
col1.metric("City", selected_city)
col2.metric("Location", selected_location)
col3.metric("Area", f"{total_sqft} sqft")

st.write(f"**BHK:** {bhk} | **Bathrooms:** {bath}")

st.markdown("---")

# Predict Button
if st.button("🚀 Predict Estimated Price"):
    # Prepare input dataframe matching model features
    input_data = pd.DataFrame({
        'city': [selected_city],
        'location': [selected_location],
        'total_sqft': [total_sqft],
        'bhk': [bhk],
        'bath': [bath]
    })
    
    # Make Prediction
    predicted_price = model.predict(input_data)[0]
    
    # Formatting output price
    if predicted_price >= 100:
        crores = predicted_price / 100
        formatted_price = f"₹ {crores:.2f} Crores"
    else:
        formatted_price = f"₹ {predicted_price:.2f} Lakhs"
    
    st.balloons()
    st.success(f"### Estimated Property Price: **{formatted_price}**")

st.markdown("---")
st.caption("Developed for AI/ML Internship Assignment | Model: Random Forest Regressor")