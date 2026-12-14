
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model/house_model.pkl")

# Page configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

# Title
st.title("🏠 House Price Prediction System")

st.write(
    "Enter house details to predict the estimated price."
)

st.divider()

# Input fields
area = st.number_input(
    "House Area (sqft)",
    min_value=100,
    max_value=10000,
    value=1500
)

bedrooms = st.number_input(
    "Number of Bedrooms",
    min_value=1,
    max_value=10,
    value=3
)

bathrooms = st.number_input(
    "Number of Bathrooms",
    min_value=1,
    max_value=10,
    value=2
)

age = st.number_input(
    "House Age (years)",
    min_value=0,
    max_value=100,
    value=5
)

location = st.selectbox(
    "Select Location",
    ["Colombo", "Kandy", "Galle", "Matara", "Negombo"]
)

# Prediction button
if st.button("Predict House Price", type="primary"):

    input_data = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age": age,
        "location": location
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction Completed!")

    st.metric(
        "Estimated House Price",
        f"Rs. {prediction:.2f} Million"
    )

    st.info(
        "This is an estimated value based on the "
        "training dataset, not a professional valuation."
    )
