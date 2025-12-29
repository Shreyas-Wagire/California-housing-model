import streamlit as st
import pandas as pd
import joblib

# Load trained model & pipeline
model = joblib.load("model.pkl")
pipeline = joblib.load("pipeline.pkl")

st.set_page_config(page_title="California House Price AI")

st.title("🏡 California House Price Estimator")
st.write("Just answer a few simple questions and we will estimate the price.")

# =============================
# Simple customer inputs
# =============================

city = st.selectbox("📍 Where is the house located?", 
                    ["Los Angeles", "San Francisco", "San Diego", "Sacramento", "Fresno"])

near_ocean = st.selectbox("🌊 Is the house near the ocean?", ["Yes", "No"])

house_age = st.slider("🏠 How old is the house? (years)", 0, 100, 20)

house_size = st.slider("📐 House size (square meters)", 20, 500, 120)

family_size = st.slider("👨‍👩‍👧 How many people live there?", 1, 10, 3)

income_level = st.selectbox("💰 Household income level",
                            ["Low", "Medium", "High", "Very High"])

# =============================
# Convert simple inputs to ML features
# =============================

# City → lat/long mapping
city_map = {
    "Los Angeles": (-118.25, 34.05),
    "San Francisco": (-122.42, 37.77),
    "San Diego": (-117.16, 32.71),
    "Sacramento": (-121.49, 38.58),
    "Fresno": (-119.77, 36.74)
}

longitude, latitude = city_map[city]

# Income conversion
income_map = {
    "Low": 2.0,
    "Medium": 4.0,
    "High": 7.0,
    "Very High": 10.0
}

median_income = income_map[income_level]

# Ocean proximity
if near_ocean == "Yes":
    ocean_proximity = "NEAR OCEAN"
else:
    ocean_proximity = "INLAND"

# Convert size to rooms & bedrooms
total_rooms = house_size * 5
total_bedrooms = total_rooms * 0.2
households = family_size
population = family_size * 3

# =============================
# Prediction button
# =============================

if st.button("Predict House Price"):
    input_df = pd.DataFrame({
        "longitude": [longitude],
        "latitude": [latitude],
        "housing_median_age": [house_age],
        "total_rooms": [total_rooms],
        "total_bedrooms": [total_bedrooms],
        "population": [population],
        "households": [households],
        "median_income": [median_income],
        "ocean_proximity": [ocean_proximity]
    })

    transformed = pipeline.transform(input_df)
    price = model.predict(transformed)[0]

    st.success(f"🏡 Estimated House Value: **${price:,.0f}**")
