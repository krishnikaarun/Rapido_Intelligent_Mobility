import streamlit as st
import pandas as pd
import joblib

# Load models
ride_outcome_model = joblib.load("models/ride_outcome_model.pkl")
fare_prediction_model = joblib.load("models/fare_prediction_model.pkl")

# Load encoders
encoders = joblib.load("models/encoders.pkl")   # dict of LabelEncoders

# Define feature sets
cls_features = [
    'day_of_week', 'is_weekend', 'hour_of_day',
    'city', 'pickup_location', 'drop_location',
    'vehicle_type', 'ride_distance_km',
    'estimated_ride_time_min', 'traffic_level',
    'weather_condition', 'surge_multiplier'
]

reg_features = [
    'ride_distance_km', 'estimated_ride_time_min',
    'actual_ride_time_min', 'traffic_level',
    'weather_condition', 'base_fare',
    'surge_multiplier', 'fare_per_km',
    'fare_per_min', 'rush_hour_flag',
    'long_distance_flag', 'location_pair'
]

# Safe encoder wrapper
def safe_encode(le, value):
    if value in le.classes_:
        return le.transform([value])[0]
    else:
        return -1   # unknown category

def encode_input(df):
    for col, le in encoders.items():
        if col in df.columns:
            df[col] = df[col].apply(lambda v: safe_encode(le, v))
    return df

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("✨ Rapido Intelligent Mobility 🚖")
st.markdown("A smart app to predict **ride outcome** and **fare** using ML models.")

st.header("📋 Enter Ride Details")

# Human-readable options
days_of_week = ["Sunday","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday"]
yes_no = {"Yes":1, "No":0}

# City → locations mapping
city_locations = {
    "Chennai": ["Sholinganallur","Guindy","Velachery","T Nagar","Adyar","Tambaram"],
    "Bangalore": ["Whitefield","Koramangala","Indiranagar","MG Road","Electronic City"],
    "Hyderabad": ["Banjara Hills","Gachibowli","Secunderabad","Charminar","Hitech City"]
}

day_of_week = st.selectbox("Day of Week", days_of_week)
is_weekend = st.selectbox("Is Weekend?", list(yes_no.keys()))
hour_of_day = st.slider("Hour of Day", 0, 23, 10)
city = st.selectbox("City", list(city_locations.keys()))
pickup_location = st.selectbox("Pickup Location", city_locations[city])
drop_location = st.selectbox("Drop Location", city_locations[city])
vehicle_type = st.selectbox("Vehicle Type", ["Bike","Auto","Car"])
ride_distance_km = st.number_input("Ride Distance (km)", 0.0, 50.0, 5.0)
estimated_ride_time_min = st.number_input("Estimated Ride Time (min)", 0.0, 120.0, 20.0)
actual_ride_time_min = st.number_input("Actual Ride Time (min)", 0.0, 120.0, 22.0)
traffic_level = st.selectbox("Traffic Level", ["Low","Medium","High"])
weather_condition = st.selectbox("Weather Condition", ["Clear","Rainy","Cloudy"])
base_fare = st.number_input("Base Fare", 0.0, 500.0, 50.0)
surge_multiplier = st.slider("Surge Multiplier", 1.0, 3.0, 1.0)
fare_per_km = st.number_input("Fare per km", 0.0, 50.0, 10.0)
fare_per_min = st.number_input("Fare per min", 0.0, 50.0, 2.0)
rush_hour_flag = st.selectbox("Rush Hour?", list(yes_no.keys()))
long_distance_flag = st.selectbox("Long Distance?", list(yes_no.keys()))
location_pair = f"{pickup_location}-{drop_location}"

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔮 Predict"):
    # Map human-readable inputs to numeric
    input_data = pd.DataFrame({
        "day_of_week":[days_of_week.index(day_of_week)],   # map Sunday→0, Monday→1, etc.
        "is_weekend":[yes_no[is_weekend]],
        "hour_of_day":[hour_of_day],
        "city":[city],
        "pickup_location":[pickup_location],
        "drop_location":[drop_location],
        "vehicle_type":[vehicle_type],
        "ride_distance_km":[ride_distance_km],
        "estimated_ride_time_min":[estimated_ride_time_min],
        "actual_ride_time_min":[actual_ride_time_min],
        "traffic_level":[traffic_level],
        "weather_condition":[weather_condition],
        "base_fare":[base_fare],
        "surge_multiplier":[surge_multiplier],
        "fare_per_km":[fare_per_km],
        "fare_per_min":[fare_per_min],
        "rush_hour_flag":[yes_no[rush_hour_flag]],
        "long_distance_flag":[yes_no[long_distance_flag]],
        "location_pair":[location_pair]
    })

    # Encode categorical inputs safely
    input_data = encode_input(input_data)

    # Outcome prediction
    outcome_pred = ride_outcome_model.predict(input_data[cls_features])
    st.subheader("🚦 Predicted Ride Outcome")
    st.success(f"Booking Status: {outcome_pred[0]}")

    # Fare prediction
    fare_pred = fare_prediction_model.predict(input_data[reg_features])
    st.subheader("💰 Predicted Fare")
    st.info(f"Estimated Fare: ₹ {round(fare_pred[0],2)}")
