import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load model and columns
model = joblib.load('delivery_model.pkl')
model_columns = joblib.load('model_columns.pkl')

st.title("Food Delivery Duration Predictor")

st.header("Enter Delivery Details")

city = st.selectbox(
    "Restaurant City",
    ["Los Angeles", "Houston", "San Antonio", "New York", "San Diego",
       "Chicago", "Phoenix", "Philadelphia"]
)

time_of_day = st.selectbox(
    "Time of Day",
    ["Morning", "Afternoon", "Evening", "Night"]
)

prep_time = st.number_input(
    "Restaurant Average Preparation Time (mins)",
    min_value=0
)

precipitation = st.number_input(
    "Weather Precipitation",
    min_value=0.0
)

temperature = st.number_input(
    "Weather Temperature",
    value=25.0
)

estimated_duration = st.number_input(
    "Estimated Delivery Duration",
    min_value=0
)

is_weekend = st.checkbox("Weekend")
has_event = st.checkbox("Special Event")

if st.button("Predict Delivery Duration"):

    input_df = pd.DataFrame(
        np.zeros((1, len(model_columns))),
        columns=model_columns
    )

    input_df['restaurant_avg_prep_time'] = prep_time
    input_df['weather_precipitation'] = precipitation
    input_df['weather_temperature'] = temperature
    input_df['is_weekend'] = int(is_weekend)
    input_df['has_event'] = int(has_event)
    input_df['delivery_duration_estimated'] = estimated_duration

    city_col = f'restaurant_city_{city}'
    if city_col in input_df.columns:
        input_df[city_col] = 1

    tod_col = f'Time_of_Day_{time_of_day}'
    if tod_col in input_df.columns:
        input_df[tod_col] = 1

    prediction = model.predict(input_df)

    st.success(
        f"Predicted Delivery Duration: {prediction[0]:.0f} minutes"
    )
