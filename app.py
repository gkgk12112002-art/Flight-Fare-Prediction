
import pickle
from datetime import date, time

import pandas as pd
import streamlit as st


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

@st.cache_resource
def load_model():
    with open("flight_fare_rf_model.pkl", "rb") as file:
        return pickle.load(file)


model = load_model()

# Preserve the exact feature order used during training
model_columns = list(model.feature_names_in__)


# --------------------------------------------------
# Application interface
# --------------------------------------------------

st.set_page_config(
    page_title="Flight Fare Prediction",
    page_icon="✈️",
    layout="centered"
)

st.title("✈️ Flight Fare Prediction System")

st.caption(
    "Estimate flight ticket prices using a trained "
    "Random Forest Regression model."
)

st.info(
    "This model was trained on historical flight data. "
    "Its estimates may not reflect current market prices."
)

st.subheader("Enter Flight Details")

# Airline categories from training dataset
airlines = [
    "Air Asia",
    "Air India",
    "GoAir",
    "IndiGo",
    "Jet Airways",
    "Jet Airways Business",
    "Multiple carriers",
    "Multiple carriers Premium economy",
    "SpiceJet",
    "Trujet",
    "Vistara",
    "Vistara Premium economy"
]

sources = [
    "Banglore",
    "Chennai",
    "Delhi",
    "Kolkata",
    "Mumbai"
]

destinations = [
    "Banglore",
    "Cochin",
    "Delhi",
    "Hyderabad",
    "Kolkata",
    "New Delhi"
]

stops_mapping = {
    "Non-stop": 0,
    "1 stop": 1,
    "2 stops": 2,
    "3 stops": 3,
    "4 stops": 4
}


# --------------------------------------------------
# User inputs
# --------------------------------------------------

airline = st.selectbox("Airline", airlines)

col1, col2 = st.columns(2)

with col1:
    source = st.selectbox("Source City", sources)

with col2:
    destination = st.selectbox("Destination City", destinations)

journey_date = st.date_input(
    "Journey Date",
    value=date(2019, 5, 1)
)

col3, col4 = st.columns(2)

with col3:
    departure_time = st.time_input(
        "Departure Time",
        value=time(9, 0)
    )

with col4:
    arrival_time = st.time_input(
        "Arrival Time",
        value=time(14, 0)
    )

col5, col6 = st.columns(2)

with col5:
    duration_hours = st.number_input(
        "Duration (Hours)",
        min_value=0,
        max_value=50,
        value=2
    )

with col6:
    duration_minutes = st.number_input(
        "Duration (Minutes)",
        min_value=0,
        max_value=59,
        value=30
    )

stops = st.selectbox(
    "Total Stops",
    list(stops_mapping.keys())
)


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if st.button("Predict Flight Fare", type="primary"):

    if source == destination:
        st.error("Source and destination cannot be the same.")

    else:
        # Numerical features
        numeric_values = [
            stops_mapping[stops],
            journey_date.day,
            journey_date.month,
            departure_time.hour,
            departure_time.minute,
            arrival_time.hour,
            arrival_time.minute,
            duration_hours,
            duration_minutes
        ]

        # Airline one-hot encoding
        airline_values = [
            int(airline == category)
            for category in airlines[1:]
        ]

        # Source one-hot encoding
        source_values = [
            int(source == category)
            for category in sources[1:]
        ]

        # Destination one-hot encoding
        destination_values = [
            int(destination == category)
            for category in destinations[1:]
        ]

        # Maintain the original training feature order.
        # Duplicate city names are intentional: source and
        # destination were encoded separately during training.
        feature_values = (
            numeric_values
            + airline_values
            + source_values
            + destination_values
        )

        input_data = pd.DataFrame(
            [feature_values],
            columns=model_columns
        )

        if len(model_columns) != 29:
            st.error("Unexpected model feature count.")
        else:
            prediction = model.predict(input_data)[0]

            st.success(
                f"Estimated Flight Fare: ₹{prediction:,.2f}"
            )
