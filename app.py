
import os
import pickle
import pandas as pd
import streamlit as st

from datetime import date, time

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Flight Fare Prediction",
    page_icon="✈️",
    layout="wide"
)

# ==========================================
# MODEL LOADING
# ==========================================

MODEL_PATH = "flight_fare_rf_model.pkl"


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    return model


try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# ==========================================
# TRAINING FEATURE ORDER
# ==========================================

model_columns = [
    "Total_Stops",
    "Journey_Day",
    "Journey_Month",
    "Dep_Hour",
    "Dep_Min",
    "Arrival_Hour",
    "Arrival_Min",
    "Duration_Hours",
    "Duration_Mins",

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
    "Vistara Premium economy",

    "Chennai",
    "Delhi",
    "Kolkata",
    "Mumbai",

    "Cochin",
    "Delhi",
    "Hyderabad",
    "Kolkata",
    "New Delhi"
]


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("✈️ Flight Fare Prediction System")

st.write(
    "Predict your flight ticket fare using "
    "a Machine Learning Random Forest Regressor."
)

st.info(
    "Enter your flight details below to estimate "
    "the ticket price."
)

# ==========================================
# FLIGHT DETAILS INPUT
# ==========================================

st.subheader("1. Flight Information")

col1, col2 = st.columns(2)

with col1:

    airline_options = [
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

    airline = st.selectbox(
        "Select Airline",
        airline_options
    )

    source_options = [
        "Banglore",
        "Chennai",
        "Delhi",
        "Kolkata",
        "Mumbai"
    ]

    source = st.selectbox(
        "Source City",
        source_options
    )

    destination_options = [
        "Banglore",
        "Cochin",
        "Delhi",
        "Hyderabad",
        "Kolkata",
        "New Delhi"
    ]

    destination = st.selectbox(
        "Destination City",
        destination_options
    )

with col2:

    stops_options = {
        "Non-stop": 0,
        "1 Stop": 1,
        "2 Stops": 2,
        "3 Stops": 3,
        "4 Stops": 4
    }

    stops_label = st.selectbox(
        "Total Stops",
        list(stops_options.keys())
    )

    total_stops = stops_options[stops_label]

    journey_date = st.date_input(
        "Journey Date",
        value=date.today()
    )

# ==========================================
# TIME INFORMATION
# ==========================================

st.subheader("2. Flight Timing")

col3, col4 = st.columns(2)

with col3:

    departure_time = st.time_input(
        "Departure Time",
        value=time(9, 0)
    )

with col4:

    arrival_time = st.time_input(
        "Arrival Time",
        value=time(12, 0)
    )

# ==========================================
# DURATION INFORMATION
# ==========================================

st.subheader("3. Flight Duration")

col5, col6 = st.columns(2)

with col5:

    duration_hours = st.number_input(
        "Duration Hours",
        min_value=0,
        max_value=100,
        value=3
    )

with col6:

    duration_mins = st.number_input(
        "Duration Minutes",
        min_value=0,
        max_value=59,
        value=0
    )

# ==========================================
# PREDICTION BUTTON
# ==========================================

st.divider()

if st.button(
    "Predict Flight Fare",
    type="primary",
    use_container_width=True
):

    if source == destination:
        st.error(
            "Source and destination cannot be the same."
        )
        st.stop()

    # ======================================
    # NUMERICAL FEATURES
    # ======================================

    input_values = {

        "Total_Stops": total_stops,

        "Journey_Day": journey_date.day,

        "Journey_Month": journey_date.month,

        "Dep_Hour": departure_time.hour,

        "Dep_Min": departure_time.minute,

        "Arrival_Hour": arrival_time.hour,

        "Arrival_Min": arrival_time.minute,

        "Duration_Hours": duration_hours,

        "Duration_Mins": duration_mins
    }

    # ======================================
    # AIRLINE ONE-HOT ENCODING
    # ======================================

    airline_columns = [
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

    for category in airline_columns:
        input_values[category] = int(
            airline == category
        )

    # ======================================
    # SOURCE ONE-HOT ENCODING
    # ======================================

    source_columns = [
        "Chennai",
        "Delhi",
        "Kolkata",
        "Mumbai"
    ]

    for category in source_columns:
        input_values[category] = int(
            source == category
        )

    # ======================================
    # DESTINATION ONE-HOT ENCODING
    # ======================================

    destination_columns = [
        "Cochin",
        "Delhi",
        "Hyderabad",
        "Kolkata",
        "New Delhi"
    ]

    for category in destination_columns:
        input_values[f"Destination_{category}"] = int(
            destination == category
        )

    # ======================================
    # BUILD INPUT DATAFRAME
    # ======================================

    # Destination dummy columns have the same
    # names as some Source dummy columns.
    # Build the final dataframe explicitly.

    input_data = pd.DataFrame([[
        total_stops,
        journey_date.day,
        journey_date.month,
        departure_time.hour,
        departure_time.minute,
        arrival_time.hour,
        arrival_time.minute,
        duration_hours,
        duration_mins,

        *[
            int(airline == category)
            for category in airline_columns
        ],

        *[
            int(source == category)
            for category in source_columns
        ],

        *[
            int(destination == category)
            for category in destination_columns
        ]

    ]], columns=[
        "Total_Stops",
        "Journey_Day",
        "Journey_Month",
        "Dep_Hour",
        "Dep_Min",
        "Arrival_Hour",
        "Arrival_Min",
        "Duration_Hours",
        "Duration_Mins",

        *airline_columns,

        *source_columns,

        "Cochin",
        "Delhi",
        "Hyderabad",
        "Kolkata",
        "New Delhi"
    ])

    # ======================================
    # MODEL FEATURE VALIDATION
    # ======================================

    if input_data.shape[1] != model.n_features_in_:

        st.error(
            f"Feature mismatch! Model expects "
            f"{model.n_features_in_} features, "
            f"but received {input_data.shape[1]}."
        )

        st.stop()

    # ======================================
    # PREDICTION
    # ======================================

    try:

        prediction = model.predict(input_data)[0]

        st.success("Flight fare prediction completed!")

        st.subheader("Estimated Flight Ticket Fare")

        st.markdown(
            f"""
            <div style="
                background-color: #123524;
                padding: 25px;
                border-radius: 12px;
                text-align: center;
            ">
                <h2 style="color: white;">
                    ₹ {prediction:,.2f}
                </h2>
                <p style="color: #d1fae5;">
                    Estimated Ticket Price
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(
            "This is a machine learning estimate. "
            "Actual ticket prices may vary."
        )

        with st.expander("View submitted flight details"):

            st.write({
                "Airline": airline,
                "Source": source,
                "Destination": destination,
                "Stops": stops_label,
                "Journey Date": str(journey_date),
                "Departure": str(departure_time),
                "Arrival": str(arrival_time),
                "Duration": (
                    f"{duration_hours} hours "
                    f"{duration_mins} minutes"
                )
            })

    except Exception as e:

        st.error(
            f"Prediction failed: {e}"
        )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Flight Fare Prediction | "
    "Machine Learning Project | "
    "Random Forest Regressor"
)
