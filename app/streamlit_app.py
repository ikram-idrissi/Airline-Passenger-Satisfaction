"""Airline Passenger Satisfaction: the only Streamlit application of the project.

Run from the project root: python app/launch.py
"""

from pathlib import Path
import html
import sys
import streamlit as st

HERE = Path(__file__).resolve().parent
HEADER_PATH = HERE / "assets" / "header_airplane.png"
PROJECT_ROOT = HERE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CATEGORIES, CONTINUOUS
from src.inference import DISPLAY, has_rating, load_model, predict

SERVICES_LEFT = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
]
SERVICES_RIGHT = [
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]
st.set_page_config(
    page_title="Airline Passenger Satisfaction",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(
    "<style>" + (HERE / "styles.css").read_text(encoding="utf-8") + "</style>",
    unsafe_allow_html=True,
)

# The banner is cropped from the approved UI mockup and includes the airplane.
st.image(str(HEADER_PATH), width="stretch")
st.markdown(
    '<div class="airline-subtitle">Enter passenger information and rate the services.</div>',
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_model_cached():
    """Load the saved pipeline once per server process."""
    return load_model()


def service_field(name, default=4):
    """One compact row with rating 0–5. 0 means 'not applicable'."""
    label_col, value_col = st.columns([3, 1], vertical_alignment="center")
    with label_col:
        st.markdown(
            f'<div class="field-name">{html.escape(name)}</div>',
            unsafe_allow_html=True,
        )
    with value_col:
        return st.number_input(
            name,
            min_value=0,
            max_value=5,
            value=default,
            step=1,
            label_visibility="collapsed",
            key="rating_" + name,
        )


def inline_select(label, options, key):
    """Label on the left, input on the right—matching the reference mockup."""
    label_area, input_area = st.columns([1.05, 1.30], vertical_alignment="center")
    with label_area:
        st.markdown(
            f'<div class="field-name">{html.escape(label)}</div>',
            unsafe_allow_html=True,
        )
    with input_area:
        return st.selectbox(label, options, key=key, label_visibility="collapsed")


def inline_number(label, initial, key, minimum=0, maximum=100000):
    """Label on the left, integer input on the right."""
    label_area, input_area = st.columns([1.05, 1.30], vertical_alignment="center")
    with label_area:
        st.markdown(
            f'<div class="field-name">{html.escape(label)}</div>',
            unsafe_allow_html=True,
        )
    with input_area:
        return st.number_input(
            label,
            min_value=minimum,
            max_value=maximum,
            value=initial,
            step=1,
            key=key,
            label_visibility="collapsed",
        )


# Unbuffered keyed widgets rerun on changes, so stale predictions disappear immediately.
with st.container(key="passenger_form"):
    passenger_area, flight_area = st.columns([2.25, 1.02], gap="medium")
    with passenger_area:
        st.markdown(
            '<div class="section-title">Passenger Information</div>',
            unsafe_allow_html=True,
        )
        pleft, pright = st.columns(2, gap="medium")
        with pleft:
            gender = inline_select(
                "Gender", CATEGORIES["Gender"], "gender"
            )
            age = inline_number(
                "Age",
                35,
                "age",
                minimum=CONTINUOUS["Age"][0],
                maximum=CONTINUOUS["Age"][1],
            )
            customer = inline_select(
                "Customer Type", CATEGORIES["Customer Type"], "customer"
            )
        with pright:
            travel = inline_select(
                "Type of Travel", CATEGORIES["Type of Travel"], "travel"
            )
            travel_class = inline_select(
                "Class", CATEGORIES["Class"], "class"
            )
            distance = inline_number(
                "Flight Distance (km)",
                1500,
                "distance",
                minimum=CONTINUOUS["Flight Distance"][0],
                maximum=CONTINUOUS["Flight Distance"][1],
            )
    with flight_area:
        st.markdown(
            '<div class="section-title">Flight Details</div>', unsafe_allow_html=True
        )
        departure = inline_number("Departure Delay (min)", 10, "departure")
        arrival = inline_number("Arrival Delay (min)", 5, "arrival")

    st.markdown('<div class="subtle-separator"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">Service Ratings (0 – 5)</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="small-note">0 = Not applicable · 1 = Poor · 5 = Excellent</div>',
        unsafe_allow_html=True,
    )
    ratings = {}
    defaults_left = [4, 5, 5, 4, 4, 5, 4]
    defaults_right = [4, 5, 4, 5, 5, 5, 5]
    rleft, rright = st.columns(2, gap="medium")
    with rleft:
        for name, default in zip(SERVICES_LEFT, defaults_left):
            ratings[name] = service_field(name, default=default)
    with rright:
        for name, default in zip(SERVICES_RIGHT, defaults_right):
            ratings[name] = service_field(name, default=default)
    submitted = st.button("Predict Satisfaction", key="predict_button", type="primary", width="content")

if not submitted:
    st.markdown(
        '<div class="result-placeholder">Prediction result will appear here.</div>',
        unsafe_allow_html=True,
    )
elif not has_rating(ratings):
    st.warning(
        "Please provide at least one service rating before predicting passenger satisfaction."
    )
else:
    try:
        passenger = {
            "Gender": gender,
            "Age": age,
            "Customer Type": customer,
            "Type of Travel": travel,
            "Class": travel_class,
            "Flight Distance": distance,
            "Departure Delay in Minutes": departure,
            "Arrival Delay in Minutes": arrival,
            **ratings,
        }
        shown = DISPLAY[predict(load_model_cached(), passenger)]
        css = "result-positive" if shown == "Satisfied" else "result-negative"
        st.markdown(
            f'<div class="result-placeholder {css}"><strong>Prediction: {shown}</strong></div>',
            unsafe_allow_html=True,
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
