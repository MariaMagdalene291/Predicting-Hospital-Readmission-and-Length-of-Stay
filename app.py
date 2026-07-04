import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Page Config
st.set_page_config(
    page_title="Hospital Risk Prediction System",
    page_icon="🏥",
    layout="wide"
)

# Advanced Custom CSS Styling
st.markdown("""
<style>

/* Import clean professional font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

/* Global App Styling */
html, body, [class*="css"]  {
    font-family: 'Inter', sans-serif;
}

/* Background with subtle layered gradient */
.stApp {
    background: radial-gradient(circle at top left, #eef2ff, #e0f2fe, #f8fafc);
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a, #1e293b);
    border-right: 1px solid rgba(255,255,255,0.05);
}

section[data-testid="stSidebar"] label {
    color: #e2e8f0 !important;
    font-weight: 500;
    letter-spacing: 0.5px;
}

/* Sidebar Inputs */
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] select {
    background-color: #f8fafc !important;
    border-radius: 8px !important;
}

/* Main Title */
h1 {
    font-size: 48px !important;
    font-weight: 700 !important;
    text-align: center;
    background: linear-gradient(90deg, #2563eb, #0ea5e9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #475569;
    margin-bottom: 50px;
    letter-spacing: 0.5px;
}

/* Modern Glass Card */
.card {
    background: rgba(255, 255, 255, 0.75);
    backdrop-filter: blur(16px);
    border-radius: 24px;
    padding: 35px;
    box-shadow: 0 20px 45px rgba(0,0,0,0.05);
    transition: all 0.3s ease-in-out;
    border: 1px solid rgba(255,255,255,0.3);
}

/* Card Hover Effect */
.card:hover {
    transform: translateY(-5px);
    box-shadow: 0 25px 60px rgba(0,0,0,0.08);
}

/* Section Titles */
.section-title {
    font-size: 22px;
    font-weight: 600;
    color: #0f172a;
    margin-bottom: 20px;
}

/* Metric Container Enhancement */
div[data-testid="metric-container"] {
    background: transparent !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #2563eb, #1d4ed8);
    color: white;
    font-size: 17px;
    border-radius: 10px;
    height: 48px;
    border: none;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    transform: scale(1.02);
    box-shadow: 0 10px 25px rgba(37,99,235,0.4);
}

/* Progress Bar */
div[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #0ea5e9, #2563eb);
}

/* Bar Chart Container */
canvas {
    border-radius: 15px !important;
}

</style>
""", unsafe_allow_html=True)
# Load Models
readmit_model = pickle.load(open("readmission_model.pkl", "rb"))
los_model = pickle.load(open("los_model.pkl", "rb"))
feature_columns = pickle.load(open("feature_columns.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))

# Header Section
st.title("Hospital Readmission & Length of Stay Predictor")
st.markdown('<div class="subtitle"> Clinical Decision Support System</div>', unsafe_allow_html=True)

# Sidebar Inputs
important_features = [
    "age",
    "gender",
    "ethnicity",
    "admissionheight",
    "admissionweight",
    "hospitaladmitsource",
    "unittype",
    "unitvisitnumber",
    "hospitaldischargeoffset"
]

st.sidebar.header(" Patient Information")

input_data = {}

for col in important_features:

    if col in encoders:
        options = encoders[col].classes_
        selected = st.sidebar.selectbox(col.replace("_"," ").title(), options)
        input_data[col] = encoders[col].transform([selected])[0]

    elif col == "age":
        input_data[col] = st.sidebar.slider("Age", 0, 100, 30)

    elif col == "unitvisitnumber":
        input_data[col] = st.sidebar.slider("Unit Visit Number", 1, 10, 1)

    else:
        input_data[col] = st.sidebar.number_input(col.replace("_"," ").title(), value=0.0)

# Fill unused features
for col in feature_columns:
    if col not in important_features:
        input_data[col] = 0

input_df = pd.DataFrame([input_data])
input_df = input_df[feature_columns]

# 
# Prediction

if st.button(" Analyze Patient Risk"):

    readmit_pred = readmit_model.predict(input_df)[0]
    los_pred = los_model.predict(input_df)[0]
    prob = readmit_model.predict_proba(input_df)[0][1]

    st.markdown("---")

    col1, col2 = st.columns(2)

    #  CARD 1 
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Readmission Risk")

        if readmit_pred == 1:
            st.error("High Risk")
        else:
            st.success("Low Risk")

        st.progress(int(prob * 100))
        st.write(f"Probability: **{round(prob*100,2)}%**")
        st.markdown('</div>', unsafe_allow_html=True)

    # CARD 2 
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("🛏 Estimated Length of Stay")

        los_display = round(max(los_pred, 0),2)
        st.metric("Predicted Days", f"{los_display} Days")

        if los_display > 7:
            st.error("Long Hospitalization Expected")
        elif los_display > 3:
            st.warning("Moderate Stay Expected")
        else:
            st.success("Short Stay Expected")

        st.markdown('</div>', unsafe_allow_html=True)

    #  OVERALL STATUS 
    st.markdown("###  Overall Patient Status")

    risk_score = prob + (los_pred / 10)

    if risk_score > 1:
        st.error("🔴 Critical Condition – Immediate Attention Required")
    elif risk_score > 0.6:
        st.warning("🟡 Moderate Risk – Monitor Closely")
    else:
        st.success("🟢 Stable Condition")

    # VISUALIZATION
    st.markdown("### 📊 Readmission Probability Breakdown")

    chart_data = pd.DataFrame({
        "Percentage": [prob * 100, (1 - prob) * 100]
    }, index=["Readmit", "No Readmit"])

    st.bar_chart(chart_data)