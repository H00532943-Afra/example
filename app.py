import json
import math
from pathlib import Path

import streamlit as st


st.set_page_config(page_title="HIV Five-Year Outcome Demo", layout="wide")

MODEL = json.loads(Path(__file__).with_name("model_data.json").read_text(encoding="utf-8"))


def model_probability(numbers, categories):
    logit = MODEL["intercept"]
    for name, (median, mean, scale, weight) in MODEL["numeric"].items():
        value = numbers.get(name, median)
        logit += (value - mean) / scale * weight
    for name, value in categories.items():
        logit += MODEL["categories"][name][value]
    return 1 / (1 + math.exp(-logit))


st.title("HIV Five-Year Outcome Demo")
st.caption("Logistic Regression coursework demo. Use fictional profiles only.")

st.subheader("Hypothetical profile")
st.caption("Run the fitted Logistic Regression model using the same baseline inputs as Notebook 02.")

with st.form("hypothetical_profile"):
    demographic, access, baseline = st.columns(3)
    with demographic:
        age = st.number_input("Age", min_value=15, max_value=80, value=35)
        gender = st.selectbox("Gender", list(MODEL["categories"]["Gender"]))
        country = st.selectbox("Country", list(MODEL["categories"]["Country"]))
        education = st.selectbox("Education level", list(MODEL["categories"]["Education_Level"]))

    with access:
        income = st.selectbox("Income group", list(MODEL["categories"]["Income_Group"]))
        residence = st.radio("Residence", ["Urban", "Rural"], horizontal=True)
        insurance = st.radio("Insurance", ["Yes", "No"], horizontal=True)
        distance = st.number_input("Distance to clinic (km)", 0.0, 150.0, 10.0, step=0.5)

    with baseline:
        diagnosis_year = st.number_input("Diagnosis year", 1990, 2024, 2015)
        cd4 = st.number_input("Baseline CD4 count", 0, 800, 200)
        viral_load = st.number_input("Baseline viral load", 5000, 1000000, 50000, step=1000)

    submitted = st.form_submit_button("Predict outcome", type="primary")

if submitted:
    numbers = {
        "Age": age,
        "Urban_Residence": int(residence == "Urban"),
        "Insurance_Status": int(insurance == "Yes"),
        "Distance_To_Clinic_KM": distance,
        "Diagnosis_Year": diagnosis_year,
        "Baseline_CD4_Count": cd4,
        "Log10_Baseline_Viral_Load": math.log10(1 + viral_load),
    }
    categories = {
        "Gender": gender,
        "Country": country,
        "Income_Group": income,
        "Education_Level": education,
    }
    score = model_probability(numbers, categories)
    if score > 0.5:
        st.warning("Predicted class 1 · Death within five years")
    else:
        st.info("Predicted class 0 · No death recorded within five years")
    st.caption(f"Model score for Class 1: {score:.2%} · Class 1 cutoff: above 50%")
