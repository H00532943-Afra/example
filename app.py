import json
import math
from pathlib import Path

import streamlit as st


st.set_page_config(page_title="HIV Outcomes | Model Demo", page_icon="📊", layout="wide")

MODEL = json.loads(Path(__file__).with_name("model_data.json").read_text(encoding="utf-8"))


def model_probability(numbers, categories):
    logit = MODEL["intercept"]
    for name, (median, mean, scale, weight) in MODEL["numeric"].items():
        value = numbers.get(name, median)
        logit += (value - mean) / scale * weight
    for name, value in categories.items():
        logit += MODEL["categories"][name][value]
    return 1 / (1 + math.exp(-logit))


def percentage(number, total):
    return f"{number / total:.2%}" if total else "0.00%"


st.title("HIV Outcomes Modeling Demo")
st.write("Explore a coursework model for the dataset’s recorded five-year mortality outcome.")
st.info("Use hypothetical profiles only. This coursework model is for demonstration and has no clinical validation.")

prediction, evaluation, data_quality = st.tabs(["Try a profile", "Model results", "Data quality"])

with prediction:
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

        submitted = st.form_submit_button("Run model", type="primary")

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
        st.metric("Model score for outcome 1", f"{score:.2%}")
        st.write(f"Class at the notebook’s 50% cutoff: **{int(score >= 0.5)}**")
        st.caption("The score is the model’s output. Its calibration for individual risk is unknown.")

with evaluation:
    st.subheader("Held-out test results")
    st.write(
        "Using the settings evaluated in Notebook 02, Decision Tree, Logistic Regression, KNN, and the "
        "tuned Decision Tree each reached 95.17% accuracy and 0% recall. They matched "
        "the majority-class baseline and missed all 4,864 positive test records."
    )
    st.subheader("Explore the Logistic Regression cutoff")
    st.caption("These comparisons are exploratory and use the same 100,800 held-out records.")
    thresholds = MODEL["thresholds"]
    cutoff = st.select_slider(
        "Score cutoff", options=[int(value) for value in thresholds],
        value=50, format_func=lambda value: f"{value}%",
    )
    (tn, fp), (fn, tp) = thresholds[str(cutoff)]
    accuracy, precision, recall, f1 = st.columns(4)
    accuracy.metric("Accuracy", percentage(tn + tp, tn + fp + fn + tp))
    precision.metric("Precision", percentage(tp, tp + fp))
    recall.metric("Recall", percentage(tp, tp + fn))
    f1.metric("F1 score", percentage(2 * tp, 2 * tp + fp + fn))
    st.table({
        "Observed outcome": ["0", "1"],
        "Predicted 0": [tn, fn],
        "Predicted 1": [fp, tp],
    })
    if tp + fp == 0:
        st.caption("Precision is displayed as 0% when the model predicts no positives.")

with data_quality:
    st.subheader("Workbook audit")
    a, b, c = st.columns(3)
    a.metric("Source rows", "505,000")
    b.metric("Unique patient rows retained", "504,000")
    c.metric("Recorded positive outcomes", "4.83%")
    st.table({
        "Quality issue": ["Exact duplicate rows", "Blank cells", "Inconsistent labels", "Invalid values"],
        "Count": [1000, 3011, 1531, 1000],
        "Treatment": [
            "Removed repeated rows",
            "Preserved as missing in the cleaned file",
            "Standardized capitalization, spaces and gender abbreviations",
            "Set invalid values to missing",
        ],
    })
    st.caption(
        "Notebook 02 learned predictor imputation and scaling from training data. "
        "It used baseline fields and grouped matching predictor profiles to keep them in the same split."
    )
