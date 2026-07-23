import streamlit as st
from shared.css import apply_css
from shared.data import train_heart_model
from shared.utils import (
    patient_inputs,
    patient_explanation,
    get_default_patient,
)
from tabs.patient_assessment import render as patient_assessment
from tabs.model_information import render as model_information
from tabs.fairness_and_validation import render as fairness_and_validation

st.set_page_config(
    page_title="Heart Disease Risk Explorer",
    page_icon="heart",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_css()

st.markdown(
    """
    <div class="header">
        <h1>Heart Disease Risk Explorer</h1>
        <p>Patient risk assessment for clinical decision support</p>
    </div>
    """,
    unsafe_allow_html=True,
)

assessment_tab, model_tab, fairness_tab = st.tabs(
    ["Patient Assessment", "Model Information", "Fairness & Validation"]
)

with assessment_tab:
    patient_assessment()

with model_tab:
    model_information()

with fairness_tab:
    fairness_and_validation()


