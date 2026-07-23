import io

import numpy as np
import pandas as pd
import streamlit as st

from shared.constants import (
    FEATURES,
    FEATURE_LABELS,
    SEX,
    CHEST_PAIN,
    YES_NO,
    REST_ECG,
    SLOPE,
    THAL,
)

def label_value(feature, value):
    categorical = {
        "sex": SEX,
        "cp": CHEST_PAIN,
        "fbs": YES_NO,
        "restecg": REST_ECG,
        "exang": YES_NO,
        "slope": SLOPE,
        "thal": THAL,
    }
    if feature in categorical:
        return categorical[feature][int(value)]
    if feature == "oldpeak":
        return f"{value:.2f}"
    return f"{value:.0f}"

def get_default_patient(df):
    categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
    numerical_cols = ['age', 'trestbps', 'chol','thalach', 'oldpeak']   
    return {
    **{col: int(round(df[col].mean())) for col in numerical_cols},
    **{col: int(df[col].mode().iloc[0]) for col in categorical_cols}
    }

def patient_inputs(defaults =None):
    if defaults is None:
        defaults = {}
    st.markdown("### Patient Information")
    st.caption("Adjust the values to test an individual patient scenario.")

    age = st.slider("Age (years)", 20, 100, defaults.get("age", 63))
    trestbps = st.slider("Resting BP (mmHg)", 80, 220, defaults.get("trestbps", 150))
    chol = st.slider("Cholesterol (mg/dL)", 100, 600, defaults.get("chol", 260))
    thalach = st.slider("Max Heart Rate (thalach)", 60, 230, defaults.get("thalach", 150))
    oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 7.0, float(defaults.get("oldpeak", 0.68)), step=0.1)
    
    sex_options = [0, 1]
    sex = st.selectbox("Sex", sex_options, format_func=lambda x: SEX[x],
                       index=sex_options.index(defaults.get("sex", 0)))
    
    cp_options = [1, 2, 3, 4]
    cp = st.selectbox("Chest Pain Type", cp_options, format_func=lambda x: CHEST_PAIN[x],
                      index=cp_options.index(defaults.get("cp", 1)))
    

    
    fbs_options = [0, 1]
    fbs = st.selectbox("Fasting Blood Sugar > 120", fbs_options, format_func=lambda x: YES_NO[x],
                       index=fbs_options.index(defaults.get("fbs", 1)))
    
    restecg_options = [0, 1, 2]
    restecg = st.selectbox("Resting ECG", restecg_options, format_func=lambda x: REST_ECG[x],
                           index=restecg_options.index(defaults.get("restecg", 0)))
    
    exang_options = [0, 1]
    exang = st.selectbox("Exercise-Induced Angina", exang_options, format_func=lambda x: YES_NO[x],
                         index=exang_options.index(defaults.get("exang", 1)))
    
    slope_options = [1, 2, 3]
    slope = st.selectbox("Slope (ST Slope)", slope_options, format_func=lambda x: SLOPE[x],
                         index=slope_options.index(defaults.get("slope", 3)))
    
    ca_options = [0, 1, 2, 3]
    ca = st.selectbox("Major Vessels (ca)", ca_options,
                      index=ca_options.index(defaults.get("ca", 0)))
    
    thal_options = [3, 6, 7]
    thal = st.selectbox("Thalassemia", thal_options, format_func=lambda x: THAL[x],
                        index=thal_options.index(defaults.get("thal", 3)))

    return pd.DataFrame(
        [{
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
            "chol": chol, "fbs": fbs, "restecg": restecg, "thalach": thalach,
            "exang": exang, "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
        }],
        columns=FEATURES,
    )


def patient_explanation(patient, model, scaler):
    scaled_patient = scaler.transform(patient)
    contributions = scaled_patient[0] * model.coef_[0]

    explanation = pd.DataFrame(
        {
            "Feature": FEATURES,
            "Label": [FEATURE_LABELS[f] for f in FEATURES],
            "Value": [label_value(f, patient.iloc[0][f]) for f in FEATURES],
            "Contribution": contributions,
        }
    )
    explanation["Absolute Contribution"] = explanation["Contribution"].abs()

    high_cutoff = explanation["Absolute Contribution"].quantile(0.75)
    medium_cutoff = explanation["Absolute Contribution"].quantile(0.45)
    explanation["Impact"] = np.select(
        [
            explanation["Absolute Contribution"] >= high_cutoff,
            explanation["Absolute Contribution"] >= medium_cutoff,
        ],
        ["High Impact", "Moderate Impact"],
        default="Low Impact",
    )
    return explanation


def impact_badge(impact):
    class_name = {
        "High Impact": "impact-high",
        "Moderate Impact": "impact-medium",
        "Low Impact": "impact-low",
    }[impact]
    return f'<span class="impact {class_name}">{impact}</span>'


def driver_row(row, direction):
    arrow = "up" if direction == "increase" else "down"
    sign = "&#8593;" if direction == "increase" else "&#8595;"
    return f"""
    <div class="driver-row">
        <span class="arrow {arrow}">{sign}</span>
        <span class="driver-name">{row["Label"]}</span>
        <span class="driver-value">{row["Value"]}</span>
        {impact_badge(row["Impact"])}
    </div>
    """



def make_report(probability, risk_label, confidence, top_increasing, top_reducing):
    increasing_text = ", ".join(top_increasing["Label"].head(3)) or "None"
    reducing_text = ", ".join(top_reducing["Label"].head(3)) or "None"
    return f"""Heart Disease Risk Explorer Report

Prediction: {risk_label}
Estimated probability: {probability:.0%}
Confidence level: {confidence}

Main factors increasing risk:
{increasing_text}

Main factors reducing risk:
{reducing_text}

Interpretation:
This output supports clinical review. It is not a diagnosis and should not replace professional medical judgment.
"""


def plot_to_download(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    buffer.seek(0)
    return buffer



