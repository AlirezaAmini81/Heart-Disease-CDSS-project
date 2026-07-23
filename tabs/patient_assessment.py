from shared.data import train_heart_model
from shared.utils import (
    patient_inputs,
    patient_explanation,
    get_default_patient,
    driver_row,
    make_report
)
import streamlit as st

def render():
    try:
        app = train_heart_model()
    except Exception as exc:
        st.error(
            "The app could not load the UCI Cleveland dataset. Check your internet connection, then rerun the Streamlit app."
        )
        st.exception(exc)
        st.stop()

    df = app["df"]
    model = app["model"]
    scaler = app["scaler"]
    metrics = app["metrics"]
    fairness = app["fairness"]

    default_patient = get_default_patient(df)

    left, middle, right = st.columns([1.05, 1.75, 1.65], gap="medium")

    with left:
        with st.container(border=True, height=870):
            st.info("These values are used as input for the prediction model.")
            patient = patient_inputs(defaults=default_patient)


    patient_scaled = scaler.transform(patient)
    probability = float(model.predict_proba(patient_scaled)[0, 1])

    if probability >= 0.6:
        risk_label, risk_class, risk_color = "HIGH RISK", "risk-title-high", "#c91827"
    elif probability >= 0.4:
        risk_label, risk_class, risk_color = "MEDIUM RISK", "risk-title-medium", "#d97706"
    else:
        risk_label, risk_class, risk_color = "LOW RISK", "risk-title-low", "#16834f"

    confidence_score = min(abs(probability - 0.5) * 2, 1)


    if confidence_score >= 0.5:
        confidence = "High"
        confidence_color = "#16834f"
    elif confidence_score >= 0.25:
        confidence = "Moderate"
        confidence_color = "#d97706"
    else:
        confidence = "Low"
        confidence_color = "#c91827"
    uncertainty_width = 0.08 if confidence == "High" else 0.12 if confidence == "Medium" else 0.18
    risk_low = max(0, probability - uncertainty_width)
    risk_high = min(1, probability + uncertainty_width)

    explanation = patient_explanation(patient, model, scaler)
    increasing = explanation[explanation["Contribution"] > 0].sort_values(
        "Contribution", ascending=False
    )
    reducing = explanation[explanation["Contribution"] < 0].sort_values("Contribution")

    with middle:
        with st.container(border=True):
            st.markdown("### Heart Disease Risk")
            risk_col, confidence_col = st.columns([1.55, 1], gap="large")
            with risk_col:
                st.markdown(f'<div class="{risk_class}">{risk_label}</div>', unsafe_allow_html=True)
                st.markdown("### of Heart Disease")
                st.markdown(
                    f'<div class="risk-probability" style="color:{risk_color};">{probability:.0%}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown('<span class="muted">Estimated probability</span>', unsafe_allow_html=True)
            with confidence_col:
                st.markdown(
                    f"""
                    <div class="mini-card">
                        <b>Confidence</b><br>
                        <span style="font-size:1.4rem;color:{confidence_color};font-weight:800;">{confidence}</span>
                    </div>
                    <div class="mini-card">
                        <b>Risk Range</b><br>
                        <span style="font-size:1.2rem;">{risk_low:.0%} - {risk_high:.0%}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if risk_label == "HIGH RISK":
                recommendation = "Further cardiovascular evaluation recommended."
                recommendation_class = "recommendation-high"
            elif risk_label == "MEDIUM RISK":
                recommendation = "Elevated risk detected. Consider follow-up assessment."
                recommendation_class = "recommendation-medium"
            else:
                recommendation = "Continue routine monitoring and compare with clinical findings."
                recommendation_class = "recommendation-low"

            
            st.markdown(
                f'<div class="{recommendation_class}"><b>Recommendation</b><br>{recommendation}</div>',
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown("### Clinical Summary")
            top_inc = ", ".join(increasing["Label"].head(3).str.lower()) or "no strong increasing factors"
            top_red = ", ".join(reducing["Label"].head(2).str.lower()) or "no strong reducing factors"
            st.markdown(
                f"""
                <div class="clinical-summary">
                    The patient is classified as <b style="color:{risk_color};">{risk_label.lower()}</b>
                    for heart disease with an estimated probability of <b>{probability:.0%}</b>.
                    The strongest factors increasing risk are <b>{top_inc}</b>.
                    Protective factors include <b>{top_red}</b>.
                    This should support the doctor in deciding whether more evaluation is needed.
                </div>
                """,
                unsafe_allow_html=True,
            )
        
        if risk_label == "HIGH RISK":
            next_steps_class = "next-steps-high"
            next_steps = [
                "Urgent cardiology referral",
                "ECG and stress testing",
                "Review medications and BP control",
                "Discuss lifestyle changes immediately",
            ]
        elif risk_label == "MEDIUM RISK":
            next_steps_class = "next-steps-medium"
            next_steps = [
                "Clinical judgment recommended — model is uncertain",
                "Consider follow-up in 3–6 months",
                "Monitor cholesterol and blood pressure",
                "Discuss family history and lifestyle risk factors",
            ]
        else:
            next_steps_class = "next-steps-low"
            next_steps = [
                "Routine annual check-up sufficient",
                "Maintain healthy diet and exercise",
                "Monitor blood pressure periodically",
                "Reassess if new symptoms develop",
            ]

        steps_html = "".join(f'<div class="step">{s}</div>' for s in next_steps)
        st.markdown(
            f"""
            <div class="{next_steps_class}">
                <b>Suggested Next Steps</b>
                <div class="step-grid">
                    {steps_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        with st.container(border=True):
            st.markdown("#### Key Drivers of This Prediction")
            st.markdown("<h3><u>Factors Increasing Risk:</u></h3>", unsafe_allow_html=True)
            for _, row in increasing.head(5).iterrows():
                st.markdown(driver_row(row, "increase"), unsafe_allow_html=True)
            st.markdown("<h3><u>Factors Reducing Risk:</u></h3>", unsafe_allow_html=True)
            for _, row in reducing.head(4).iterrows():
                st.markdown(driver_row(row, "reduce"), unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("### About This Prediction")
            st.progress(confidence_score)
            st.write(f"Confidence Level: **{confidence}**")
            st.caption(
                "This prediction is not a diagnosis. It is a decision-support tool to assist clinical judgment."
            )
            st.download_button(
                "Export Report",
                data=make_report(probability, risk_label, confidence, increasing, reducing),
                file_name="heart_disease_prediction_report.txt",
                mime="text/plain",
                use_container_width=True,
            )

    st.markdown(
        '<div class="footer-note">For clinical decision-support prototyping only. Not a substitute for professional medical judgment.</div>',
        unsafe_allow_html=True,
    )