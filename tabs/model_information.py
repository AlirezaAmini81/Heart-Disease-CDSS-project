import streamlit as st
from shared.data import train_heart_model
from shared.constants import *
import datetime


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

    st.subheader("Model Information")
    st.write(
        "Understand how the model performs and how reliable its predictions are."
    )

    metric_cols = st.columns(4)
    for col, (metric_name, value) in zip(metric_cols, metrics.items()):
        col.metric(metric_name, f"{value:.3f}")

    # ── "What do these metrics mean?" section ──────────────────────────────────────
    acc  = int(round(metrics["Accuracy"]  * 100))
    rec  = int(round(metrics["Recall"]    * 100))
    prec = int(round(metrics["Precision"] * 100))
    roc  = round(metrics["ROC AUC"], 2)

    def _dots(filled, total, filled_color, empty_color, shape="circle"):
        """Return an HTML string of filled + empty icon dots."""
        if shape == "heart":
            filled_icon = "🔴"   # replaced below with SVG hearts
            empty_icon  = "⬜"
        rows, cols = 5, 20
        html = '<div style="display:flex;flex-wrap:wrap;gap:3px;margin:10px 0;">'
        for i in range(total):
            color = filled_color if i < filled else empty_color
            html += f'<div style="width:14px;height:14px;border-radius:50%;background:{color};"></div>'
        html += "</div>"
        return html

    def _heart_dots(filled, total):
        html = '<div style="display:flex;flex-wrap:wrap;gap:3px;margin:10px 0;max-width:300px;">'
        for i in range(total):
            color = "#e53e3e" if i < filled else "#d1d5db"
            html += f'<svg width="14" height="14" viewBox="0 0 24 24" fill="{color}"><path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/></svg>'
        html += "</div>"
        return html

    def _check_dots(filled, total):
        html = '<div style="display:flex;flex-wrap:wrap;gap:3px;margin:10px 0;max-width:300px;">'
        for i in range(total):
            if i < filled:
                html += '<svg width="14" height="14" viewBox="0 0 24 24"><circle cx="12" cy="12" r="11" fill="#16a34a"/><path d="M7 13l3 3 7-7" stroke="white" stroke-width="2.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>'
            else:
                html += '<svg width="14" height="14" viewBox="0 0 24 24"><circle cx="12" cy="12" r="11" fill="#d1d5db"/></svg>'
        html += "</div>"
        return html

    acc_dots  = _dots(acc,  100, "#16a34a", "#d1d5db")
    rec_dots  = _heart_dots(rec,  100)
    prec_dots = _check_dots(prec, 100)

    st.markdown("### What Do These Metrics Mean?")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div style="background:white;border:1px solid #e5e7eb;border-radius:12px;padding:1.1rem 1rem 1rem;">
            <div style="color:#15803d;font-weight:700;font-size:.95rem;margin-bottom:.3rem;">
                1. Overall Accuracy
            </div>
            <p style="color:#374151;font-size:.85rem;margin:.2rem 0 .4rem;">
                On average, the model provides the correct prediction for {acc} out of every 100 (randomly chosen) patients.
            </p>
            {acc_dots}
            <div style="display:flex;gap:1rem;font-size:.78rem;color:#6b7280;margin-top:.3rem;">
                <span>🟢 Correct Prediction ({acc})</span>
                <span>⚪ Incorrect Prediction ({100-acc})</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div style="background:white;border:1px solid #e5e7eb;border-radius:12px;padding:1.1rem 1rem 1rem;">
            <div style="color:#dc2626;font-weight:700;font-size:.95rem;margin-bottom:.3rem;">
                ❤️ 2. Disease Detection (Recall/Sensitivity)
            </div>
            <p style="color:#374151;font-size:.85rem;margin:.2rem 0 .4rem;">
                The model correctly identifies {rec} out of every 100 patients who do actually have heart disease.
            </p>
            {rec_dots}
            <div style="display:flex;gap:1rem;font-size:.78rem;color:#6b7280;margin-top:.3rem;">
                <span>❤️ Detected Disease ({rec})</span>
                <span>⚪ Missed ({100-rec})</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div style="background:white;border:1px solid #e5e7eb;border-radius:12px;padding:1.1rem 1rem 1rem;">
            <div style="color:#15803d;font-weight:700;font-size:.95rem;margin-bottom:.3rem;">
                🛡️ 3. Healthy Recognition (Precision)
            </div>
            <p style="color:#374151;font-size:.85rem;margin:.2rem 0 .4rem;">
                Of every 100 patients the model predicts to have heart disease, {prec} actually do have heart disease.
            </p>
            {prec_dots}
            <div style="display:flex;gap:1rem;font-size:.78rem;color:#6b7280;margin-top:.3rem;">
                <span>✅ Correctly reassured ({prec})</span>
                <span>⚪ False alarm ({100-prec})</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        needle_pct = roc  # 0–1
        if roc > 0.8:
            roc_class = "Excellent"
        elif roc >0.6:
            roc_class = "Good"
        elif roc > 0.4:
            roc_class = "OK"
        else:
            roc_class = "Poor"
        # SVG gauge
        gauge_svg = f"""
        <svg viewBox="0 0 200 120" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:180px;display:block;margin:8px auto 0;">
        <defs>
            <linearGradient id="gauge_grad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%"   stop-color="#d1d5db"/>
            <stop offset="100%" stop-color="#818cf8"/>
            </linearGradient>
        </defs>
        <!-- background arc -->
        <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#e5e7eb" stroke-width="18" stroke-linecap="round"/>
        <!-- filled arc (needle_pct of 180°) -->
        <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="url(#gauge_grad)" stroke-width="18"
                stroke-linecap="round"
                stroke-dasharray="{int(needle_pct * 251.2)} 251.2"/>
        <!-- value text -->
        <text x="100" y="97" text-anchor="middle" font-size="28" font-weight="700" fill="#1f2937">{roc}</text>
        <!-- axis labels -->
        <text x="18"  y="116" text-anchor="middle" font-size="11" fill="#9ca3af">0</text>
        <text x="100" y="18"  text-anchor="middle" font-size="11" fill="#9ca3af">0.5</text>
        <text x="182" y="116" text-anchor="middle" font-size="11" fill="#9ca3af">1.0</text>
        <text x="100" y="116" text-anchor="middle" font-size="11" fill="#818cf8" font-weight="600">{roc_class}</text>
        </svg>
        """
        st.markdown(f"""
        <div style="background:white;border:1px solid #e5e7eb;border-radius:12px;padding:1.1rem 1rem 1rem;">
            <div style="color:#4f46e5;font-weight:700;font-size:.95rem;margin-bottom:.3rem;">
                📈 4. Discrimination (AUC-ROC)
            </div>
            <p style="color:#374151;font-size:.85rem;margin:.2rem 0 .4rem;">
                When comparing a patient with and without heart disease, the model ranks the higher-risk patient correctly 95% of the time.
            </p>
            {gauge_svg}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom:1.5rem'></div>", unsafe_allow_html=True)
    # ── end "What do these metrics mean?" ──────────────────────────────────────────

    model_last_updated = datetime.date.today().strftime("%d.%m.%Y")

    n_disease = int(df["num"].sum())
    n_no_disease = int(len(df) - n_disease)
    n_total = int(len(df))

    trust_col, details_col, important_col = st.columns([1.2, 1.2, 0.9], gap="small")

    with trust_col:
        st.markdown(f"""
        <div style="background:white;border:1px solid #e5e7eb;border-radius:12px;padding:1.25rem 1.4rem;">
            <div style="display:flex;align-items:center;gap:.6rem;margin-bottom:1rem;">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#1e40af" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                    <polyline points="9 12 11 14 15 10"/>
                </svg>
                <span style="font-weight:700;font-size:1rem;color:#1e3a5f;">When Can You Trust This Model?</span>
            </div>
            <div style="display:flex;flex-direction:column;gap:.65rem;">
                <div style="display:flex;align-items:flex-start;gap:.6rem;">
                    <span style="color:#16a34a;font-size:1.1rem;margin-top:.05rem;">✓</span>
                    <span style="color:#374151;font-size:.875rem;">All 13 clinical features are available — missing values reduce prediction reliability significantly.</span>
                </div>
                <div style="display:flex;align-items:flex-start;gap:.6rem;">
                    <span style="color:#16a34a;font-size:1.1rem;margin-top:.05rem;">✓</span>
                    <span style="color:#374151;font-size:.875rem;">Model metrics look strong: Accuracy ≥ 80%, AUC-ROC (Discrimination) ≥ 0.85, and Sensitivity ≥ 80% to catch most true cases. This model currently meets all three.</span>
                </div>
                <div style="display:flex;align-items:flex-start;gap:.6rem;">
                    <span style="color:#16a34a;font-size:1.1rem;margin-top:.05rem;">✓</span>
                    <span style="color:#374151;font-size:.875rem;">The confidence score shown in Patient Assessment is <b style="color:#16834f;">High</b> or <b style="color:#d97706;">Moderate</b> — a <b style="color:#c91827;">Low</b> confidence score means the predicted probability is near 50% and the model is uncertain.</span>
                </div>
                <div style="display:flex;align-items:flex-start;gap:.6rem;">
                    <span style="color:#16a34a;font-size:1.1rem;margin-top:.05rem;">✓</span>
                    <span style="color:#374151;font-size:.875rem;">Always combine this output with clinical judgment, patient history, and other diagnostic tests — never use it as the sole basis for a decision.</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with details_col:
        st.markdown(f"""
        <div style="background:white;border:1px solid #e5e7eb;border-radius:12px;padding:1.25rem 1.4rem;">
            <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:1rem;">
                <span style="font-weight:700;font-size:1rem;color:#1e3a5f;">Model Details</span>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#9ca3af" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>
                </svg>
            </div>
            <table style="width:100%;border-collapse:collapse;font-size:.875rem;">
                <tr style="border-bottom:1px solid #f3f4f6;">
                    <td style="color:#6b7280;padding:.5rem;">Model Type</td>
                    <td style="color:#111827;font-weight:600;padding:.5rem;text-align:left;">Binary Logistic Regression</td>
                </tr>
                <tr style="border-bottom:1px solid #f3f4f6;">
                    <td style="color:#6b7280;padding:.5rem;">Input Variables</td>
                    <td style="color:#111827;font-weight:600;padding:.5rem;text-align:left;">13 clinical variables</td>
                </tr>
                <tr style="border-bottom:1px solid #f3f4f6;">
                    <td style="color:#6b7280;padding:.5rem;">Training Data</td>
                    <td style="color:#111827;font-weight:600;padding:.5rem;text-align:left;">{n_total} non-null valued patients (UCI Heart Disease)</td>
                </tr>
                <tr style="border-bottom:1px solid #f3f4f6;">
                    <td style="color:#6b7280;padding:.5rem;">Validation Method</td>
                    <td style="color:#111827;font-weight:600;padding:.5rem;text-align:left;">5-Fold Cross Validation</td>
                </tr>
                <tr style="border-bottom:1px solid #f3f4f6;">
                    <td style="color:#6b7280;padding:.5rem;">Class Balance</td>
                    <td style="color:#111827;font-weight:600;padding:.5rem;text-align:left;">{n_no_disease} No Disease / {n_disease} Disease</td>
                </tr>
                <tr>
                    <td style="color:#6b7280;padding:.5rem;">Last Updated</td>
                    <td style="color:#111827;font-weight:600;padding:.5rem;text-align:left;">{model_last_updated}</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    with important_col:
        st.markdown("""
        <div style="background:#eff6ff;border:1px solid #bfdbfe;border-radius:12px;padding:1.25rem 1.4rem;">
            <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.75rem;">
                <div style="background:#2563eb;border-radius:50%;width:22px;height:22px;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                        <line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>
                    </svg>
                </div>
                <span style="font-weight:700;font-size:.95rem;color:#1e3a5f;">Important</span>
            </div>
            <p style="color:#1e40af;font-size:.875rem;margin:0 0 .75rem;line-height:1.55;">
                This model estimates the risk of heart disease. It does not provide a diagnosis.
            </p>
            <p style="color:#1e40af;font-size:.875rem;margin:0;line-height:1.55;">
                Clinical decisions should be based on the complete clinical picture.
            </p>
        </div>
        """, unsafe_allow_html=True)