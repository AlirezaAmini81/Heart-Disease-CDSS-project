import streamlit as st

def apply_css():
    st.markdown(
        """
        <style>
        .stApp { background: #f5f7fb; }
        .block-container { padding-top: 1rem; max-width: 1500px; }


        .stApp, .stMarkdown, .stText, p, label {
            color: #1d2939;
        }
        h1, h2, h3, h4, h5, h6 {
            color: #101828;
        }
        div[data-testid="stMarkdownContainer"] p,
        div[data-testid="stMarkdownContainer"] li,
        div[data-testid="stCaptionContainer"],
        div[data-testid="stWidgetLabel"] p,
        div[data-testid="stWidgetLabel"] label,
        label[data-testid="stWidgetLabel"] {
            color: #344054 !important;
        }
        div[data-testid="stWidgetLabel"] p,
        label[data-testid="stWidgetLabel"] {
            font-weight: 700;
            margin-bottom: .35rem;
        }
        div[data-testid="stNumberInput"] label,
        div[data-testid="stSelectbox"] label {
            color: #344054 !important;
            opacity: 1 !important;
        }
        div[data-testid="stNumberInput"] input,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] {
            color: #000000;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 8px;
            border-color: #e3e8f2;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
        }
        div[data-testid="stTabs"] div[role="tablist"] {
            gap: .7rem;
            background: #eef3fb;
            border: 1px solid #d7e0ee;
            border-radius: 8px;
            padding: .45rem;
            margin-bottom: 1rem;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            background: #ffffff;
            border: 1px solid #dbe4f0;
            border-radius: 8px;
            color: #26344d !important;
            font-size: 1rem;
            font-weight: 750;
            padding: .85rem 1.25rem;
            opacity: 1 !important;
            transition: background-color .16s ease, border-color .16s ease, box-shadow .16s ease, transform .16s ease;
        }
        div[data-testid="stTabs"] button[role="tab"] p {
            color: #26344d !important;
        }
        div[data-testid="stTabs"] button[role="tab"]:hover {
            background: #f8fbff;
            border-color: #8fb4e8;
            box-shadow: 0 6px 16px rgba(37, 99, 169, .12);
            transform: translateY(-1px);
        }
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            background: #fff5f5;
            border-color: #ff3b45;
            box-shadow: inset 0 -3px 0 #ff3b45;
        }
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p {
            color: #d8202c !important;
        }
        .header {
            background: transparent;
            border: 0;
            border-radius: 0;
            padding: .7rem 1rem 1.15rem;
            margin-bottom: .8rem;
            text-align: center;
        }
        .header h1 {
            color: #101828;
            font-size: 2.25rem;
            line-height: 1.1;
            margin: 0;
            font-weight: 850;
        }
        .header p {
            color: #475467 !important;
            font-size: 1.05rem;
            margin: .45rem auto 0;
            max-width: 620px;
        }
        .risk-title-high { color: #c91827; font-size: 2.3rem; font-weight: 850; }
        .risk-title-medium { color: #d97706; font-size: 2.3rem; font-weight: 850; }
        .risk-title-low { color: #16834f; font-size: 2.3rem; font-weight: 850; }
        .risk-probability { font-size: 4.5rem; font-weight: 850; line-height: 1; margin: .4rem 0; }
        .muted { color: #667085; }
        .mini-card {
            border: 1px solid #e3e8f2;
            border-radius: 8px;
            padding: .95rem 1rem;
            margin-bottom: .8rem;
            background: white;
        }
        .recommendation-high { background: #fff0f2; border: 1px solid #ffd2d8; border-radius: 8px; padding: 1rem; margin-top: 1rem; }
        .recommendation-medium { background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px; padding: 1rem; margin-top: 1rem; }
        .recommendation-low { background: #eefbf5; border: 1px solid #cfecdd; border-radius: 8px; padding: 1rem; margin-top: 1rem; }
        .clinical-summary {
            background: #f8fbff;
            border: 1px solid #dce7f4;
            border-radius: 8px;
            padding: 1rem;
            line-height: 1.65;
        }
        .next-steps-low { background: #eefbf5; border: 1px solid #cfecdd; border-radius: 8px; padding: 1rem; }
        .next-steps-medium { background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px; padding: 1rem; }
        .next-steps-high { background: #fff0f2; border: 1px solid #ffd2d8; border-radius: 8px; padding: 1rem; }
        .step-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: .75rem;
            margin-top: .75rem;
        }
        .step {
            background: rgba(255,255,255,.75);
            border: 1px solid #d6ecdf;
            border-radius: 8px;
            padding: .75rem;
            font-weight: 650;
        }
        .driver-row {
            display: grid;
            grid-template-columns: 1.4rem 1fr auto auto;
            align-items: center;
            gap: .55rem;
            padding: .58rem 0;
            border-bottom: 1px solid #edf1f7;
            font-size: .92rem;
        }
        .driver-name { color: #1d2939; font-weight: 650; }
        .driver-value { color: #667085; font-size: .84rem; }
        .arrow { font-size: 1.25rem; font-weight: 850; }
        .arrow.up { color: #c91827; }
        .arrow.down { color: #16834f; }
        .impact {
            border-radius: 6px;
            padding: .25rem .5rem;
            font-size: .75rem;
            font-weight: 750;
            white-space: nowrap;
        }
        .impact-high {
        background: #d0d0d0;
        color: #1a1a1a;
        border: 1px solid #616161;
        font-weight: 700;
        padding: 4px 10px;
        }
        .impact-medium {
        background: #eeeeee;
        color: #4d4d4d;
        border: 1px solid #b0b0b0;
        font-weight: 500;
        padding: 4px 10px;
        }
        .impact-low {
        background: #fafafa;
        color: #767676;
        border: 1px solid #e0e0e0;
        font-weight: 400;
        padding: 4px 10px;
        }
        .footer-note {
            text-align: center;
            color: #475467;
            padding: .8rem;
            font-size: .9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )