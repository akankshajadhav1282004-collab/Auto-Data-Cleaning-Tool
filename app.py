"""
app.py
------
Auto Data Cleaning Tool — Streamlit UI
MSc Data Science | Redesigned with vibrant, clear, beautiful UI
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import io
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from data_loader import load_file, get_dataset_overview, get_summary_statistics
from missing_handler import get_missing_report, has_missing
from outlier_detector import get_outlier_report
from suggestion_engine import generate_suggestions, SEVERITY_EMOJI
from cleaner import auto_clean, apply_suggestions

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataClean Pro",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Global CSS — warm cream + deep teal + vivid coral accent palette
# Crystal-clear typography, NO dark backgrounds that hide text
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ═══════════════════════════════════════
   FONTS
═══════════════════════════════════════ */
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,700;0,9..144,900;1,9..144,400&family=DM+Sans:wght@300;400;500;600;700&display=swap');

/* ═══════════════════════════════════════
   CSS VARIABLES
═══════════════════════════════════════ */
:root {
    --cream:        #FDFAF4;
    --cream-dark:   #F5EFE0;
    --teal:         #0B5563;
    --teal-mid:     #0D7A8A;
    --teal-light:   #E6F4F7;
    --coral:        #E8503A;
    --coral-light:  #FFF0EE;
    --gold:         #D4A017;
    --gold-light:   #FFF9E6;
    --green:        #1A7A4A;
    --green-light:  #E6F5EE;
    --text-dark:    #1A1A2E;
    --text-mid:     #3D3D5C;
    --text-light:   #6B6B8A;
    --border:       #D8D0C0;
    --shadow:       0 4px 24px rgba(11,85,99,0.10);
    --shadow-lg:    0 8px 40px rgba(11,85,99,0.15);
}

/* ═══════════════════════════════════════
   GLOBAL RESET
═══════════════════════════════════════ */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: var(--text-dark) !important;
}

.stApp {
    background: var(--cream) !important;
}

/* ═══════════════════════════════════════
   SIDEBAR
═══════════════════════════════════════ */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, var(--teal) 0%, #0D5E6E 60%, #093F4D 100%) !important;
    border-right: none !important;
    box-shadow: 4px 0 20px rgba(11,85,99,0.25);
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stMarkdown li,
[data-testid="stSidebar"] label {
    color: #E8F4F7 !important;
    font-size: 14px;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
    font-family: 'Fraunces', serif !important;
}

[data-testid="stSidebar"] .stSelectbox > div > div,
[data-testid="stSidebar"] .stSlider > div {
    background: rgba(255,255,255,0.12) !important;
    border: 1px solid rgba(255,255,255,0.25) !important;
    border-radius: 10px;
    color: white !important;
}

[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label {
    color: #C8E8EF !important;
    font-weight: 500;
    font-size: 13px;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.2) !important;
}

/*File uploader in sidebar */
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.10) !important;
    border: 2px dashed rgba(255,255,255,0.40) !important;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] * {
    color: #E8F4F7 !important;
}

/* Change the WHITE background block of the file uploader */
[data-testid="stSidebar"] [data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] {
    background-color: rgba(255, 255, 255, 0.1) !important;  /* change to any color */
    border-radius: 12px !important;
}

/* Change the inner content container */
[data-testid="stSidebar"] [data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] div {
    background-color: transparent !important;  /* removes extra white layers */
}
/* Change "Browse files" button background */
[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background-color: rgba(255, 255, 255, 0.2) !important;  /* change this */
    color: #FFFFFF !important;  /* text color */
    border: 1px solid #FFFFFF !important;
    border-radius: 10px !important;
}

/* On hover */
[data-testid="stSidebar"] [data-testid="stFileUploader"] button:hover {
    background-color: rgba(255, 255, 255, 0.35) !important;
}                        

/* ═══════════════════════════════════════
   MAIN HEADINGS
═══════════════════════════════════════ */
h1, h2, h3, h4 {
    font-family: 'Fraunces', serif !important;
    color: var(--teal) !important;
    letter-spacing: -0.5px;
}

h1 { font-size: 2.6rem !important; font-weight: 900 !important; }
h2 { font-size: 1.8rem !important; font-weight: 700 !important; }
h3 { font-size: 1.3rem !important; font-weight: 700 !important; }

/* ═══════════════════════════════════════
   METRIC CARDS
═══════════════════════════════════════ */
[data-testid="metric-container"] {
    background: #FFFFFF !important;
    border: 1.5px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 20px 24px !important;
    box-shadow: var(--shadow) !important;
    transition: transform 0.2s, box-shadow 0.2s;
}
[data-testid="metric-container"]:hover {
    transform: translateY(-3px);
    box-shadow: var(--shadow-lg) !important;
}

[data-testid="metric-container"] [data-testid="stMetricLabel"] {
    color: var(--text-light) !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.8px !important;
}

[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: var(--teal) !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
    font-family: 'Fraunces', serif !important;
}

[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: 13px !important;
    font-weight: 600 !important;
}

/* ═══════════════════════════════════════
   TABS
═══════════════════════════════════════ */
[data-baseweb="tab-list"] {
    background: var(--cream-dark) !important;
    border-radius: 14px !important;
    padding: 6px !important;
    gap: 4px !important;
    border: 1.5px solid var(--border) !important;
}

[data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 10px !important;
    color: var(--text-mid) !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    padding: 10px 20px !important;
    transition: all 0.2s !important;
    border: none !important;
}

[data-baseweb="tab"]:hover {
    background: rgba(11,85,99,0.08) !important;
    color: var(--teal) !important;
}

[aria-selected="true"][data-baseweb="tab"] {
    background: #FFFFFF !important;
    color: var(--teal) !important;
    box-shadow: 0 2px 12px rgba(11,85,99,0.15) !important;
    font-weight: 700 !important;
}

/* ═══════════════════════════════════════
   BUTTONS
═══════════════════════════════════════ */
.stButton > button {
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    font-size: 15px !important;
    padding: 12px 28px !important;
    transition: all 0.2s !important;
    border: none !important;
}

/* Primary button */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, var(--coral) 0%, #C73E2A 100%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 16px rgba(232,80,58,0.35) !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(232,80,58,0.45) !important;
}

/* Secondary button */
.stButton > button[kind="secondary"] {
    background: #FFFFFF !important;
    color: var(--teal) !important;
    border: 2px solid var(--teal) !important;
}
.stButton > button[kind="secondary"]:hover {
    background: var(--teal-light) !important;
    transform: translateY(-2px) !important;
}

/* Download button */
[data-testid="stDownloadButton"] > button {
    background: linear-gradient(135deg, var(--green) 0%, #145C38 100%) !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    border: none !important;
    box-shadow: 0 4px 16px rgba(26,122,74,0.30) !important;
    padding: 12px 28px !important;
}
[data-testid="stDownloadButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(26,122,74,0.40) !important;
}

/* ═══════════════════════════════════════
   DATAFRAME TABLE
═══════════════════════════════════════ */
[data-testid="stDataFrame"] {
    border-radius: 14px !important;
    overflow: hidden;
    border: 1.5px solid var(--border) !important;
    box-shadow: var(--shadow);
}

/* ═══════════════════════════════════════
   ALERTS / INFO BOXES
═══════════════════════════════════════ */
.stAlert {
    border-radius: 12px !important;
    font-weight: 500 !important;
    font-size: 15px !important;
}

[data-testid="stAlert"] {
    background: var(--green-light) !important;
    border-left: 4px solid var(--green) !important;
    color: var(--text-dark) !important;
}

/* Info */
div[data-testid="stAlert"][data-type="info"] {
    background: var(--teal-light) !important;
    border-left: 4px solid var(--teal) !important;
    color: var(--text-dark) !important;
}

/* Warning */
div[data-testid="stAlert"][data-type="warning"] {
    background: var(--gold-light) !important;
    border-left: 4px solid var(--gold) !important;
    color: var(--text-dark) !important;
}

/* Error */
div[data-testid="stAlert"][data-type="error"] {
    background: var(--coral-light) !important;
    border-left: 4px solid var(--coral) !important;
    color: var(--text-dark) !important;
}

/* ═══════════════════════════════════════
   EXPANDER
═══════════════════════════════════════ */
[data-testid="stExpander"] {
    background: #0B5563 !important;
    border: 1.5px solid var(--border) !important;
    border-radius: 14px !important;
    box-shadow: var(--shadow) !important;
    margin-bottom: 10px;
}

[data-testid="stExpander"] summary {
    color: var(--text-dark) !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    padding: 14px 20px !important;
}

[data-testid="stExpander"] summary:hover {
    background: var(--teal-light) !important;
    border-radius: 12px;
}

/* ═══════════════════════════════════════
   MULTISELECT
═══════════════════════════════════════ */
[data-testid="stMultiSelect"] > div {
    background: #FFFFFF !important;
    border: 1.5px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text-dark) !important;
}

[data-testid="stMultiSelect"] span {
    color: var(--text-dark) !important;
}

/* Tags inside multiselect */
[data-baseweb="tag"] {
    background: var(--teal-light) !important;
    color: var(--teal) !important;
    border-radius: 20px !important;
    font-weight: 600 !important;
}

/* ═══════════════════════════════════════
   SELECTBOX & SLIDER (main area)
═══════════════════════════════════════ */
[data-testid="stSelectbox"] > div > div {
    background: #FFFFFF !important;
    border: 1.5px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text-dark) !important;
}

/* ═══════════════════════════════════════
   DIVIDER
═══════════════════════════════════════ */
hr {
    border: none !important;
    border-top: 2px solid var(--border) !important;
    margin: 24px 0 !important;
}

/* ═══════════════════════════════════════
   SPINNER
═══════════════════════════════════════ */
.stSpinner > div {
    border-top-color: var(--coral) !important;
}

/* ═══════════════════════════════════════
   HIDE STREAMLIT CHROME
═══════════════════════════════════════ */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Plotly theme helper — warm, readable charts
# ─────────────────────────────────────────────────────────────────────────────
CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FAFAF8",
    font=dict(family="DM Sans", color="#1A1A2E", size=12),
    title_font=dict(family="Fraunces", color="#0B5563", size=16),
    colorway=["#0B5563","#E8503A","#D4A017","#1A7A4A","#7B2FBE","#0D7A8A"],
)

TEAL_SEQ   = ["#E6F4F7","#9DD4DF","#4AABB8","#0D7A8A","#0B5563","#073540"]
CORAL_SEQ  = ["#FFF0EE","#F5B0A5","#ED7064","#E8503A","#C73E2A","#9E2E1D"]
AMBER_SEQ  = ["#FFF9E6","#F5DC8A","#D4A017","#A87A0E","#7A5A0A"]


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
def _init():
    for k, v in {
        "df_raw": None, "df_clean": None, "filename": None,
        "overview": None, "missing_report": None,
        "outlier_report": None, "suggestions": None,
        "cleaning_log": [], "applied_descriptions": [],
    }.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 8px 0 20px 0;'>
        <div style='font-size:52px; line-height:1;'>✨</div>
        <div style='font-family:"Fraunces",serif; font-size:22px; font-weight:900;
                    color:#FFFFFF; margin-top:10px; letter-spacing:-0.5px;'>
            DataClean Pro
        </div>
        <div style='font-size:12px; color:#A8D8E0; margin-top:4px; font-weight:500;
                    text-transform:uppercase; letter-spacing:1.5px;'>
            MSc Data Science
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    uploaded = st.file_uploader(
        "📂 Upload Dataset",
        type=["csv", "xlsx", "xls"],
        help="Accepts CSV or Excel files",
    )

    st.divider()
    st.markdown("### ⚙️ Settings")

    outlier_method = st.selectbox(
        "Outlier Method",
        ["iqr", "zscore"],
        help="IQR is robust; Z-score assumes normality",
    )
    outlier_action = st.selectbox(
        "Outlier Action",
        ["cap", "remove"],
        help="Cap = Winsorise; Remove = drop rows",
    )
    skew_threshold = st.slider(
        "Skew Threshold", 0.5, 2.0, 1.0, 0.1,
        help="Above this → use median over mean",
    )
    missing_drop_pct = st.slider(
        "Drop if missing > %", 30, 90, 50, 5,
    )

    st.divider()
    with st.expander("📖 Quick Guide"):
        st.markdown("""
1. Upload CSV or Excel  
2. Review the analysis tabs  
3. Read Suggestions tab  
4. Click **Auto Clean** button  
5. Download cleaned file  
        """)


# ─────────────────────────────────────────────────────────────────────────────
# Load file
# ─────────────────────────────────────────────────────────────────────────────
if uploaded and uploaded.name != st.session_state.get("filename"):
    with st.spinner("Analysing your dataset…"):
        try:
            df = load_file(uploaded, uploaded.name)
            st.session_state.df_raw           = df
            st.session_state.df_clean         = None
            st.session_state.filename         = uploaded.name
            st.session_state.overview         = get_dataset_overview(df)
            st.session_state.missing_report   = get_missing_report(df)
            st.session_state.outlier_report   = get_outlier_report(df, method=outlier_method)
            st.session_state.suggestions      = generate_suggestions(
                df,
                st.session_state.missing_report,
                st.session_state.outlier_report,
                skew_threshold=skew_threshold,
                missing_drop_cutoff=missing_drop_pct,
            )
            st.session_state.cleaning_log         = []
            st.session_state.applied_descriptions = []
        except Exception as e:
            st.error(f"❌ Could not load file — {e}")
            st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# Landing page (no file uploaded)
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.df_raw is None:
    st.markdown("""
    <div style='text-align:center; padding:80px 20px 50px;'>
        <div style='font-size:80px;'>🧹</div>
        <h1 style='font-family:"Fraunces",serif; font-size:3.2rem;
                   color:#0B5563; margin:16px 0 12px; letter-spacing:-1px;'>
            Auto Data Cleaning Tool
        </h1>
        <p style='font-size:18px; color:#3D3D5C; max-width:580px;
                  margin:0 auto 40px; line-height:1.7;'>
            Upload your CSV or Excel dataset. We'll detect missing values,
            outliers &amp; quality issues — then clean everything with <strong>one click</strong>.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("#E6F4F7", "#0B5563", "❓", "Missing Values",   "Detect & intelligently impute nulls"),
        ("#FFF0EE", "#E8503A", "📊", "Outlier Detection","IQR & Z-score statistical methods"),
        ("#FFF9E6", "#D4A017", "💡", "Smart Suggestions","Rule-based cleaning recommendations"),
        ("#E6F5EE", "#1A7A4A", "⚡", "One-Click Clean",  "Auto-apply every fix instantly"),
    ]
    for col, (bg, accent, icon, title, desc) in zip([c1,c2,c3,c4], cards):
        with col:
            st.markdown(f"""
            <div style='background:{bg}; border:2px solid {accent}33;
                        border-radius:20px; padding:28px 20px; text-align:center;
                        box-shadow:0 4px 20px {accent}18; height:180px;
                        display:flex; flex-direction:column; justify-content:center;'>
                <div style='font-size:38px; margin-bottom:10px;'>{icon}</div>
                <div style='font-family:"Fraunces",serif; font-size:16px;
                            font-weight:700; color:{accent}; margin-bottom:6px;'>{title}</div>
                <div style='font-size:13px; color:#3D3D5C; line-height:1.5;'>{desc}</div>
            </div>
            """, unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# Main content — file is loaded
# ─────────────────────────────────────────────────────────────────────────────
df          = st.session_state.df_raw
overview    = st.session_state.overview
miss_report = st.session_state.missing_report
out_report  = st.session_state.outlier_report
suggestions = st.session_state.suggestions
df_display  = st.session_state.df_clean if st.session_state.df_clean is not None else df

# ── Page header ──────────────────────────────────────────────────────────────
st.markdown(f"""
<div style='display:flex; align-items:center; gap:16px; margin-bottom:4px;'>
    <div style='background:linear-gradient(135deg,#0B5563,#0D7A8A);
                border-radius:14px; padding:14px 18px; font-size:28px;'>📁</div>
    <div>
        <div style='font-family:"Fraunces",serif; font-size:1.8rem;
                    font-weight:800; color:#0B5563; letter-spacing:-0.5px;'>
            {st.session_state.filename}
        </div>
        <div style='font-size:14px; color:#6B6B8A; font-weight:500;'>
            {overview['shape'][0]:,} rows · {overview['shape'][1]} columns · {overview['memory_usage']}
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── KPI strip ────────────────────────────────────────────────────────────────
k1,k2,k3,k4,k5,k6 = st.columns(6)
k1.metric("🔢 Rows",         f"{overview['shape'][0]:,}")
k2.metric("📋 Columns",      overview['shape'][1])
k3.metric("❓ Missing Cells", f"{int(miss_report['missing_count'].sum()):,}")
k4.metric("🔁 Duplicates",   overview['duplicate_rows'])
k5.metric("🔵 Numeric",      len(overview['numeric_cols']))
k6.metric("🟠 Categorical",  len(overview['categorical_cols']))

st.divider()

# ── Action bar ───────────────────────────────────────────────────────────────
a1, a2, a3 = st.columns([2, 2, 6])
with a1:
    if st.button("🚀 Auto Clean", type="primary", use_container_width=True):
        with st.spinner("Running full cleaning pipeline…"):
            cleaned, log = auto_clean(
                df,
                handle_missing=True,
                handle_outliers_flag=True,
                drop_duplicates=True,
                fix_dtypes=True,
                outlier_method=outlier_method,
                outlier_action=outlier_action,
                skew_threshold=skew_threshold,
            )
        st.session_state.df_clean    = cleaned
        st.session_state.cleaning_log = log
        st.success("✅ Auto-cleaning complete! Switch to the **Clean & Export** tab.")
        st.rerun()

with a2:
    if st.session_state.df_clean is not None:
        csv_bytes = st.session_state.df_clean.to_csv(index=False).encode()
        fname = "cleaned_" + st.session_state.filename.replace(".xlsx",".csv").replace(".xls",".csv")
        st.download_button("⬇️ Download Cleaned CSV", data=csv_bytes,
                           file_name=fname, mime="text/csv", use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────
tabs = st.tabs(["📊  Overview", "❓  Missing Values", "📈  Outliers",
                "💡  Suggestions", "🧹  Clean & Export"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Overview
# ══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown("### Dataset Preview")
    st.dataframe(df_display.head(50), use_container_width=True, height=280)

    left, right = st.columns(2)

    with left:
        st.markdown("### Summary Statistics")
        stats = get_summary_statistics(df_display)
        if not stats.empty:
            st.dataframe(stats, use_container_width=True, height=300)
        else:
            st.info("No numeric columns found.")

    with right:
        st.markdown("### Column Info")
        dtype_df = pd.DataFrame({
            "Column":   df_display.columns,
            "Dtype":    df_display.dtypes.astype(str).values,
            "Non-Null": df_display.notna().sum().values,
            "Unique":   df_display.nunique().values,
        })
        st.dataframe(dtype_df, use_container_width=True, hide_index=True, height=300)

    # Correlation heatmap
    num_df = df_display.select_dtypes(include=[np.number])
    if len(num_df.columns) >= 2:
        st.markdown("### Correlation Heatmap")
        corr = num_df.corr()
        fig = px.imshow(
            corr,
            color_continuous_scale=["#E8503A","#FDFAF4","#0B5563"],
            zmin=-1, zmax=1,
            text_auto=".2f",
            aspect="auto",
            title="Pearson Correlation Matrix",
        )
        fig.update_layout(**CHART_LAYOUT, height=420,
                          coloraxis_colorbar=dict(title="r"))
        fig.update_traces(textfont_size=11, textfont_color="#1A1A2E")
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Missing Values
# ══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    if not has_missing(df):
        st.success("🎉 No missing values detected — your dataset is complete!")
    else:
        left, right = st.columns([3, 2])

        with left:
            st.markdown("### Missing Value Report")
            show = miss_report[miss_report["missing_count"] > 0].copy()
            show.index.name = "Column"
            st.dataframe(
                show.style
                    .background_gradient(subset=["missing_pct"], cmap="YlOrRd")
                    .format({"missing_pct": "{:.1f}%"}),
                use_container_width=True,
            )

        with right:
            st.markdown("### Visual Summary")
            plot_data = miss_report[miss_report["missing_pct"] > 0].reset_index()
            if not plot_data.empty:
                fig = px.bar(
                    plot_data, x="index", y="missing_pct",
                    color="missing_pct",
                    color_continuous_scale=CORAL_SEQ,
                    title="% Missing per Column",
                    labels={"missing_pct": "Missing %", "column": "Column"},
                )
                fig.add_hline(y=50, line_dash="dash", line_color="#E8503A",
                              line_width=2, annotation_text="50% → Drop",
                              annotation_font_color="#E8503A")
                fig.add_hline(y=10, line_dash="dot", line_color="#D4A017",
                              line_width=2, annotation_text="10% threshold",
                              annotation_font_color="#D4A017")
                fig.update_layout(**CHART_LAYOUT, height=320, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

        # Missing pattern heatmap
        st.markdown("### Missing Pattern Heatmap")
        st.caption("Red = missing · Blue = present — first 200 rows shown")
        mask = df.isnull().astype(int)
        cols_w_miss = mask.columns[mask.any()].tolist()
        if cols_w_miss:
            sample = mask[cols_w_miss].head(200)
            fig2 = px.imshow(
                sample.T,
                color_continuous_scale=["#0B5563","#FFF0EE","#E8503A"],
                labels=dict(color="Missing"),
                title="Missing Data Pattern (sample)",
                aspect="auto",
            )
            fig2.update_layout(**CHART_LAYOUT,
                               height=max(200, len(cols_w_miss)*28+80))
            st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Outliers
# ══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    num_cols = overview["numeric_cols"]
    if not num_cols:
        st.info("No numeric columns to analyse for outliers.")
    else:
        left, right = st.columns([3, 2])

        with left:
            st.markdown("### Outlier Report (IQR Method)")
            if not out_report.empty:
                has_out = out_report[out_report["outlier_count"] > 0]
                if has_out.empty:
                    st.success("🎉 No significant outliers found!")
                else:
                    st.dataframe(
                        has_out.style
                               .background_gradient(subset=["outlier_pct"], cmap="OrRd")
                               .format({"outlier_pct": "{:.1f}%"}),
                        use_container_width=True,
                    )

        with right:
            if not out_report.empty:
                plot_out = out_report[out_report["outlier_count"] > 0].reset_index()
                if not plot_out.empty:
                    fig = px.bar(
                        plot_out, x="column", y="outlier_pct",
                        color="outlier_pct",
                        color_continuous_scale=CORAL_SEQ,
                        title="% Outliers per Column",
                    )
                    fig.update_layout(**CHART_LAYOUT, height=300, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

        # Interactive box plots
        st.markdown("### Box Plots")
        sel_box = st.multiselect(
            "Select columns",
            options=num_cols,
            default=num_cols[:min(6, len(num_cols))],
        )
        if sel_box:
            fig_b = go.Figure()
            colors = ["#0B5563","#E8503A","#D4A017","#1A7A4A","#7B2FBE","#0D7A8A",
                      "#C73E2A","#A87A0E","#145C38","#5C2FBE"]
            for i, col in enumerate(sel_box):
                fig_b.add_trace(go.Box(
                    y=df[col].dropna(), name=col,
                    marker_color=colors[i % len(colors)],
                    boxmean="sd",
                    line_width=2,
                ))
            fig_b.update_layout(
                **CHART_LAYOUT, height=420,
                title="Box Plots — Outlier Overview",
                showlegend=True,
            )
            st.plotly_chart(fig_b, use_container_width=True)

        # Histograms grid
        st.markdown("### Distribution Histograms")
        sel_hist = st.multiselect(
            "Select columns for histograms",
            options=num_cols,
            default=num_cols[:min(3, len(num_cols))],
            key="hist_sel",
        )
        if sel_hist:
            n = len(sel_hist)
            g = min(n, 3)
            gcols = st.columns(g)
            palette = ["#0B5563","#E8503A","#D4A017","#1A7A4A","#7B2FBE","#0D7A8A"]
            for i, col in enumerate(sel_hist):
                with gcols[i % g]:
                    fig_h = px.histogram(
                        df, x=col, nbins=40, marginal="box",
                        color_discrete_sequence=[palette[i % len(palette)]],
                        title=col,
                    )
                    fig_h.update_layout(
                        **CHART_LAYOUT, height=300, showlegend=False,
                        margin=dict(t=40,b=10,l=10,r=10),
                    )
                    st.plotly_chart(fig_h, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Suggestions
# ══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    if not suggestions:
        st.success("🎉 Dataset looks clean — no issues detected!")
    else:
        high  = [s for s in suggestions if s.severity == "high"]
        med   = [s for s in suggestions if s.severity == "medium"]
        low   = [s for s in suggestions if s.severity == "low"]

        # Summary banner
        st.markdown(f"""
        <div style='display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-bottom:24px;'>
            <div style='background:#FFFFFF; border:2px solid #D8D0C0; border-radius:16px;
                        padding:20px; text-align:center; box-shadow:0 4px 16px rgba(11,85,99,0.08);'>
                <div style='font-family:"Fraunces",serif; font-size:2.2rem;
                            font-weight:900; color:#0B5563;'>{len(suggestions)}</div>
                <div style='font-size:13px; color:#6B6B8A; font-weight:600;
                            text-transform:uppercase; letter-spacing:0.8px;'>Total Issues</div>
            </div>
            <div style='background:#FFF0EE; border:2px solid #E8503A44; border-radius:16px;
                        padding:20px; text-align:center;'>
                <div style='font-family:"Fraunces",serif; font-size:2.2rem;
                            font-weight:900; color:#E8503A;'>{len(high)}</div>
                <div style='font-size:13px; color:#C73E2A; font-weight:600;
                            text-transform:uppercase; letter-spacing:0.8px;'>🔴 High</div>
            </div>
            <div style='background:#FFF9E6; border:2px solid #D4A01744; border-radius:16px;
                        padding:20px; text-align:center;'>
                <div style='font-family:"Fraunces",serif; font-size:2.2rem;
                            font-weight:900; color:#D4A017;'>{len(med)}</div>
                <div style='font-size:13px; color:#A87A0E; font-weight:600;
                            text-transform:uppercase; letter-spacing:0.8px;'>🟡 Medium</div>
            </div>
            <div style='background:#E6F5EE; border:2px solid #1A7A4A44; border-radius:16px;
                        padding:20px; text-align:center;'>
                <div style='font-family:"Fraunces",serif; font-size:2.2rem;
                            font-weight:900; color:#1A7A4A;'>{len(low)}</div>
                <div style='font-size:13px; color:#145C38; font-weight:600;
                            text-transform:uppercase; letter-spacing:0.8px;'>🟢 Low</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Filter
        filter_sev = st.multiselect(
            "Filter by severity",
            ["high","medium","low"],
            default=["high","medium","low"],
        )
        filtered = [s for s in suggestions if s.severity in filter_sev]

        SEV_STYLE = {
            "high":   ("🔴","#FFF0EE","#E8503A"),
            "medium": ("🟡","#FFF9E6","#D4A017"),
            "low":    ("🟢","#E6F5EE","#1A7A4A"),
        }
        CAT_ICON = {
            "missing":"❓","outlier":"📊","duplicate":"🔁",
            "dtype":"🔤","skewness":"📈",
        }

        for s in filtered:
            ico, bg, acc = SEV_STYLE.get(s.severity, ("","#fff","#000"))
            cat_ico = CAT_ICON.get(s.category,"🔸")
            col_label = s.column if s.column else "dataset level"
            with st.expander(
                f"{ico} {s.severity.upper()}  ·  {cat_ico} {s.category.capitalize()}"
                f"  ·  {col_label}  —  {s.issue}",
                expanded=(s.severity=="high"),
            ):
                cl, cr = st.columns([2,1])
                with cl:
                    st.markdown(f"""
                    <div style='background:{bg}; border-left:4px solid {acc};
                                border-radius:0 10px 10px 0; padding:14px 18px; margin-bottom:10px;'>
                        <div style='font-size:13px; color:#6B6B8A; font-weight:600;
                                    text-transform:uppercase; letter-spacing:0.6px;'>
                            Recommended Action
                        </div>
                        <div style='font-size:16px; font-weight:700; color:{acc};
                                    margin:4px 0;'>
                            {s.action.replace("_"," ").title()}
                        </div>
                        <div style='font-size:14px; color:#3D3D5C; line-height:1.6;'>
                            {s.reason}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                with cr:
                    auto_badge = (
                        '<span style="background:#E6F5EE;color:#1A7A4A;border:1.5px solid #1A7A4A55;'
                        'border-radius:20px;padding:4px 14px;font-size:13px;font-weight:700;">✅ Auto-Fix</span>'
                        if s.auto_fix else
                        '<span style="background:#FFF9E6;color:#D4A017;border:1.5px solid #D4A01755;'
                        'border-radius:20px;padding:4px 14px;font-size:13px;font-weight:700;">🔧 Manual</span>'
                    )
                    st.markdown(auto_badge, unsafe_allow_html=True)
                    if s.extra:
                        st.json(s.extra)

        # Apply selected
        st.divider()
        st.markdown("### Apply Fixes Manually")
        auto_fix = [(i,s) for i,s in enumerate(suggestions) if s.auto_fix]
        if auto_fix:
            labels = [
                f"[{s.severity.upper()}] {s.category} → {s.column or 'dataset'}: {s.action}"
                for _,s in auto_fix
            ]
            chosen = st.multiselect(
                "Choose suggestions to apply:",
                options=labels,
                default=[l for l,(i,s) in zip(labels,auto_fix) if s.severity=="high"],
            )
            if st.button("✅ Apply Selected Fixes", type="secondary"):
                idx = [auto_fix[i][0] for i,l in enumerate(labels) if l in chosen]
                cleaned, applied = apply_suggestions(df, suggestions, idx)
                st.session_state.df_clean = cleaned
                st.session_state.applied_descriptions = applied
                st.success(f"Applied {len(applied)} fix(es)!")
                for d in applied:
                    st.write(f"  • {d}")
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Clean & Export
# ══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    if st.session_state.df_clean is None:
        auto_cnt = sum(1 for s in suggestions if s.auto_fix) if suggestions else 0

        st.markdown(f"""
        <div style='background:#E6F4F7; border:2px solid #0B556333; border-radius:20px;
                    padding:32px 36px; margin-bottom:24px;'>
            <h3 style='color:#0B5563; margin-top:0; font-family:"Fraunces",serif;'>
                🚀 Ready to Clean
            </h3>
            <p style='color:#3D3D5C; font-size:15px; line-height:1.8; margin:0;'>
                Click <strong style="color:#E8503A;">Auto Clean</strong> at the top of the page to automatically apply:
            </p>
            <ul style='color:#3D3D5C; font-size:15px; line-height:2; margin:12px 0 0;'>
                <li>✅ Fix incorrect data types</li>
                <li>✅ Remove <strong>{overview['duplicate_rows']}</strong> duplicate row(s)</li>
                <li>✅ Fill missing values (skewness-aware mean/median/mode)</li>
                <li>✅ Handle outliers — <em>{outlier_method.upper()} + {outlier_action}</em></li>
                <li>💡 <strong>{auto_cnt}</strong> auto-fixable suggestion(s) queued</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    else:
        df_clean   = st.session_state.df_clean
        raw_shape  = df.shape
        clean_shape= df_clean.shape

        # Before / After
        st.markdown("### Before vs After Cleaning")

        bc1,bc2,bc3,bc4 = st.columns(4)
        bc1.metric("Rows Before",   f"{raw_shape[0]:,}")
        bc2.metric("Rows After",    f"{clean_shape[0]:,}",
                   delta=f"{clean_shape[0]-raw_shape[0]:+,}")
        bc3.metric("Cols Before",   raw_shape[1])
        bc4.metric("Cols After",    clean_shape[1],
                   delta=f"{clean_shape[1]-raw_shape[1]:+,}")

        # Side-by-side missing comparison
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("""
            <div style='background:#FFF0EE; border:1.5px solid #E8503A33;
                        border-radius:14px; padding:12px 18px; margin-bottom:8px;'>
                <span style='font-weight:700; color:#E8503A;'>Before</span>
                — Missing cells: <strong>{}</strong>
            </div>
            """.format(int(df.isnull().sum().sum())), unsafe_allow_html=True)

        with c_right:
            rem = int(df_clean.isnull().sum().sum())
            colour = "#1A7A4A" if rem == 0 else "#D4A017"
            bg     = "#E6F5EE" if rem == 0 else "#FFF9E6"
            st.markdown(f"""
            <div style='background:{bg}; border:1.5px solid {colour}33;
                        border-radius:14px; padding:12px 18px; margin-bottom:8px;'>
                <span style='font-weight:700; color:{colour};'>After</span>
                — Missing cells: <strong>{rem}</strong>
            </div>
            """, unsafe_allow_html=True)

        # Cleaning log
        st.markdown("### Cleaning Log")
        if st.session_state.cleaning_log:
            log_rows = []
            for step in st.session_state.cleaning_log:
                if step:
                    log_rows.append({
                        "Step":          step.step,
                        "Target":        step.column,
                        "Action":        step.action,
                        "Rows Removed":  step.rows_removed,
                        "Cols Removed":  step.cols_removed,
                    })
            if log_rows:
                st.dataframe(pd.DataFrame(log_rows),
                             use_container_width=True, hide_index=True)

        if st.session_state.applied_descriptions:
            st.markdown("**Applied Fixes:**")
            for d in st.session_state.applied_descriptions:
                st.write(f"  • {d}")

        # Cleaned preview
        st.markdown("### Cleaned Dataset Preview")
        st.dataframe(df_clean.head(50), use_container_width=True, height=320)

        # Stats comparison
        cl, cr = st.columns(2)
        with cl:
            st.markdown("**Missing Values After Cleaning**")
            miss_after = df_clean.isnull().sum()
            miss_after = miss_after[miss_after > 0]
            if miss_after.empty:
                st.success("✅ Zero missing values remaining!")
            else:
                st.dataframe(miss_after.to_frame("remaining_missing"),
                             use_container_width=True)
        with cr:
            st.markdown("**Summary Statistics (Cleaned)**")
            sc = get_summary_statistics(df_clean)
            if not sc.empty:
                st.dataframe(sc[["mean","std","min","max","skewness"]].round(3),
                             use_container_width=True)

        st.divider()

        # Export buttons
        st.markdown("### Export Cleaned Dataset")
        exp1, exp2 = st.columns(2)

        with exp1:
            csv_data = df_clean.to_csv(index=False).encode("utf-8")
            clean_name = (
                "cleaned_"
                + st.session_state.filename
                  .replace(".xlsx",".csv")
                  .replace(".xls",".csv")
            )
            st.download_button(
                "⬇️ Download as CSV",
                data=csv_data,
                file_name=clean_name,
                mime="text/csv",
                use_container_width=True,
            )

        with exp2:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as w:
                df_clean.to_excel(w, index=False, sheet_name="Cleaned")
            st.download_button(
                "⬇️ Download as Excel",
                data=buf.getvalue(),
                file_name=clean_name.replace(".csv",".xlsx"),
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )