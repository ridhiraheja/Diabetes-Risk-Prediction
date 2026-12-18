import os
import sqlite3
import uuid
from contextlib import closing
import warnings
from datetime import datetime

import types

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import oversight
import insights

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

# ============================================================
# DIABETESGUARD AI
# Interactive predictive analytics dashboard
# Uses the user's actual Pima dataset and saved model artifacts.
# No synthetic patient records or fabricated model metrics.
# ============================================================

# -------------------- NATIVE WIDGET THEME --------------------
# Colours the parts CSS cannot reach (table canvas, sliders, radios, menus).
_THEME = {
    "theme.base": "light", "theme.primaryColor": "#789B91",
    "theme.backgroundColor": "#FBF7F0", "theme.secondaryBackgroundColor": "#F1E8DA",
    "theme.textColor": "#4B4036", "theme.borderColor": "#D5C6B4",
    "theme.dataframeBorderColor": "#DDCFBC",
    "theme.dataframeHeaderBackgroundColor": "#E5D8C7",
    "theme.codeBackgroundColor": "#EFE5D7", "theme.codeTextColor": "#4F6F65",
    "theme.showSidebarBorder": False,
}
_theme_changed = False
for _key, _value in _THEME.items():
    try:
        if st._config.get_option(_key) != _value:
            st._config.set_option(_key, _value)
            _theme_changed = True
    except Exception:
        pass  # Option not supported by this Streamlit version.
if _theme_changed:
    st.rerun()

st.set_page_config(
    page_title="DiabetesGuard AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- PROJECT PATHS --------------------

PROJECT_PATH = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(PROJECT_PATH, "data")
MODEL_FOLDER = os.path.join(PROJECT_PATH, "models")
RESULTS_PATH = os.path.join(PROJECT_PATH, "results")

DATA_PATH = os.path.join(DATA_FOLDER, "pima_diabetes_feature_engineered.csv")
CLEAN_DATA_PATH = os.path.join(DATA_FOLDER, "pima_diabetes_cleaned.csv")
RAW_DATA_PATH = os.path.join(DATA_FOLDER, "pima_diabetes.csv")
MODEL_PATH = os.path.join(MODEL_FOLDER, "diabetes_logistic_regression.pkl")
METRICS_PATH = os.path.join(RESULTS_PATH, "final_model_metrics.csv")
COMPARISON_PATH = os.path.join(RESULTS_PATH, "model_comparison.csv")
PREDICTIONS_PATH = os.path.join(RESULTS_PATH, "diabetes_predictions.csv")

HISTORY_DB_PATH = os.path.join(RESULTS_PATH, "prediction_history.db")

# -------------------- THEME --------------------

# Warm, light-brown pastel theme with coordinated accents.
C = {
    "bg": "#F3EBDD",
    "panel": "#FBF7F0",
    "panel2": "#E9DDCC",
    "text": "#44382F",
    "muted": "#827365",
    "teal": "#789B91",
    "cyan": "#8EAFB7",
    "blue": "#8E9FB8",
    "purple": "#A99AB8",
    "pink": "#C79FA5",
    "orange": "#C59B70",
    "green": "#91A989",
    "red": "#BE8982",
    "yellow": "#C5B27C"
}
PALETTES = {
    "Overview": ["#789B91", "#8E9FB8", "#C79FA5", "#C59B70", "#91A989"],
    "Exploratory Data Studio": ["#8EAFB7", "#A99AB8", "#91A989", "#C79FA5", "#C5B27C"],
    "Risk Factor Intelligence": ["#C79FA5", "#8EAFB7", "#91A989", "#C59B70", "#A99AB8"],
    "AI Risk Prediction": ["#789B91", "#91A989", "#C5B27C", "#C79FA5"],
    "Prediction History": ["#789B91", "#C79FA5", "#C59B70", "#8E9FB8"],
    "What-if Simulator": ["#8EAFB7", "#A99AB8", "#91A989", "#C59B70"],
    "Batch Prediction Lab": ["#8E9FB8", "#789B91", "#C79FA5", "#C5B27C"],
    "Model Performance": ["#8EAFB7", "#A99AB8", "#91A989", "#C79FA5", "#C59B70"],
    "Explainable AI": ["#91A989", "#8EAFB7", "#C79FA5", "#C5B27C"],
    "Population Segmentation": ["#8E9FB8", "#A99AB8", "#C59B70", "#91A989"],
    "Data Quality Monitor": ["#789B91", "#C59B70", "#C79FA5", "#8EAFB7"],
    "Insights & Reports": ["#91A989", "#8E9FB8", "#C79FA5", "#C59B70"],
    "Project Information": ["#8EAFB7", "#A99AB8", "#91A989", "#C79FA5"]
}
PALETTE = PALETTES["Overview"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { color-scheme: light; }
/* Transparent header: keeps the button that re-opens a collapsed sidebar. */
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stDecoration"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"] { display: none !important; }
[data-testid="stAppViewContainer"] { padding-top: 0 !important; }
.stApp {
    background:
      radial-gradient(circle at 8% 0%, rgba(197,155,112,.16), transparent 30%),
      radial-gradient(circle at 94% 8%, rgba(169,154,184,.13), transparent 27%),
      #F3EBDD;
    color: #44382F;
    font-family: 'DM Sans', sans-serif;
}
.block-container { padding-top: 1.25rem !important; padding-bottom: 3rem; max-width: 1500px; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#E8DCCB 0%,#EFE5D7 58%,#E5D8C7 100%);
    border: none !important; box-shadow: none !important;
}
[data-testid="stSidebar"] * { color: #514438; }
[data-testid="stSidebar"] hr { border-color: #D3C3B0; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1 {
    color:#493B30 !important; font-size:1.55rem !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#817263 !important; }
/* Navigation cards: warm, subtle and clearly selected. */
[data-testid="stSidebar"] [role="radiogroup"] { gap: 7px !important; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    background: rgba(255,252,247,.55);
    border: 1px solid #DCCFBE; border-radius: 11px;
    padding: 9px 11px !important; margin: 0 !important;
    transition: all .18s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background:#F8F1E7; border-color:#B99D7D; transform:translateX(2px);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background:linear-gradient(100deg,#D8E4DC,#E7E0EA);
    border:1px solid #A9B9AA; box-shadow:inset 3px 0 0 #789B91;
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display:none !important; }
[data-testid="stSidebar"] [role="radiogroup"] label p {
    color:#514438 !important; font-size:13.5px; font-weight:600; margin:0;
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color:#857565; font-size:10px; letter-spacing:1.15px; font-weight:800;
}
h1,h2,h3,h4 { font-family:'Manrope',sans-serif !important; letter-spacing:-.35px; color:#493B30 !important; }
h1 { font-weight:800 !important; }
p, label, [data-testid="stMarkdownContainer"] { color:#574A3E; }
[data-testid="stMetric"] {
    background:linear-gradient(145deg,#FFFCF7,#F0E6D8);
    border:1px solid #DFD1BF; padding:17px 18px; border-radius:16px;
    box-shadow:0 7px 22px rgba(91,70,49,.06);
}
[data-testid="stMetricLabel"] { color:#827365 !important; font-weight:600; }
[data-testid="stMetricValue"] { color:#493B30 !important; font-family:'Manrope',sans-serif; }
div[data-testid="stTabs"] button { border-radius:9px 9px 0 0; font-weight:650; color:#675747; }
div[data-testid="stTabs"] button[aria-selected="true"] { color:#587D72 !important; border-bottom:2px solid #789B91 !important; }
div[data-testid="stExpander"] { background:#FBF7F0; border:1px solid #DFD1BF; border-radius:13px; }
.stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {
    background:linear-gradient(105deg,#789B91,#8E9FB8); color:#FFFCF7 !important;
    border:1px solid #718F86; border-radius:10px; font-weight:700;
    min-height:2.55rem; transition:all .18s ease;
}
.stButton button:hover, .stDownloadButton button:hover { filter:brightness(1.05); transform:translateY(-1px); box-shadow:0 5px 15px rgba(91,117,105,.15); }
[data-baseweb="select"] > div, [data-baseweb="input"] > div,
[data-baseweb="textarea"] > div { background-color:#FFFCF7 !important; border-color:#D5C6B4 !important; }
input, textarea { color:#493B30 !important; }
[data-testid="stSlider"] [role="slider"] { background:#789B91; }
hr { border-color:#DCCFBE; }
div[data-testid="stAlert"] { border-radius:11px; }
.dg-hero {
    padding:25px 29px; border-radius:18px;
    background:linear-gradient(110deg,rgba(216,228,220,.88),rgba(232,224,214,.88) 58%,rgba(231,224,234,.82));
    border:1px solid #D8CABB; margin-bottom:20px;
}
.dg-kicker { color:#648579; text-transform:uppercase; letter-spacing:1.8px; font-size:11px; font-weight:800; }
.dg-sub { color:#786A5C; font-size:14px; }
.dg-chip { display:inline-block; padding:6px 10px; margin:3px 5px 3px 0; border-radius:999px; background:#E6EDE7; border:1px solid #C9D6CB; color:#526C5E; font-size:12px; }
.dg-card { background:linear-gradient(145deg,#FFFCF7,#F0E6D8); border:1px solid #DFD1BF; border-radius:16px; padding:18px 20px; min-height:110px; }
.dg-card-title { color:#827365; font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:1px; }
.dg-card-value { color:#493B30; font-family:'Manrope'; font-size:26px; font-weight:800; margin-top:7px; }
.dg-card-note { color:#827365; font-size:12px; margin-top:4px; }
/* Keep dataframe/table surfaces warm and readable. */
div[data-testid="stDataFrame"] { border:1px solid #D8CABB; border-radius:12px; overflow:hidden; }
/* Sidebar edge and resize handle: no divider line. */
[data-testid="stSidebar"] > div { border: none !important; }
[data-testid="stSidebar"] > div:not([data-testid="stSidebarContent"]):not(:has([data-testid="stSidebarContent"])) { background: transparent !important; }
/* Readability */
[data-testid="stWidgetLabel"] p { color:#4B4036 !important; font-weight:600; }
[data-testid="stCaptionContainer"] p { color:#6F6053 !important; font-weight:500; }
[data-testid="stMetricLabel"] p { color:#6F6053 !important; font-weight:700; }
[data-testid="stMetricValue"] { font-weight:700; }
/* Buttons, including label text */
.stButton button p, .stDownloadButton button p, [data-testid="stFormSubmitButton"] button p { color:#FFFCF7 !important; font-weight:700; }
.stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button { background:linear-gradient(105deg,#5F8278,#6F829E) !important; }
/* Number inputs and their +/- buttons */
[data-testid="stNumberInput"] button { background:#EFE5D7 !important; color:#4B4036 !important; }
[data-testid="stNumberInput"] button:hover { background:#D8E4DC !important; }
input { background-color:#FFFCF7 !important; font-weight:600; }
/* Dropdown menus, tooltips, selected chips */
[data-baseweb="popover"] > div, [data-baseweb="menu"], [data-baseweb="popover"] ul,
[data-testid="stSelectboxVirtualDropdown"] { background:#FFFCF7 !important; color:#4B4036 !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background:#E6EDE7 !important; }
[data-baseweb="tag"] { background:#D8E4DC !important; }
[data-baseweb="tag"] * { color:#3F5A50 !important; fill:#3F5A50 !important; font-weight:600; }
[data-baseweb="tooltip"] > div, [data-testid="stTooltipContent"] { background:#FBF7F0 !important; color:#4B4036 !important; }
/* Slider values, tabs, expanders, uploader, progress, alerts */
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBar"] * { color:#4B4036 !important; background:transparent !important; font-weight:600; }
[data-baseweb="tab-highlight"] { background:#789B91 !important; }
[data-baseweb="tab-border"] { background:#DCCFBE !important; }
div[data-testid="stTabs"] button p { font-weight:700; }
[data-testid="stExpander"] summary { background:#EFE5D7 !important; border-radius:12px; font-weight:700; }
[data-testid="stFileUploaderDropzone"] { background:#FFFCF7 !important; border:1px dashed #B99D7D !important; }
[data-testid="stFileUploaderDropzone"] button { background:#E8DCCB !important; color:#4B4036 !important; border-color:#B99D7D !important; }
[data-testid="stProgress"] [role="progressbar"] > div > div { background:#E8DCCB !important; }
[data-testid="stAlertContainer"] { background:#EAF0EA !important; }
[data-testid="stAlertContainer"] p { color:#4B4036 !important; font-weight:500; }
[data-testid="stForm"] { background:rgba(251,247,240,.7); border-color:#DFD1BF !important; border-radius:16px; }
[data-testid="stElementToolbar"] button, [data-testid="stElementToolbarButtonContainer"] { background:#FBF7F0 !important; color:#4B4036 !important; }
code { background:#EFE5D7 !important; color:#4F6F65 !important; }
.modebar, .modebar-group { background:transparent !important; }
.modebar-btn path { fill:#9B8068 !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#5F5145 !important; opacity:1; }
[data-testid="stSidebar"] .dg-chip { color:#3F5A50 !important; font-weight:600; }
</style>
""", unsafe_allow_html=True)


# -------------------- TABLE STYLING --------------------

def style_colorful_table(frame):
    """Soft warm-neutral table with a restrained sage numeric scale."""
    if frame is None or frame.empty:
        return frame
    numeric = frame.select_dtypes(include="number").columns.tolist()
    frame = frame.reset_index(drop=True)
    styler = frame.style.set_properties(color="#4B4036")
    styler = styler.apply(
        lambda col: ["background-color: #F6F0E6" if i % 2 else "background-color: #FFFCF7"
                     for i in range(len(col))], axis=0)
    if numeric:
        from matplotlib.colors import LinearSegmentedColormap
        warm_sage = LinearSegmentedColormap.from_list(
            "warm_sage", ["#F7F0E5", "#E8E1D4", "#D7E3D8", "#B8CEC0"]
        )
        styler = styler.background_gradient(cmap=warm_sage, subset=numeric, axis=0)
    # Applied after the gradient, which otherwise paints missing values black.
    styler = styler.apply(
        lambda col: ["background-color: #F3E6E4; color: #7A6257" if missing
                     else "color: #4B4036" for missing in col.isna()], axis=0)
    return (
        styler
        .set_table_styles([
            {"selector": "th", "props": [
                ("background", "#E5D8C7"), ("color", "#493B30"),
                ("font-weight", "700"), ("text-align", "center"),
                ("padding", "11px"), ("border", "1px solid #D3C3B0")
            ]},
            {"selector": "td", "props": [
                ("color", "#514438"), ("text-align", "center"),
                ("padding", "9px"), ("border", "1px solid #E2D7C9")
            ]},
            {"selector": "tbody tr:nth-child(even)", "props": [("background-color", "#F8F3EB")]},
            {"selector": "tbody tr:hover", "props": [("background-color", "#E9E2D6")]}
        ])
        .format(precision=3, na_rep="N/A")
    )


def show_table(frame, height=360):
    if frame is None or frame.empty:
        st.info("No rows are available to display.")
    else:
        st.dataframe(
            style_colorful_table(frame),
            use_container_width=True,
            hide_index=True,
            height=height
        )


# -------------------- LOAD FILES --------------------

@st.cache_data
def load_csv(path):
    if os.path.isfile(path):
        return pd.read_csv(path)
    return None


@st.cache_resource
def load_model():
    if os.path.isfile(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


df = load_csv(DATA_PATH)
df_clean = load_csv(CLEAN_DATA_PATH)
df_raw = load_csv(RAW_DATA_PATH)
model = load_model()
metrics_df = load_csv(METRICS_PATH)
comparison_df = load_csv(COMPARISON_PATH)
prediction_df = load_csv(PREDICTIONS_PATH)

if df is None:
    st.error(f"Feature-engineered dataset not found: {DATA_PATH}")
    st.write("Files currently in data folder:", os.listdir(DATA_FOLDER) if os.path.isdir(DATA_FOLDER) else "data folder missing")
    st.stop()

required_original = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]
missing_columns = [col for col in required_original + ["Outcome"] if col not in df.columns]
if missing_columns:
    st.error(f"Required dataset columns are missing: {missing_columns}")
    st.stop()

df = df.copy()
df["Outcome_Label"] = df["Outcome"].map({0: "Non-Diabetic", 1: "Diabetic"})
numeric_features = [c for c in required_original if c in df.columns]

# -------------------- GENERAL HELPERS --------------------

PASTEL_DIVERGING = [[0, "#8E9FB8"], [0.5, "#F6F0E6"], [1, "#C79FA5"]]
PASTEL_SEQUENTIAL = [[0, "#D8C6AE"], [0.5, "#A9B9A5"], [1, "#789B91"]]


def chart_style(fig, height=430):
    ink = "#4B4036"
    grid = "rgba(116,96,75,.16)"
    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="#FBF7F0",
        plot_bgcolor="#FBF7F0",
        font=dict(color=ink, family="DM Sans, sans-serif", size=13),
        title_font=dict(size=18, color=ink, family="Manrope, DM Sans, sans-serif"),
        title_text=fig.layout.title.text or "",
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=ink, size=13), title_font=dict(color=ink)),
        margin=dict(l=20, r=20, t=65, b=35),
        hoverlabel=dict(bgcolor="#FFF9F0", bordercolor="#D3C3B0", font_color=ink),
        modebar=dict(bgcolor="rgba(0,0,0,0)", color="#9B8068", activecolor="#4B4036"),
        coloraxis_colorbar=dict(tickfont=dict(color=ink), title_font=dict(color=ink)),
    )
    axis = dict(gridcolor=grid, zerolinecolor=grid, linecolor="#D5C6B4",
                tickfont=dict(color=ink), title_font=dict(color=ink, size=14), automargin=True)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    if any(t.type.endswith("3d") for t in fig.data):
        scene_axis = dict(backgroundcolor="#F3EBDD", gridcolor="#D5C6B4", zerolinecolor="#B99D7D",
                          showbackground=True, tickfont=dict(color=ink), title_font=dict(color=ink))
        fig.update_scenes(xaxis=scene_axis, yaxis=scene_axis, zaxis=scene_axis, bgcolor="#FBF7F0")
    fig.update_annotations(font_color=ink)
    return fig


def hero(kicker, title, subtitle):
    kicker_html = f'<div class="dg-kicker">{kicker}</div>' if kicker else ""
    st.markdown(
        f'<div class="dg-hero">{kicker_html}'
        f'<h1 style="margin:7px 0 5px 0;">{title}</h1>'
        f'<div class="dg-sub">{subtitle}</div></div>',
        unsafe_allow_html=True
    )


def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_model_input(source, reference_df=df):
    """Recreate the exact engineered columns expected by the saved pipeline."""
    data = source.copy()
    for col in required_original:
        if col not in data.columns:
            raise ValueError(f"Input is missing required column: {col}")

    data["BMI_Category"] = pd.cut(
        data["BMI"],
        bins=[-np.inf, 18.5, 25, 30, np.inf],
        labels=["Underweight", "Normal", "Overweight", "Obese"]
    )
    data["Age_Group"] = np.select(
        [data["Age"] <= 30, data["Age"] <= 40, data["Age"] <= 50],
        ["Young", "Adult", "Middle_Aged"],
        default="Senior"
    )
    data["Glucose_Category"] = np.select(
        [data["Glucose"] <= 100, data["Glucose"] <= 126],
        ["Low_Normal", "Intermediate"],
        default="High"
    )
    data["Pregnancy_Indicator"] = (data["Pregnancies"] > 0).astype(int)
    data["BMI_Age_Interaction"] = data["BMI"] * data["Age"]

    # Match the quantile grouping used during feature engineering.
    pedigree_edges = pd.qcut(
        reference_df["DiabetesPedigreeFunction"],
        q=3, retbins=True, duplicates="drop"
    )[1]
    pedigree_edges[0] = -np.inf
    pedigree_edges[-1] = np.inf
    pedigree_labels = ["Low", "Medium", "High"][:len(pedigree_edges) - 1]
    data["Pedigree_Group"] = pd.cut(
        data["DiabetesPedigreeFunction"],
        bins=pedigree_edges,
        labels=pedigree_labels,
        include_lowest=True
    )

    expected = [c for c in reference_df.columns if c not in ["Outcome", "Outcome_Label"]]
    for col in expected:
        if col not in data.columns:
            data[col] = np.nan
    return data[expected]


def predict_profile(original_input, threshold=0.5):
    if model is None:
        raise RuntimeError("Saved Logistic Regression model is not available.")
    engineered = build_model_input(original_input)
    probabilities = model.predict_proba(engineered)
    diabetic_index = list(model.classes_).index(1) if hasattr(model, "classes_") and 1 in model.classes_ else 1
    probability = float(probabilities[0][diabetic_index])
    predicted_class = int(probability >= threshold)
    return probability, predicted_class, engineered


def risk_band(probability):
    # Descriptive bands for model output only; not clinical categories.
    if probability < 0.30:
        return "Lower model score", C["green"]
    if probability < 0.60:
        return "Intermediate model score", C["orange"]
    return "Higher model score", C["pink"]


def get_profile_from_values(values):
    return pd.DataFrame([values], columns=required_original)


def create_download_csv(frame):
    return frame.to_csv(index=False).encode("utf-8")


def get_classifier_parts():
    if model is None or not hasattr(model, "named_steps"):
        return None, None
    classifier = model.named_steps.get("classifier")
    preprocessor = model.named_steps.get("preprocessor")
    return classifier, preprocessor


def data_summary():
    total = len(df)
    positive = int((df["Outcome"] == 1).sum())
    return total, positive, total - positive, positive / total if total else 0


# -------------------- PERSISTENT PREDICTION HISTORY --------------------

HISTORY_COLUMNS = {
    "prediction_id": "Prediction ID", "predicted_at": "Date and time",
    "pregnancies": "Pregnancies", "glucose": "Glucose", "blood_pressure": "Blood Pressure",
    "skin_thickness": "Skin Thickness", "insulin": "Insulin", "bmi": "BMI",
    "pedigree": "Diabetes Pedigree Function", "age": "Age",
    "predicted_class": "Predicted class", "probability": "Probability (%)",
    "threshold": "Threshold", "risk_category": "Risk category", "model_used": "Model used",
}


def history_connection():
    os.makedirs(RESULTS_PATH, exist_ok=True)
    conn = sqlite3.connect(HISTORY_DB_PATH, timeout=10)
    conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
        prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
        submission_id TEXT NOT NULL UNIQUE,
        predicted_at TEXT NOT NULL,
        pregnancies REAL, glucose REAL, blood_pressure REAL, skin_thickness REAL,
        insulin REAL, bmi REAL, pedigree REAL, age REAL,
        predicted_class TEXT, probability REAL, threshold REAL,
        risk_category TEXT, model_used TEXT)""")
    return conn


def risk_category(probability):
    # Same cut-offs as risk_band(); descriptive only, not clinical categories.
    if probability < 0.30:
        return "Low"
    if probability < 0.60:
        return "Moderate"
    return "High"


def save_prediction(submission_id, values, probability, predicted, threshold):
    """Insert one record per button click; a rerun of the same click is ignored."""
    classifier, _ = get_classifier_parts()
    model_name = type(classifier if classifier is not None else model).__name__
    row = [submission_id, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           *[None if pd.isna(values.get(c)) else float(values.get(c)) for c in required_original],
           "Diabetic" if predicted else "Non-Diabetic", float(probability), float(threshold),
           risk_category(probability), f"{model_name} ({os.path.basename(MODEL_PATH)})"]
    names = ["submission_id"] + [c for c in HISTORY_COLUMNS if c != "prediction_id"]
    with closing(history_connection()) as conn, conn:
        conn.execute(f"INSERT OR IGNORE INTO predictions ({','.join(names)}) "
                     f"VALUES ({','.join('?' * len(names))})", row)


def load_history():
    """Every saved prediction, newest first. Deliberately not cached."""
    with closing(history_connection()) as conn:
        history = pd.read_sql_query(
            f"SELECT {','.join(HISTORY_COLUMNS)} FROM predictions ORDER BY prediction_id DESC", conn)
    history["prediction_id"] = history["prediction_id"].map(lambda i: f"DG-{int(i):06d}")
    history["probability"] = (history["probability"] * 100).round(2)
    return history.rename(columns=HISTORY_COLUMNS)


def clear_history():
    with closing(history_connection()) as conn, conn:
        conn.execute("DELETE FROM predictions")


def new_submission():
    st.session_state["submission_id"] = uuid.uuid4().hex


oversight.init_db(history_connection)
insights.init_db(types.SimpleNamespace(**globals()))

# -------------------- SIDEBAR NAVIGATION --------------------

st.sidebar.markdown("# 🩺 DiabetesGuard AI")
st.sidebar.caption("PREDICTIVE ANALYTICS • EXPLAINABLE ML")
st.sidebar.markdown("---")

pages = ["Overview", "Exploratory Data Studio", "Risk Factor Intelligence", "Population Segmentation", "Data Quality Monitor", "Insights & Reports", "Project Information", "AI Risk Prediction", "What-if Simulator", "AI Intelligence", "Explainable AI", "Threshold Simulator", "Human Oversight", "Model Performance", "Prediction History", "Records & Reports", "Batch Prediction Lab"]
st.markdown("""<style>
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(1) { margin-top:28px !important; position:relative; overflow:visible; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(1)::before { content:"Dashboard"; position:absolute; top:-23px; left:2px; font-size:12px; font-weight:800; color:#6F5A47; white-space:nowrap; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(8) { margin-top:28px !important; position:relative; overflow:visible; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(8)::before { content:"AI Intelligence"; position:absolute; top:-23px; left:2px; font-size:12px; font-weight:800; color:#6F5A47; white-space:nowrap; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(13) { margin-top:28px !important; position:relative; overflow:visible; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(13)::before { content:"Human Oversight"; position:absolute; top:-23px; left:2px; font-size:12px; font-weight:800; color:#6F5A47; white-space:nowrap; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(14) { margin-top:28px !important; position:relative; overflow:visible; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(14)::before { content:"Model Evaluation"; position:absolute; top:-23px; left:2px; font-size:12px; font-weight:800; color:#6F5A47; white-space:nowrap; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(15) { margin-top:28px !important; position:relative; overflow:visible; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(15)::before { content:"Prediction Management"; position:absolute; top:-23px; left:2px; font-size:12px; font-weight:800; color:#6F5A47; white-space:nowrap; }
</style>""", unsafe_allow_html=True)
page = st.sidebar.radio("EXPLORE WORKSPACE", pages, index=0)
PALETTE = PALETTES.get(page, PALETTES["Overview"])

st.sidebar.markdown("---")
st.sidebar.markdown("**DATA SOURCE**")
st.sidebar.caption("Pima Indians Diabetes dataset")
st.sidebar.caption(f"{len(df):,} rows loaded")
st.sidebar.markdown(
    f'<span class="dg-chip">8 original attributes</span>'
    f'<span class="dg-chip">6 engineered attributes</span>',
    unsafe_allow_html=True
)


# ============================================================
# 1. OVERVIEW
# ============================================================

if page == "Overview":
    total, positive, negative, prevalence = data_summary()
    hero("", "See the data. Understand the pattern.",
         "A live analytical view of the loaded dataset, learned patterns and saved model outputs.")

    a, b, c, d = st.columns(4)
    a.metric("Dataset records", f"{total:,}")
    b.metric("Recorded diabetic class", f"{positive:,}")
    c.metric("Recorded non-diabetic class", f"{negative:,}")
    d.metric("Observed class proportion", f"{prevalence * 100:.1f}%")

    st.markdown("")
    left, right = st.columns([1.05, 1.4])
    with left:
        st.subheader("Outcome composition")
        counts = df["Outcome_Label"].value_counts().rename_axis("Outcome").reset_index(name="Records")
        fig = px.pie(
            counts, names="Outcome", values="Records", hole=.72,
            color="Outcome",
            color_discrete_map={"Diabetic": C["pink"], "Non-Diabetic": C["teal"]}
        )
        fig.update_traces(textinfo="percent+label", marker=dict(line=dict(color=C["bg"], width=3)))
        st.plotly_chart(chart_style(fig, 360), use_container_width=True, theme=None)
    with right:
        st.subheader("How do selected measurements differ?")
        chosen = st.multiselect(
            "Choose measurements", numeric_features,
            default=[x for x in ["Glucose", "BMI", "Age", "BloodPressure"] if x in numeric_features],
            key="command_features"
        )
        if chosen:
            means = df.groupby("Outcome_Label")[chosen].mean().reset_index()
            long = means.melt(id_vars="Outcome_Label", var_name="Measurement", value_name="Mean")
            fig = px.bar(long, x="Measurement", y="Mean", color="Outcome_Label", barmode="group",
                         color_discrete_map={"Diabetic": C["pink"], "Non-Diabetic": C["teal"]})
            st.plotly_chart(chart_style(fig, 360), use_container_width=True, theme=None)

    st.markdown("---")
    st.subheader("Feature explorer")
    selected = st.selectbox("Inspect a measurement", numeric_features, key="overview_feature")
    vals = df[selected].dropna()
    x1, x2, x3, x4 = st.columns(4)
    x1.metric("Mean", f"{vals.mean():.2f}")
    x2.metric("Median", f"{vals.median():.2f}")
    x3.metric("Standard deviation", f"{vals.std():.2f}")
    x4.metric("Observed range", f"{vals.min():.1f} – {vals.max():.1f}")
    fig = px.histogram(df, x=selected, color="Outcome_Label", marginal="box",
                       barmode="overlay", opacity=.72,
                       color_discrete_map={"Diabetic": C["pink"], "Non-Diabetic": C["teal"]})
    st.plotly_chart(chart_style(fig, 410), use_container_width=True, theme=None)

    st.markdown("#### Quick navigation")
    q1, q2, q3 = st.columns(3)
    q1.markdown('<div class="dg-card"><div class="dg-card-title">Explore</div><div class="dg-card-value">EDA Studio</div><div class="dg-card-note">Distributions, relationships, correlation and filters.</div></div>', unsafe_allow_html=True)
    q2.markdown('<div class="dg-card"><div class="dg-card-title">Experiment</div><div class="dg-card-value">What-if Lab</div><div class="dg-card-note">Change input values and observe model output shifts.</div></div>', unsafe_allow_html=True)
    q3.markdown('<div class="dg-card"><div class="dg-card-title">Explain</div><div class="dg-card-value">Explainable AI</div><div class="dg-card-note">Inspect model coefficients and feature influence.</div></div>', unsafe_allow_html=True)


# ============================================================
# 2. EXPLORATORY DATA STUDIO
# ============================================================

elif page == "Exploratory Data Studio":
    hero("DATA EXPLORATION", "Exploratory Data Studio",
         "Build your own interactive views from the actual feature-engineered dataset.")

    t1, t2, t3, t4 = st.tabs(["Distribution explorer", "Relationship explorer", "Correlation map", "Group comparison"])

    with t1:
        st.subheader("Choose the view")
        feature = st.selectbox("Measurement", numeric_features, key="eda_dist_feature")
        chart_kind = st.selectbox("Chart style", ["Histogram", "Box", "Violin", "ECDF"], key="eda_chart_kind")
        if chart_kind == "Histogram":
            fig = px.histogram(df, x=feature, color="Outcome_Label", marginal="box", barmode="overlay",
                               opacity=.72, color_discrete_sequence=PALETTE)
        elif chart_kind == "Box":
            fig = px.box(df, x="Outcome_Label", y=feature, color="Outcome_Label", points="outliers",
                         color_discrete_sequence=PALETTE)
        elif chart_kind == "Violin":
            fig = px.violin(df, x="Outcome_Label", y=feature, color="Outcome_Label", box=True, points="all",
                            color_discrete_sequence=PALETTE)
        else:
            fig = px.ecdf(df, x=feature, color="Outcome_Label", color_discrete_sequence=PALETTE)
        st.plotly_chart(chart_style(fig, 470), use_container_width=True, theme=None)

        selected_features = st.multiselect("Compare multiple measurements", numeric_features,
                                           default=numeric_features[:4], key="eda_multi")
        if selected_features:
            long = df[selected_features + ["Outcome_Label"]].melt(
                id_vars="Outcome_Label", var_name="Measurement", value_name="Value")
            fig = px.violin(long, x="Measurement", y="Value", color="Outcome_Label",
                            box=True, points=False, facet_col="Measurement", facet_col_wrap=2,
                            color_discrete_sequence=PALETTE)
            st.plotly_chart(chart_style(fig, 620), use_container_width=True, theme=None)

    with t2:
        left, right = st.columns(2)
        with left:
            x_feature = st.selectbox("Horizontal axis", numeric_features, index=1, key="eda_x")
        with right:
            y_feature = st.selectbox("Vertical axis", numeric_features, index=5, key="eda_y")
        color_by = st.selectbox("Color points by", ["Outcome_Label"] + [
            c for c in ["BMI_Category", "Age_Group", "Glucose_Category"] if c in df.columns
        ], key="eda_color")
        fig = px.scatter(df, x=x_feature, y=y_feature, color=color_by,
                         hover_data=required_original, opacity=.78, color_discrete_sequence=PALETTE)
        st.plotly_chart(chart_style(fig, 540), use_container_width=True, theme=None)

        three = st.multiselect("Select exactly three dimensions for 3D exploration",
                               numeric_features, default=numeric_features[:3], max_selections=3, key="eda_3d")
        if len(three) == 3:
            fig = px.scatter_3d(df, x=three[0], y=three[1], z=three[2],
                                color="Outcome_Label", hover_data=required_original,
                                opacity=.8, color_discrete_sequence=PALETTE)
            st.plotly_chart(chart_style(fig, 600), use_container_width=True, theme=None)

    with t3:
        method = st.selectbox("Correlation method", ["pearson", "spearman", "kendall"])
        corr = df[numeric_features + ["Outcome"]].corr(method=method)
        fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                        color_continuous_scale=PASTEL_DIVERGING, zmin=-1, zmax=1)
        st.plotly_chart(chart_style(fig, 620), use_container_width=True, theme=None)
        target = corr["Outcome"].drop("Outcome").sort_values().reset_index()
        target.columns = ["Measurement", "Correlation with recorded outcome"]
        fig = px.bar(target, x="Correlation with recorded outcome", y="Measurement",
                     orientation="h", color="Correlation with recorded outcome",
                     color_continuous_scale=[[0, "#8E9FB8"], [0.5, "#D8C6AE"], [1, "#C79FA5"]], range_color=[-1, 1])
        st.plotly_chart(chart_style(fig, 440), use_container_width=True, theme=None)
        show_table(target.round(4), 300)

    with t4:
        group_feature = st.selectbox("Choose a measurement", numeric_features, key="eda_group_feature")
        group_stats = df.groupby("Outcome_Label")[group_feature].agg(
            Count="count", Mean="mean", Median="median", Std="std", Minimum="min", Maximum="max"
        ).reset_index()
        show_table(group_stats.round(3), 220)
        fig = px.box(df, x="Outcome_Label", y=group_feature, color="Outcome_Label",
                     points="all", color_discrete_sequence=PALETTE)
        st.plotly_chart(chart_style(fig, 420), use_container_width=True, theme=None)


# ============================================================
# 3. RISK FACTOR INTELLIGENCE
# ============================================================

elif page == "Risk Factor Intelligence":
    hero("PATTERN DISCOVERY", "Risk Factor Intelligence",
         "Investigate observed associations and combinations in the recorded dataset.")

    feature = st.selectbox("Select a measurement", numeric_features, key="risk_feature")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(df, x=feature, color="Outcome_Label", marginal="box",
                           barmode="overlay", opacity=.72, color_discrete_sequence=PALETTE)
        st.plotly_chart(chart_style(fig, 420), use_container_width=True, theme=None)
    with c2:
        means = df.groupby("Outcome_Label")[feature].mean().reset_index()
        fig = px.bar(means, x="Outcome_Label", y=feature, color="Outcome_Label",
                     color_discrete_sequence=PALETTE)
        st.plotly_chart(chart_style(fig, 420), use_container_width=True, theme=None)

    st.markdown("---")
    st.subheader("Observed outcome proportion by measurement group")
    category_feature = st.selectbox("Group records by", numeric_features, key="risk_group_feature")
    group_count = st.slider("Number of quantile groups", 2, 6, 4)
    temp = df[[category_feature, "Outcome"]].dropna().copy()
    temp["Feature_Group"] = pd.qcut(temp[category_feature], q=group_count, duplicates="drop")
    proportions = (
        temp.groupby("Feature_Group", observed=False)["Outcome"]
        .agg(**{"Observed Diabetes Proportion": "mean", "Records": "count"})
        .reset_index()
    )
    proportions["Observed Diabetes Proportion"] *= 100
    # Plotly cannot serialize pandas Interval objects created by qcut.
    # Convert the interval labels to regular strings before charting.
    proportions["Feature_Group"] = proportions["Feature_Group"].astype(str)
    fig = px.bar(proportions, x="Feature_Group", y="Observed Diabetes Proportion",
                 color="Observed Diabetes Proportion", text_auto=".1f",
                 color_continuous_scale=[[0, "#D8C6AE"], [0.5, "#A9B9A5"], [1, "#789B91"]], hover_data=["Records"])
    fig.update_traces(texttemplate="%{y:.1f}%")
    st.plotly_chart(chart_style(fig, 430), use_container_width=True, theme=None)
    show_table(proportions.round(2), 250)
    st.caption("These are proportions of recorded outcomes in this dataset, not individual clinical risk estimates or causal effects.")

    st.markdown("---")
    st.subheader("Two-measurement pattern explorer")
    x, y = st.columns(2)
    with x:
        xvar = st.selectbox("First measurement", numeric_features, index=1, key="risk_x")
    with y:
        yvar = st.selectbox("Second measurement", numeric_features, index=5, key="risk_y")
    fig = px.scatter(df, x=xvar, y=yvar, color="Outcome_Label",
                     marginal_x="histogram", marginal_y="histogram",
                     hover_data=required_original, opacity=.75, color_discrete_sequence=PALETTE)
    st.plotly_chart(chart_style(fig, 570), use_container_width=True, theme=None)

    st.subheader("Feature-pair correlation")
    corr_all = df[numeric_features].corr(method="spearman")
    pairs = corr_all.where(np.triu(np.ones(corr_all.shape), k=1).astype(bool)).stack().reset_index()
    pairs.columns = ["Feature A", "Feature B", "Spearman correlation"]
    pairs["Absolute correlation"] = pairs["Spearman correlation"].abs()
    pairs = pairs.sort_values("Absolute correlation", ascending=False)
    show_table(pairs.head(10).round(3), 300)


# ============================================================
# 4. AI RISK PREDICTION
# ============================================================

elif page == "AI Risk Prediction":
    hero("MODEL INFERENCE", "AI Risk Prediction Centre",
         "Enter a profile and inspect the saved Logistic Regression model output.")

    if model is None:
        st.error(f"Saved model not found: {MODEL_PATH}. Run the model-saving cell in Notebook 04.")
        st.stop()

    st.markdown('<span class="dg-chip">Single profile inference</span><span class="dg-chip">Adjustable classification threshold</span><span class="dg-chip">Model probability output</span>', unsafe_allow_html=True)

    threshold = st.slider("Classification threshold", 0.10, 0.90, 0.50, 0.01,
                          help="Changes the class decision threshold; it does not retrain or recalibrate the model.")
    with st.container(border=True):
        st.subheader("Profile measurements")
        col1, col2 = st.columns(2)
        with col1:
            pregnancies = st.number_input("Pregnancies", 0, 20, 1)
            glucose = st.number_input("Glucose", 1.0, 250.0, 120.0, .5)
            bp = st.number_input("Blood pressure", 1.0, 150.0, 70.0, .5)
            skin = st.number_input("Skin thickness", 1.0, 100.0, 20.0, .5)
        with col2:
            insulin = st.number_input("Insulin", 1.0, 900.0, 80.0, 1.0)
            bmi = st.number_input("BMI", 1.0, 80.0, 25.0, .1)
            pedigree = st.number_input("Diabetes pedigree function", 0.0, 3.0, .5, .001, format="%.3f")
            age = st.number_input("Age", 21, 100, 30)
        checks = insights.alerts(types.SimpleNamespace(**globals()), {
            "Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": bp, "SkinThickness": skin,
            "Insulin": insulin, "BMI": bmi, "DiabetesPedigreeFunction": pedigree, "Age": age})
        if checks:
            insights.show_alerts(checks)
        else:
            st.success("Input check: all values are within the usual training range.")
        submitted = st.button("Run model analysis", use_container_width=True, on_click=new_submission)

    if submitted:
        profile = get_profile_from_values({
            "Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": bp,
            "SkinThickness": skin, "Insulin": insulin, "BMI": bmi,
            "DiabetesPedigreeFunction": pedigree, "Age": age
        })
        try:
            probability, predicted, engineered = predict_profile(profile, threshold)
            label = "Positive class (1)" if predicted else "Negative class (0)"
            band, band_color = risk_band(probability)
            st.session_state["last_profile"] = profile.copy()
            st.session_state["last_probability"] = probability
            st.session_state["last_prediction"] = predicted
            st.session_state["last_threshold"] = threshold

            try:
                save_prediction(st.session_state["submission_id"], profile.iloc[0].to_dict(),
                                probability, predicted, threshold)
                st.success("Saved to Prediction History.")
            except (sqlite3.Error, OSError) as exc:
                st.error(f"The prediction ran but could NOT be saved to history: {exc}")

            insights.show_alerts(insights.alerts(types.SimpleNamespace(**globals()),
                                                 profile.iloc[0], probability, threshold)[len(checks):])
            st.markdown("---")
            st.subheader("Model output")
            left, right = st.columns([1, 1.2])
            with left:
                st.markdown(
                    f'<div class="dg-card"><div class="dg-card-title">Predicted class at threshold {threshold:.2f}</div>'
                    f'<div class="dg-card-value">{label}</div>'
                    f'<div class="dg-card-note" style="color:{band_color}">{band}</div></div>',
                    unsafe_allow_html=True
                )
                st.metric("Model probability for class 1", f"{probability * 100:.2f}%")
                st.metric("Decision threshold", f"{threshold:.2f}")
            with right:
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number", value=probability * 100,
                    number={"suffix": "%", "font": {"color": C["text"], "size": 42}},
                    title={"text": "Predicted class-1 probability", "font": {"color": C["muted"]}},
                    gauge={
                        "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": C["muted"]},
                        "bar": {"color": C["teal"]},
                        "bgcolor": C["panel"],
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 30], "color": "rgba(145,169,137,.28)"},
                            {"range": [30, 60], "color": "rgba(197,155,112,.28)"},
                            {"range": [60, 100], "color": "rgba(199,159,165,.34)"}
                        ],
                        "threshold": {"line": {"color": C["pink"], "width": 4},
                                      "thickness": .8, "value": threshold * 100}
                    }
                ))
                st.plotly_chart(chart_style(gauge, 300), use_container_width=True, theme=None)

            st.subheader("Entered profile")
            show_table(profile, 170)
            with st.expander("View engineered values passed to the model"):
                show_table(engineered, 190)
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")

    try:
        history = load_history()
        if not history.empty:
            st.markdown("---")
            st.subheader("Recent saved predictions")
            show_table(history.head(20), 300)
            st.download_button("Download prediction history", create_download_csv(history),
                               "diabetesguard_prediction_history.csv", "text/csv")
    except (sqlite3.Error, OSError, pd.errors.DatabaseError) as exc:
        st.error(f"Could not read prediction history: {exc}")


# ============================================================
# PREDICTION HISTORY
# ============================================================

elif page == "Prediction History":
    hero("PERMANENT LOG", "Prediction History",
         "Every prediction run on the AI Risk Prediction page, newest first.")

    try:
        history = load_history()
    except (sqlite3.Error, OSError, pd.errors.DatabaseError) as exc:
        st.error(f"Could not read prediction history: {exc}")
        st.stop()

    outcomes = ["Diabetic", "Non-Diabetic"]
    risks = ["Low", "Moderate", "High"]
    a, b, c = st.columns(3)
    a.metric("Total predictions", len(history))
    b.metric("Predicted diabetic", int((history["Predicted class"] == "Diabetic").sum()))
    c.metric("Predicted non-diabetic", int((history["Predicted class"] == "Non-Diabetic").sum()))

    if history.empty:
        st.info("No predictions saved yet. Run one on the AI Risk Prediction page.")
    else:
        st.subheader("Risk-category distribution")
        spread = history["Risk category"].value_counts().reindex(risks, fill_value=0).reset_index()
        spread.columns = ["Risk category", "Predictions"]
        fig = px.bar(spread, x="Risk category", y="Predictions", color="Risk category", text_auto=True,
                     color_discrete_map={"Low": C["green"], "Moderate": C["orange"], "High": C["pink"]})
        st.plotly_chart(chart_style(fig, 340), use_container_width=True, theme=None)
        st.caption("Low is below 30%, Moderate is 30% to below 60%, High is 60% or more. "
                   "These describe the model score and are not clinical categories.")

        st.subheader("Search and filter")
        f1, f2 = st.columns(2)
        search = f1.text_input("Prediction ID", placeholder="For example DG-000001").strip()
        dates = pd.to_datetime(history["Date and time"]).dt.date
        period = f2.date_input("Date range", value=(dates.min(), dates.max()))
        f3, f4 = st.columns(2)
        chosen_outcomes = f3.multiselect("Predicted outcome", outcomes, placeholder="All outcomes")
        chosen_risks = f4.multiselect("Risk category", risks, placeholder="All categories")

        mask = history["Prediction ID"].str.contains(search, case=False, regex=False)
        if isinstance(period, (tuple, list)) and len(period) == 2:
            mask &= dates.between(period[0], period[1])
        if chosen_outcomes:
            mask &= history["Predicted class"].isin(chosen_outcomes)
        if chosen_risks:
            mask &= history["Risk category"].isin(chosen_risks)
        shown = history[mask]
        st.caption(f"Showing {len(shown):,} of {len(history):,} predictions.")
        show_table(shown, 420)
        st.download_button("Download complete history (CSV)", create_download_csv(history),
                           "diabetesguard_complete_history.csv", "text/csv")

        with st.expander("Clear history"):
            st.warning("This permanently deletes every saved prediction and its review. Download the CSV first if you need it.")
            with st.form("clear_history_form", clear_on_submit=True):
                confirm = st.text_input("Type DELETE to confirm")
                if st.form_submit_button("Delete all history"):
                    if confirm == "DELETE":
                        clear_history()
                        st.rerun()
                    else:
                        st.error("Nothing deleted. Type DELETE exactly to confirm.")


# ============================================================
# 5. WHAT-IF SIMULATOR
# ============================================================

elif page == "What-if Simulator":
    hero("INTERACTIVE EXPERIMENT", "What-if Simulator",
         "Change one or more measurements and compare model outputs.")

    if model is None:
        st.error("Saved model is required for the simulator.")
        st.stop()

    defaults = {
        "Pregnancies": 1, "Glucose": 120.0, "BloodPressure": 70.0,
        "SkinThickness": 20.0, "Insulin": 80.0, "BMI": 25.0,
        "DiabetesPedigreeFunction": 0.5, "Age": 30
    }
    base = st.session_state.get("last_profile")
    if base is not None:
        defaults.update(base.iloc[0].to_dict())

    with st.form("what_if_form"):
        st.subheader("Adjust the profile")
        l, r = st.columns(2)
        with l:
            w_preg = st.number_input("Pregnancies", 0, 20, int(defaults["Pregnancies"]), key="wf_preg")
            w_glucose = st.slider("Glucose", 1.0, 250.0, float(defaults["Glucose"]), .5, key="wf_glucose")
            w_bp = st.slider("Blood pressure", 1.0, 150.0, float(defaults["BloodPressure"]), .5, key="wf_bp")
            w_skin = st.slider("Skin thickness", 1.0, 100.0, float(defaults["SkinThickness"]), .5, key="wf_skin")
        with r:
            w_insulin = st.slider("Insulin", 1.0, 900.0, float(defaults["Insulin"]), 1.0, key="wf_insulin")
            w_bmi = st.slider("BMI", 1.0, 80.0, float(defaults["BMI"]), .1, key="wf_bmi")
            w_pedigree = st.slider("Pedigree function", 0.0, 3.0, float(defaults["DiabetesPedigreeFunction"]), .001, key="wf_pedigree")
            w_age = st.slider("Age", 21, 100, int(defaults["Age"]), key="wf_age")
        wf_threshold = st.slider("Decision threshold", .10, .90, .50, .01, key="wf_threshold")
        run_wf = st.form_submit_button("Compare model outputs", use_container_width=True)

    if run_wf:
        changed = get_profile_from_values({
            "Pregnancies": w_preg, "Glucose": w_glucose, "BloodPressure": w_bp,
            "SkinThickness": w_skin, "Insulin": w_insulin, "BMI": w_bmi,
            "DiabetesPedigreeFunction": w_pedigree, "Age": w_age
        })
        try:
            p_new, y_new, _ = predict_profile(changed, wf_threshold)
            if base is not None:
                p_base, y_base, _ = predict_profile(base, wf_threshold)
            else:
                p_base, y_base, _ = predict_profile(get_profile_from_values(defaults), wf_threshold)
            delta = (p_new - p_base) * 100
            m1, m2, m3 = st.columns(3)
            m1.metric("Starting probability", f"{p_base*100:.2f}%")
            m2.metric("Adjusted probability", f"{p_new*100:.2f}%", f"{delta:+.2f} percentage points")
            m3.metric("Adjusted predicted class", "Class 1" if y_new else "Class 0")
            compare = pd.DataFrame({
                "Profile": ["Starting profile", "Adjusted profile"],
                "Model probability (%)": [p_base*100, p_new*100],
                "Predicted class": [y_base, y_new]
            })
            fig = px.bar(compare, x="Profile", y="Model probability (%)", color="Profile",
                         text_auto=".2f", color_discrete_sequence=[C["cyan"], C["pink"]])
            st.plotly_chart(chart_style(fig, 360), use_container_width=True, theme=None)
            st.caption("The difference reflects how this fitted model responds to the changed input profile. It does not show that changing a measurement would cause a real-world outcome.")
        except Exception as exc:
            st.error(f"What-if comparison failed: {exc}")


# ============================================================
# 6. BATCH PREDICTION LAB
# ============================================================

elif page == "Batch Prediction Lab":
    hero("BATCH INFERENCE", "Batch Prediction Lab",
         "Upload a CSV containing the eight original model input columns and generate predictions for its rows.")

    if model is None:
        st.error("Saved model is required for batch prediction.")
        st.stop()

    st.markdown("Required columns: " + ", ".join(f"`{c}`" for c in required_original))
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"], key="batch_upload")
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            st.subheader("Uploaded data preview")
            show_table(batch.head(15), 330)
            missing = [c for c in required_original if c not in batch.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
            else:
                if st.button("Generate batch predictions", use_container_width=True):
                    original_batch = batch[required_original].copy()
                    engineered = build_model_input(original_batch)
                    probs = model.predict_proba(engineered)
                    class_index = list(model.classes_).index(1) if hasattr(model, "classes_") and 1 in model.classes_ else 1
                    p = probs[:, class_index]
                    threshold_batch = st.session_state.get("batch_threshold", .50)
                    out = batch.copy()
                    out["Predicted_Probability_Class_1"] = p
                    out["Predicted_Class"] = (p >= threshold_batch).astype(int)
                    st.session_state["batch_output"] = out
                    st.success(f"Generated predictions for {len(out):,} uploaded rows.")
            st.slider("Batch classification threshold", .10, .90, .50, .01, key="batch_threshold")
            if "batch_output" in st.session_state:
                out = st.session_state["batch_output"]
                show_table(out.head(30), 420)
                if st.button("Add these results to the review queue"):
                    add_batch_threshold = st.session_state.get("batch_threshold", .50)
                    insights.add_batch(types.SimpleNamespace(**globals()), out, add_batch_threshold)
                    st.success("Added. Review them on the Human Oversight page.")
                st.download_button("Download batch prediction results",
                                   create_download_csv(out),
                                   "diabetesguard_batch_predictions.csv", "text/csv")
                fig = px.histogram(out, x="Predicted_Probability_Class_1", nbins=20,
                                   color_discrete_sequence=[C["purple"]])
                st.plotly_chart(chart_style(fig, 360), use_container_width=True, theme=None)
        except Exception as exc:
            st.error(f"Could not process the uploaded CSV: {exc}")
    else:
        st.caption("The app does not create synthetic patient records. Upload your own appropriately authorized CSV to use this feature.")


# ============================================================
# 7. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":
    hero("EVALUATION LAB", "Model Performance Laboratory",
         "Compare saved evaluation results from Notebook 04. The dashboard does not invent missing metrics.")

    if comparison_df is None:
        st.warning(f"Model comparison file not found: {COMPARISON_PATH}")
        st.caption("Export `test_results_df` from Notebook 04 as results/model_comparison.csv to populate this section.")
    else:
        st.subheader("Held-out test-set comparison")
        show_table(comparison_df.round(4), 380)
        model_col = next((c for c in comparison_df.columns if c.lower() == "model"), None)
        metric_cols = [c for c in comparison_df.columns
                       if c.lower().replace("_", "").replace("-", "") in
                       ["accuracy", "precision", "recall", "f1", "rocauc", "specificity"]]
        if model_col and metric_cols:
            selected_metrics = st.multiselect("Metrics to compare", metric_cols,
                                              default=metric_cols[:min(4, len(metric_cols))])
            if selected_metrics:
                long = comparison_df[[model_col] + selected_metrics].melt(
                    id_vars=model_col, var_name="Metric", value_name="Score")
                fig = px.bar(long, x=model_col, y="Score", color="Metric", barmode="group",
                             color_discrete_sequence=PALETTE)
                fig.update_layout(xaxis_tickangle=-25)
                st.plotly_chart(chart_style(fig, 500), use_container_width=True, theme=None)
            metric_choice = st.selectbox("Rank models by metric", metric_cols, key="rank_metric")
            ranked = comparison_df.sort_values(metric_choice, ascending=False)
            fig = px.bar(ranked, x=metric_choice, y=model_col, orientation="h",
                         color=metric_choice, color_continuous_scale=PASTEL_SEQUENTIAL, text_auto=".3f")
            st.plotly_chart(chart_style(fig, 430), use_container_width=True, theme=None)

    st.markdown("---")
    st.subheader("Saved final model metrics")
    if metrics_df is not None:
        show_table(metrics_df, 260)
    else:
        st.info("final_model_metrics.csv was not found. Save it from Notebook 04.")

    st.markdown("---")
    st.subheader("Saved test predictions")
    if prediction_df is not None:
        show_table(prediction_df.head(40), 400)
        st.download_button("Download saved predictions", create_download_csv(prediction_df),
                           "diabetes_predictions.csv", "text/csv")
    else:
        st.info("diabetes_predictions.csv was not found in the results folder.")


# ============================================================
# 8. EXPLAINABLE AI
# ============================================================

elif page == "Explainable AI":
    hero("MODEL TRANSPARENCY", "Explainable AI Centre",
         "Inspect the fitted Logistic Regression model's learned coefficients and their direction.")

    classifier, preprocessor = get_classifier_parts()
    if classifier is None or preprocessor is None:
        st.warning("Could not find the expected `classifier` and `preprocessor` steps in the saved pipeline.")
        st.stop()

    try:
        names = preprocessor.get_feature_names_out()
        if hasattr(classifier, "coef_"):
            coef = classifier.coef_[0]
            importance = pd.DataFrame({
                "Feature": names,
                "Coefficient": coef,
                "Absolute Importance": np.abs(coef),
                "Direction": np.where(coef >= 0, "Positive association with class 1", "Negative association with class 1")
            }).sort_values("Absolute Importance", ascending=False)
            top_n = st.slider("Number of features to display", 5, min(30, len(importance)), min(15, len(importance)))
            view = importance.head(top_n).sort_values("Coefficient")
            fig = px.bar(view, x="Coefficient", y="Feature", orientation="h",
                         color="Coefficient", color_continuous_scale=[[0, "#8E9FB8"], [0.5, "#D8C6AE"], [1, "#C79FA5"]],
                         color_continuous_midpoint=0,
                         hover_data=["Absolute Importance", "Direction"])
            st.plotly_chart(chart_style(fig, max(440, top_n * 30)), use_container_width=True, theme=None)
            st.subheader("Coefficient explorer")
            selected = st.selectbox("Inspect a model feature", importance["Feature"].tolist())
            row = importance[importance["Feature"] == selected].iloc[0]
            p1, p2, p3 = st.columns(3)
            p1.metric("Coefficient", f"{row['Coefficient']:.4f}")
            p2.metric("Absolute magnitude", f"{row['Absolute Importance']:.4f}")
            p3.metric("Direction", "Positive" if row["Coefficient"] >= 0 else "Negative")
            show_table(importance.round(4), 430)
            st.caption("Coefficients are model associations on the transformed feature scale. They are not causal effects, and magnitude comparisons across differently scaled/encoded features require care.")
        else:
            st.info("The saved classifier does not expose linear coefficients.")
    except Exception as exc:
        st.error(f"Could not extract model explanations: {exc}")


# ============================================================
# 9. POPULATION SEGMENTATION
# ============================================================

elif page == "Population Segmentation":
    hero("UNSUPERVISED EXPLORATION", "Population Segmentation Lab",
         "Explore structure in the measured attributes using PCA and K-Means. Clusters are exploratory groups, not diagnoses.")

    feature_set = st.multiselect("Choose numeric attributes for segmentation",
                                 numeric_features, default=numeric_features, key="cluster_features")
    if len(feature_set) < 2:
        st.info("Choose at least two numeric attributes.")
    else:
        data = df[feature_set].copy()
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        X = scaler.fit_transform(imputer.fit_transform(data))
        max_components = min(3, len(feature_set), len(df) - 1)
        pca = PCA(n_components=max_components, random_state=42)
        pcs = pca.fit_transform(X)
        pca_frame = pd.DataFrame(pcs, columns=[f"PC{i+1}" for i in range(max_components)])
        pca_frame["Outcome_Label"] = df["Outcome_Label"].values

        st.subheader("Principal Component Analysis")
        variance = pca.explained_variance_ratio_ * 100
        metrics = st.columns(max_components)
        for i in range(max_components):
            metrics[i].metric(f"PC{i+1} variance", f"{variance[i]:.1f}%")
        if max_components >= 2:
            fig = px.scatter(pca_frame, x="PC1", y="PC2", color="Outcome_Label",
                             opacity=.78, color_discrete_sequence=PALETTE,
                             title="PCA projection coloured by recorded outcome")
            st.plotly_chart(chart_style(fig, 480), use_container_width=True, theme=None)
        if max_components == 3:
            fig = px.scatter_3d(pca_frame, x="PC1", y="PC2", z="PC3",
                                color="Outcome_Label", opacity=.8, color_discrete_sequence=PALETTE)
            st.plotly_chart(chart_style(fig, 540), use_container_width=True, theme=None)

        st.markdown("---")
        st.subheader("K-Means cluster explorer")
        k = st.slider("Number of clusters (K)", 2, 8, 3)
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        cluster_frame = pca_frame.copy()
        cluster_frame["Cluster"] = labels.astype(str)
        if len(np.unique(labels)) > 1 and len(labels) > k:
            sil = silhouette_score(X, labels)
        else:
            sil = np.nan
        a, b = st.columns(2)
        a.metric("Clusters", k)
        b.metric("Silhouette score", f"{sil:.3f}" if pd.notna(sil) else "N/A")
        fig = px.scatter(cluster_frame, x="PC1", y="PC2", color="Cluster",
                         symbol="Outcome_Label", opacity=.8, color_discrete_sequence=PALETTE,
                         hover_data=["Outcome_Label"])
        st.plotly_chart(chart_style(fig, 500), use_container_width=True, theme=None)

        cluster_frame["Outcome"] = df["Outcome"].values
        summary = cluster_frame.groupby("Cluster").agg(
            Records=("Outcome", "size"),
            Observed_Class_1_Proportion=("Outcome", "mean")
        ).reset_index()
        summary["Observed_Class_1_Proportion"] *= 100
        st.subheader("Cluster summary")
        show_table(summary.round(2), 240)
        st.caption("PCA and K-Means are fitted on the selected dataset columns in this session. The cluster/outcome relationship is descriptive, not causal.")


# ============================================================
# 10. DATA QUALITY MONITOR
# ============================================================

elif page == "Data Quality Monitor":
    hero("DATA TRUST & AUDIT", "Dataset Quality Monitor",
         "Inspect missingness, duplicates, measurement distributions and potential outliers in the loaded data.")

    quality_source = df_raw if df_raw is not None else (df_clean if df_clean is not None else df)
    source_name = "Original raw dataset" if df_raw is not None else ("Cleaned dataset" if df_clean is not None else "Feature-engineered dataset")
    st.caption(f"Quality source: {source_name}")

    miss = quality_source.isna().sum()
    dup = int(quality_source.duplicated().sum())
    total_missing = int(miss.sum())
    total_cells = int(quality_source.shape[0] * quality_source.shape[1])
    missing_pct = total_missing / total_cells * 100 if total_cells else 0

    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{len(quality_source):,}")
    b.metric("Columns", len(quality_source.columns))
    c.metric("Missing cells", f"{total_missing:,}")
    d.metric("Missing cell rate", f"{missing_pct:.2f}%")

    st.subheader("Missingness by column")
    missing_frame = miss[miss > 0].sort_values(ascending=False).reset_index()
    missing_frame.columns = ["Feature", "Missing values"]
    if not missing_frame.empty:
        fig = px.bar(missing_frame, x="Missing values", y="Feature", orientation="h",
                     color="Missing values", color_continuous_scale=PASTEL_SEQUENTIAL, text_auto=True)
        st.plotly_chart(chart_style(fig, 430), use_container_width=True, theme=None)
        show_table(missing_frame, 280)
    else:
        st.success("No missing values found in the selected quality source.")

    st.markdown("---")
    st.subheader("Duplicate-row audit")
    st.metric("Duplicate rows detected", dup)

    st.markdown("---")
    st.subheader("Zero-value audit")
    zero_cols = [c for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"] if c in quality_source.columns]
    if zero_cols:
        zero_frame = pd.DataFrame({
            "Feature": zero_cols,
            "Zero count": [(quality_source[c] == 0).sum() for c in zero_cols]
        })
        fig = px.bar(zero_frame, x="Feature", y="Zero count", color="Feature",
                     color_discrete_sequence=PALETTE, text_auto=True)
        st.plotly_chart(chart_style(fig, 360), use_container_width=True, theme=None)
        show_table(zero_frame, 240)

    st.markdown("---")
    st.subheader("IQR outlier explorer")
    out_feature = st.selectbox("Measurement", numeric_features, key="quality_outlier_feature")
    series = df[out_feature].dropna()
    q1, q3 = series.quantile(.25), series.quantile(.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = df[(df[out_feature] < lower) | (df[out_feature] > upper)]
    x, y, z = st.columns(3)
    x.metric("Lower IQR fence", f"{lower:.2f}")
    y.metric("Upper IQR fence", f"{upper:.2f}")
    z.metric("Flagged records", len(outliers))
    fig = px.box(df, y=out_feature, points="outliers", color_discrete_sequence=[C["purple"]])
    st.plotly_chart(chart_style(fig, 380), use_container_width=True, theme=None)
    with st.expander("Inspect records flagged by IQR"):
        show_table(outliers[required_original + ["Outcome"]].head(100), 360)


# ============================================================
# 11. INSIGHTS & REPORTS
# ============================================================

elif page == "Insights & Reports":
    hero("AUTOMATED DATA STORY", "Insights & Reports",
         "A concise, reproducible summary generated from the currently loaded dataset and saved evaluation files.")

    total, positive, negative, prevalence = data_summary()
    corr = df[numeric_features + ["Outcome"]].corr()["Outcome"].drop("Outcome")
    strongest = corr.abs().sort_values(ascending=False)
    top_feature = strongest.index[0]
    missing_counts = df.isna().sum().sort_values(ascending=False)
    most_missing = missing_counts.index[0]
    most_missing_count = int(missing_counts.iloc[0])

    st.subheader("Dataset facts")
    a, b, c = st.columns(3)
    a.metric("Records", f"{total:,}")
    b.metric("Class 1 proportion", f"{prevalence*100:.1f}%")
    c.metric("Most correlated measured feature", top_feature)

    st.markdown("#### Observations calculated from the loaded data")
    st.markdown(
        f"- The dataset contains **{total:,} records**.\n"
        f"- The recorded class-1 count is **{positive:,}** and class-0 count is **{negative:,}**.\n"
        f"- The observed class-1 proportion is **{prevalence*100:.1f}%**.\n"
        f"- Among the original numeric measurements, **{top_feature}** has the largest absolute correlation with the recorded outcome "
        f"using Pearson correlation (**{corr[top_feature]:+.3f}**).\n"
        f"- The column with the most missing values in the feature-engineered file is **{most_missing}** "
        f"(**{most_missing_count:,} missing values**)."
    )
    st.caption("Correlation is association, not causation. These statements are computed from this dataset and should not be generalized beyond its sampling population.")

    st.markdown("---")
    st.subheader("Feature correlation ranking")
    corr_frame = corr.sort_values(key=lambda s: s.abs(), ascending=False).rename("Pearson correlation").reset_index()
    corr_frame.columns = ["Feature", "Pearson correlation"]
    show_table(corr_frame.round(4), 300)

    st.markdown("---")
    st.subheader("Export project data")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button("Download feature-engineered dataset",
                           create_download_csv(df.drop(columns=["Outcome_Label"], errors="ignore")),
                           "pima_diabetes_feature_engineered.csv", "text/csv")
    with col2:
        report = (
            "DiabetesGuard AI - Dataset Summary\n"
            f"Generated: {datetime.now().isoformat(timespec='seconds')}\n"
            f"Records: {total}\nClass 1: {positive}\nClass 0: {negative}\n"
            f"Observed class 1 proportion: {prevalence*100:.2f}%\n"
            f"Highest absolute Pearson correlation: {top_feature} ({corr[top_feature]:.4f})\n"
            f"Most missing feature-engineered column: {most_missing} ({most_missing_count})\n"
        )
        st.download_button("Download text summary", report,
                           "diabetesguard_dataset_summary.txt", "text/plain")

    if comparison_df is not None:
        st.markdown("---")
        st.subheader("Model leaderboard export")
        st.download_button("Download model comparison",
                           create_download_csv(comparison_df),
                           "model_comparison.csv", "text/csv")


# ============================================================
# 12. PROJECT INFORMATION
# ============================================================

elif page == "Human Oversight":
    oversight.review_center(types.SimpleNamespace(**globals()))

elif page == "Threshold Simulator":
    oversight.threshold_simulator(types.SimpleNamespace(**globals()))

elif page == "AI Intelligence":
    insights.intelligence(types.SimpleNamespace(**globals()))

elif page == "Records & Reports":
    insights.record_tools(types.SimpleNamespace(**globals()))

elif page == "Project Information":
    hero("PROJECT DOCUMENTATION", "About DiabetesGuard AI",
         "An explainable predictive analytics project built around the Pima Indians Diabetes dataset.")

    st.markdown("""
    ### Project objective
    Explore diabetes classification using supervised machine learning, compare model performance,
    engineer useful attributes, and present data-driven findings through an interactive dashboard.

    ### Workflow
    1. Dataset collection and exploration
    2. Data cleaning and preprocessing
    3. Feature engineering
    4. Baseline model development
    5. Hyperparameter tuning
    6. Held-out test evaluation
    7. Model interpretation
    8. Interactive dashboard and reporting

    ### Algorithms evaluated in Notebook 04
    - Logistic Regression
    - K-Nearest Neighbors
    - Gaussian Naive Bayes
    - Decision Tree
    - Support Vector Machine
    - Random Forest
    - Gradient Boosting
    - Multi-Layer Perceptron

    ### Dataset scope and limitations
    The Pima Indians Diabetes dataset contains 768 original records and represents a specific population
    of women aged at least 21 years of Pima Indian heritage. Its results should not be generalized to all
    populations. This student project is not a clinically validated diagnostic system, and model outputs
    should not be used as a substitute for professional medical assessment.
    """)

    st.markdown("---")
    st.subheader("Dataset preview")
    show_table(df.head(25), 430)
    st.download_button("Download feature-engineered data",
                       create_download_csv(df.drop(columns=["Outcome_Label"], errors="ignore")),
                       "diabetes_feature_engineered.csv", "text/csv")

    st.markdown("---")
    st.subheader("Project artifact status")
    artifact_rows = [
        ("Feature-engineered dataset", DATA_PATH),
        ("Cleaned dataset", CLEAN_DATA_PATH),
        ("Raw dataset", RAW_DATA_PATH),
        ("Saved Logistic Regression model", MODEL_PATH),
        ("Model comparison", COMPARISON_PATH),
        ("Final model metrics", METRICS_PATH),
        ("Prediction output", PREDICTIONS_PATH)
    ]
    status = pd.DataFrame([
        {"Artifact": name, "Path": path, "Available": "Yes" if os.path.isfile(path) else "No"}
        for name, path in artifact_rows
    ])
    show_table(status, 320)

st.sidebar.markdown("---")
st.sidebar.caption("Built with Streamlit • Plotly • scikit-learn")