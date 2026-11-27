import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import plotly.graph_objects as go
from PIL import Image

# 1. Page Config (Petrel Style)
st.set_page_config(page_title="Sirte Reservoir Atlas", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
    .stApp { background-color: #1e1e1e; color: #d4d4d4; }
    .stSidebar { background-color: #252526; border-right: 1px solid #333333; }
    .stTabs [data-baseweb="tab-list"] { background-color: #2d2d30; padding-top: 10px; }
    .stTabs [data-baseweb="tab"] { color: #9d9d9d; border-radius: 4px 4px 0px 0px; padding: 10px 20px; font-weight: bold; }
    .stTabs [aria-selected="true"] { background-color: #1e1e1e; color: #007acc; border-top: 2px solid #007acc; border-bottom: none; }
    h1, h2, h3, h4, h5 { color: #ffffff; font-family: 'Segoe UI', sans-serif; }
    .metric-box { background-color: #2d2d30; border-left: 4px solid #007acc; padding: 10px; border-radius: 4px; margin-bottom: 10px; }
    </style>
""", unsafe_allow_html=True)

try:
    logo = Image.open('logo.png')
    st.sidebar.image(logo, width=150)
except:
    pass

st.title("🌐 Sirte Reservoir Atlas")
st.markdown("##### AI-DCA | Volumetrics | PVT | RelPerm | Geosteering | RE Toolkit")
st.markdown("---")

st.sidebar.markdown("### 🗂️ Input Tree")

with st.sidebar.expander("📂 1. Project Setup", expanded=True):
    field_name = st.text_input("Field", placeholder="e.g., Al-Khair")
    well_name = st.text_input("Well", placeholder="e.g., A7H-LP3D")
    
with st.sidebar.expander("📂 2. Production Data", expanded=True):
    uploaded_file = st.file_uploader("Upload Excel/CSV", type=['csv', 'xlsx'])
    
with st.sidebar.expander("📂 3. Economics", expanded=True):
    oil_price = st.number_input("Oil Price ($/bbl)", value=65.0)
    opex_monthly = st.number_input("Well OPEX ($/month)", value=15000.0)
    economic_limit = (opex_monthly / oil_price) / 30.4 if oil_price > 0 else 0
    st.caption(f"Cut-off Rate: {economic_limit:.1f} STB/D")

# Tabs Definition
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📉 AI-DCA", "🎲 Monte Carlo", "🧪 PVT", "〰️ RelPerm", "🎯 Geosteering", "🧮 RE Quick Calcs"])

def arps_equation(t, qi, b, di):
    b = max(b, 0.001)
    return qi / ((1 + b * di * t)**(1/b))

# ================= TAB 1: AI-DCA =================
with tab1:
    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
            
            c1, c2, c3 = st.columns(3)
            time_col = c1.selectbox("Time/Date Column", df.columns, index=0)
            rate_col = c2.selectbox("Oil Rate Column (STB/D)", df.columns, index=1 if len(df.columns)>1 else 0)
            plot_type = c3.selectbox("Y-Axis Scale", ["Logarithmic", "Linear"])
            
            if st.button("▶️ Run AI Optimization"):
                q_data_raw = pd.to_numeric(df[rate_col], errors='coerce').fillna(0).values
                t_data_raw = np.arange(1, len(q_data_raw) + 1)
                
                valid_mask = q_data_raw > 0
                q_valid = q_data_raw[valid_mask]
                t_valid = t_data_raw[valid_mask]
                
                if len(q_valid) > 3:
                    try:
                        qi_guess = np.max(q_valid)
                        bounds = ([qi_guess * 0.1, 0, 0.0001], [qi_guess * 2.0, 2.0, 1.0])
                        
                        popt, _ = curve_fit(arps_equation, t_valid, q_valid, bounds=bounds)
                        qi_opt, b_opt, di_opt = popt
                        
                        t_forecast = np.arange(1, max(t_valid) + 120)
                        q_forecast = arps_equation(t_forecast, qi_opt, b_opt, di_opt)
                        
                        eco_mask = q_forecast >= economic_limit
                        t_eco = t_forecast[eco_mask]
                        q_eco = q_forecast[eco_mask]
                        eur_eco = np.trapezoid(q_eco, t
