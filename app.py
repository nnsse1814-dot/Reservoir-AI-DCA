import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import plotly.graph_objects as go
import base64

# 1. إعدادات الصفحة (Petrel Style)
st.set_page_config(page_title="Sirte Reservoir Atlas", layout="wide", initial_sidebar_state="expanded")

# 2. حقن تصميم Petrel (CSS Injection)
st.markdown("""
    <style>
    /* Petrel Dark Theme Elements */
    .stApp { background-color: #1e1e1e; color: #d4d4d4; }
    .stSidebar { background-color: #252526; border-right: 1px solid #333333; }
    .stTabs [data-baseweb="tab-list"] { background-color: #2d2d30; padding-top: 10px; }
    .stTabs [data-baseweb="tab"] { color: #9d9d9d; border-radius: 4px 4px 0px 0px; padding: 10px 20px; font-weight: bold; }
    .stTabs [aria-selected="true"] { background-color: #1e1e1e; color: #007acc; border-top: 2px solid #007acc; border-bottom: none; }
    h1, h2, h3 { color: #ffffff; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
    .metric-box { background-color: #2d2d30; border-left: 4px solid #007acc; padding: 10px; border-radius: 4px; }
    </style>
""", unsafe_allow_html=True)

st.title("🌐 Sirte Reservoir Atlas")
st.markdown("##### Advanced AI-DCA | Monte Carlo Volumetrics | PVT | ECLIPSE RelPerm")
st.markdown("---")

# 3. واجهة المدخلات (Petrel Input Pane Style)
st.sidebar.markdown("### 🗂️ Input Tree")

with st.sidebar.expander("📂 1. Project Setup", expanded=True):
    field_name = st.text_input("Field", placeholder="e.g., Al-Khair")
    well_name = st.text_input("Well", placeholder="e.g., A7H-LP3D")
    
with st.sidebar.expander("📂 2. Production Data (DCA)"):
    uploaded_file = st.file_uploader("Upload Excel/CSV", type=['csv', 'xlsx'])
    
with st.sidebar.expander("📂 3. Economics"):
    oil_price = st.number_input("Oil Price ($/bbl)", value=65.0)
    opex_monthly = st.number_input("Well OPEX ($/month)", value=15000.0)
    economic_limit = (opex_monthly / oil_price) / 30.4 if oil_price > 0 else 0
    st.caption(f"Cut-off Rate: {economic_limit:.1f} STB/D")

# 4. مساحة العمل الرئيسية (Petrel Display Windows)
tab1, tab2, tab3, tab4 = st.tabs(["📉 AI-DCA Forecast", "🎲 Probabilistic Volumetrics", "🧪 PVT Modeling", "〰️ RelPerm (ECLIPSE)"])

def arps_equation(t, qi, b, di):
    b = max(b, 0.001)
    return qi / ((1 + b * di * t)**(1/b))

# ================= TAB 1: AI-DCA =================
with tab1:
    if uploaded_file:
        df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
        
        c1, c2, c3 = st.columns(3)
        time_col = c1.selectbox("Time/Date Column", df.columns, index=0)
        rate_col = c2.selectbox("Oil Rate Column (STB/D)", df.columns, index=1 if len(df.columns)>1 else 0)
        
        if st.button("▶️ Run AI Optimization"):
            q_data = pd.to_numeric(df[rate_col], errors='coerce').fillna(0).values
            q_data = q_data[q_data > 0]
            t_data = np.arange(1, len(q_data) + 1)
            
            if len(q_data) > 3:
                try:
                    bounds = ([q_data[0]*0.2, 0, 0.001], [q_data[0]*1.5, 1, 0.8])
                    popt, _ = curve_fit(arps_equation, t_data, q_data, bounds=bounds)
                    qi_opt, b_opt, di_opt = popt
                    
                    t_forecast = np.arange(1, max(t_data) + 120)
                    q_forecast = arps_equation(t_forecast, qi_opt, b_opt, di_opt)
                    
                    eco_mask = q_forecast >= economic_limit
                    t_eco, q_eco = t_forecast[eco_mask], q_forecast[eco_mask]
                    eur_eco = np.trapz(q_eco, t_eco) * 30.4 if len(t_eco) > 0 else 0
                    
                    m1, m2, m3, m4 = st.columns(4)
                    m1.markdown(f"<div class='metric-box'><b>qi:</b> {qi_opt:.0f} STB/D</div>", unsafe_allow_html=True)
                    m2.markdown(f"<div class='metric-box'><b>b-factor:</b> {b_opt:.2f}</div>", unsafe_allow_html=True)
                    m3.markdown(f"<div class='metric-box'><b>di:</b> {di_opt:.3f} /m</div>", unsafe_allow_html=True)
                    m4.markdown(f"<div class='metric-box'><b>EUR:</b> {eur_eco/1000:.1f} MSTB</div>", unsafe_allow_html=True)
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=t_data, y=q_data, mode='markers', name='History', marker=dict(color='#888', size=5)))
                    fig.add_trace(go.Scatter(x=t_eco, y=q_eco, mode='lines', name='AI Forecast', line=dict(color='#007acc', width=3)))
                    fig.add_hline(y=economic_limit, line_dash="dot", line_color="#ff5555", annotation_text="Economic Limit")
                    fig.update_layout(title="Production Window", yaxis_type="log", template="plotly_dark", plot_bgcolor='#1e1e1e', paper_bgcolor='#1e1e1e')
                    st.plotly_chart(fig, use_container_width=True)
                except:
                    st.error("Curve fitting failed. Check data quality.")
    else:
        st.info("Upload well data in the Input Tree to visualize DCA.")

# ================= TAB 2: Monte Carlo Volumetrics =================
with tab2:
    st.markdown("#### 🎲 Probabilistic OOIP Assessment (10,000 Iterations)")
    st.write("Enter the expected ranges (Min, Most Likely, Max) for reservoir properties.")
    
    col1, col2, col3 = st.columns(3)
    area_min, area_ml, area_max = col1.slider("Area (Acres)", 50, 1000, (100, 250, 400))
    thick_min, thick_ml, thick_max = col2.slider("Thickness (ft)", 10, 200, (30, 50, 80))
    poro_min, poro_ml, poro_max = col3.slider("Porosity (%)", 5, 30, (10, 15, 20))
    
    if st.button("▶️ Run Monte Carlo Simulation"):
        # Triangular Distributions for 10,000 samples
        N = 10000
        area_dist = np.random.triangular(area_min, area_ml, area_max, N)
        thick_dist = np.random.triangular(thick_min, thick_ml, thick_max, N)
        poro_dist = np.random.triangular(poro_min/100, poro_ml/100, poro_max/100, N)
        sw_dist = np.random.uniform(0.15, 0.35, N) # Uniform distribution for Sw
        boi_dist = np.random.uniform(1.15, 1.25, N)
        
        ooip_dist = 7758 * area_dist * thick_dist * poro_dist * (1 - sw_dist) / boi_dist
        p90, p50, p10 = np.percentile(ooip_dist, [10, 50, 90])
        
        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        m1.markdown(f"<div class='metric-box'><b>P90 (Proven):</b> {p90/1e6:.2f} MMSTB</div>", unsafe_allow_html=True)
        m2.markdown(f"<div class='metric-box' style='border-color:#28a745;'><b>P50 (Probable):</b> {p50/1e6:.2f} MMSTB</div>", unsafe_allow_html=True)
        m3.markdown(f"<div class='metric-box' style='border-color:#ffc107;'><b>P10 (Possible):</b> {p10/1e6:.2f} MMSTB</div>", unsafe_allow_html=True)
        
        fig2 = go.Figure(data=[go.Histogram(x=ooip_dist/1e6, nbinsx=50, marker_color='#007acc')])
        fig2.update_layout(title="OOIP Probability Distribution", xaxis_title="OOIP (MMSTB)", yaxis_title="Frequency", template="plotly_dark", plot_bgcolor='#1e1e1e', paper_bgcolor='#1e1e1e')
        st.plotly_chart(fig2, use_container_width=True)

# ================= TAB 3: PVT Modeling =================
with tab3:
    st.markdown("#### 🧪 Fluid Property Engine (Standing Correlation)")
    c1, c2, c3, c4 = st.columns(4)
    api = c1.number_input("Oil API", value=35.0)
    yg = c2.number_input("Gas Gravity", value=0.75)
    temp = c3.number_input("Temp (°F)", value=180.0)
    rs = c4.number_input("Solution GOR", value=500.0)
    
    a = 0.00091 * temp - 0.0125 * api
    pb = 18.2 * (((rs / yg)**0.83) * (10**a) - 1.4)
    bo = 0.9759 + 0.00012 * (rs * ((yg/ (141.5/(131.5+api)))**0.5) + 1.25 * temp)**1.2
    
    m1, m2 = st.columns(2)
    m1.markdown(f"<div class='metric-box'><b>Bubble Point (Pb):</b> {pb:.0f} psi</div>", unsafe_allow_html=True)
    m2.markdown(f"<div class='metric-box'><b>Formation Volume Factor (Bo):</b> {bo:.3f} rb/stb</div>", unsafe_allow_html=True)

# ================= TAB 4: RelPerm (ECLIPSE SWOF) =================
with tab4:
    st.markdown("#### 〰️ Corey Relative Permeability Generator (ECLIPSE Ready)")
    st.write("Generate Water-Oil Kr curves and export SWOF keyword data for ECLIPSE 100/300.")
    
    col1, col2, col3, col4 = st.columns(4)
    swc = col1.slider("Connate Water (Swc)", 0.05, 0.30, 0.20)
    sor = col2.slider("Residual Oil (Sorw)", 0.10, 0.40, 0.25)
    nw = col3.number_input("Water Exponent (nw)", 1.0, 4.0, 2.0)
    no = col4.number_input("Oil Exponent (no)", 1.0, 4.0, 2.0)
    
    krw_max = 0.3 # Typical max Krw at Sor
    kro_max = 0.8 # Typical max Kro at Swc
    
    sw_array = np.linspace(swc, 1-sor, 20)
    krw_array = krw_max * ((sw_array - swc) / (1 - swc - sor))**nw
    kro_array = kro_max * ((1 - sw_array - sor) / (1 - swc - sor))**no
    pc_array = np.zeros(20) # Simplified Capillary Pressure
    
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=sw_array, y=krw_array, name='Krw (Water)', line=dict(color='blue', width=3)))
    fig3.add_trace(go.Scatter(x=sw_array, y=kro_array, name='Krow (Oil)', line=dict(color='green', width=3)))
    fig3.update_layout(title="Relative Permeability Curve", xaxis_title="Water Saturation (Sw)", yaxis_title="Relative Permeability (Kr)", template="plotly_dark", plot_bgcolor='#1e1e1e', paper_bgcolor='#1e1e1e')
    st.plotly_chart(fig3, use_container_width=True)
    
    # Generate ECLIPSE SWOF table
    swof_df = pd.DataFrame({"Sw": sw_array, "Krw": krw_array, "Krow": kro_array, "Pcow": pc_array})
    st.markdown("**ECLIPSE SWOF Keyword Format**")
    st.dataframe(swof_df.style.format("{:.4f}"))
    
# 5. حقوق الملكية (Signature Pane)
st.markdown("<br><hr style='border-color: #333;'>", unsafe_allow_html=True)
st.markdown(
    """
    <div style="text-align: center; color: #777777; padding: 10px; font-family: 'Segoe UI', sans-serif;">
        <p>Architected & Developed by <b style="color: #007acc; font-size: 16px;">NASR MIFTAH BALASH</b><br>
        <span style="font-size: 12px;">Reservoir Engineer | Sirte Oil Company</span></p>
    </div>
    """,
    unsafe_allow_html=True
)
