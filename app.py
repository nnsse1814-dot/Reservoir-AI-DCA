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
                        eur_eco = np.trapezoid(q_eco, t_eco) * 30.4 if len(t_eco) > 0 else 0
                        
                        m1, m2, m3, m4 = st.columns(4)
                        m1.markdown(f"<div class='metric-box'><b>qi:</b> {qi_opt:.0f} STB/D</div>", unsafe_allow_html=True)
                        m2.markdown(f"<div class='metric-box'><b>b-factor:</b> {b_opt:.2f}</div>", unsafe_allow_html=True)
                        m3.markdown(f"<div class='metric-box'><b>di:</b> {di_opt:.3f} /m</div>", unsafe_allow_html=True)
                        m4.markdown(f"<div class='metric-box'><b>EUR:</b> {eur_eco/1000:.1f} MSTB</div>", unsafe_allow_html=True)
                        
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=t_valid, y=q_valid, mode='markers', name='History', marker=dict(color='#888', size=6)))
                        fig.add_trace(go.Scatter(x=t_eco, y=q_eco, mode='lines', name='AI Forecast', line=dict(color='#007acc', width=3)))
                        fig.add_hline(y=economic_limit, line_dash="dot", line_color="#ff5555", annotation_text="Economic Limit")
                        
                        yaxis_type = "log" if plot_type == "Logarithmic" else "linear"
                        fig.update_layout(title=f"Production Window: {well_name}", 
                                          yaxis_type=yaxis_type, 
                                          xaxis_title="Producing Months",
                                          yaxis_title="Oil Rate (STB/D)",
                                          template="plotly_dark", 
                                          plot_bgcolor='#1e1e1e', 
                                          paper_bgcolor='#1e1e1e')
                        
                        st.plotly_chart(fig, use_container_width=True)
                    except RuntimeError:
                        st.error("⚠️ فشل الذكاء الاصطناعي في إيجاد تطابق.")
                    except Exception as e:
                        st.error(f"⚠️ خطأ غير متوقع: {e}")
                else:
                    st.warning("⚠️ لا توجد قراءات إنتاج كافية لإتمام العملية.")
        except Exception as e:
            st.error(f"⚠️ حدث خطأ في قراءة ملف الإكسل.")
    else:
        st.info("👈 Please upload well production data from the Input Tree to run the DCA.")

# ================= TAB 2: Monte Carlo Volumetrics =================
with tab2:
    st.markdown("#### 🎲 Probabilistic OOIP Assessment (10,000 Iterations)")
    
    c1, c2, c3 = st.columns(3)
    with c1:
        area_min = st.number_input("Min Area (Acres)", value=100.0)
        area_ml = st.number_input("Most Likely Area", value=250.0)
        area_max = st.number_input("Max Area (Acres)", value=400.0)
    with c2:
        thick_min = st.number_input("Min Thickness (ft)", value=30.0)
        thick_ml = st.number_input("Most Likely Thick.", value=50.0)
        thick_max = st.number_input("Max Thickness (ft)", value=80.0)
    with c3:
        poro_min = st.number_input("Min Porosity (%)", value=10.0)
        poro_ml = st.number_input("Most Likely Poro.", value=15.0)
        poro_max = st.number_input("Max Porosity (%)", value=20.0)
    
    if st.button("▶️ Run Monte Carlo Simulation"):
        if (area_min <= area_ml <= area_max) and (thick_min <= thick_ml <= thick_max) and (poro_min <= poro_ml <= poro_max):
            N = 10000
            area_dist = np.random.triangular(area_min, area_ml, area_max, N)
            thick_dist = np.random.triangular(thick_min, thick_ml, thick_max, N)
            poro_dist = np.random.triangular(poro_min/100, poro_ml/100, poro_max/100, N)
            sw_dist = np.random.uniform(0.15, 0.35, N)
            boi_dist = np.random.uniform(1.15, 1.25, N)
            
            ooip_dist = 7758 * area_dist * thick_dist * poro_dist * (1 - sw_dist) / boi_dist
            p90, p50, p10 = np.percentile(ooip_dist, [10, 50, 90])
            
            st.markdown("---")
            m1, m2, m3 = st.columns(3)
            m1.markdown(f"<div class='metric-box'><b>P90 (Proven):</b> {p90/1e6:.2f} MMSTB</div>", unsafe_allow_html=True)
            m2.markdown(f"<div class='metric-box' style='border-left-color:#28a745;'><b>P50 (Probable):</b> {p50/1e6:.2f} MMSTB</div>", unsafe_allow_html=True)
            m3.markdown(f"<div class='metric-box' style='border-left-color:#ffc107;'><b>P10 (Possible):</b> {p10/1e6:.2f} MMSTB</div>", unsafe_allow_html=True)
            
            fig2 = go.Figure(data=[go.Histogram(x=ooip_dist/1e6, nbinsx=50, marker_color='#007acc')])
            fig2.update_layout(title="OOIP Probability Distribution", xaxis_title="OOIP (MMSTB)", yaxis_title="Frequency", template="plotly_dark", plot_bgcolor='#1e1e1e', paper_bgcolor='#1e1e1e')
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.error("⚠️ يرجى التأكد من أن القيمة الدنيا أصغر من القصوى.")

# ================= TAB 3: PVT Modeling =================
with tab3:
    st.markdown("#### 🧪 Fluid Property Engine (Standing Correlation)")
    st.write("Interactive PVT Black Oil curves for Solution GOR (Rs) and Formation Volume Factor (Bo).")
    
    c1, c2, c3, c4 = st.columns(4)
    api = c1.number_input("Oil API", value=35.0, step=1.0)
    yg = c2.number_input("Gas Gravity", value=0.75, step=0.05)
    temp = c3.number_input("Temp (°F)", value=180.0, step=5.0)
    rsb = c4.number_input("Solution GOR (scf/stb)", value=500.0, step=50.0)
    
    a = 0.00091 * temp - 0.0125 * api
    pb = 18.2 * (((rsb / yg)**0.83) * (10**a) - 1.4)
    
    sg_o = 141.5 / (131.5 + api)
    bob = 0.9759 + 0.00012 * (rsb * ((yg / sg_o)**0.5) + 1.25 * temp)**1.2
    
    m1, m2 = st.columns(2)
    m1.markdown(f"<div class='metric-box'><b>Bubble Point (Pb):</b> {pb:.0f} psi</div>", unsafe_allow_html=True)
    m2.markdown(f"<div class='metric-box'><b>Formation Volume Factor (Bo) @ Pb:</b> {bob:.3f} rb/stb</div>", unsafe_allow_html=True)

    p_arr = np.linspace(15, pb + 1500, 100)
    rs_arr = np.zeros_like(p_arr)
    bo_arr = np.zeros_like(p_arr)
    co = 1.5e-5
    
    for i, p in enumerate(p_arr):
        if p <= pb:
            rs_arr[i] = yg * (((p / 18.2) + 1.4) * (10**(-a)))**(1/0.83)
            bo_arr[i] = 0.9759 + 0.00012 * (rs_arr[i] * ((yg / sg_o)**0.5) + 1.25 * temp)**1.2
        else:
            rs_arr[i] = rsb
            bo_arr[i] = bob * np.exp(-co * (p - pb))
            
    col_plot1, col_plot2 = st.columns(2)
    with col_plot1:
        fig_rs = go.Figure()
        fig_rs.add_trace(go.Scatter(x=p_arr, y=rs_arr, mode='lines', line=dict(color='#ffc107', width=4), name='Rs'))
        fig_rs.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text="Pb")
        fig_rs.update_layout(title="Solution GOR (Rs) vs Pressure", xaxis_title="Pressure (psi)", yaxis_title="Rs (scf/stb)", template="plotly_dark", plot_bgcolor='#1e1e1e', paper_bgcolor='#1e1e1e', height=400)
        st.plotly_chart(fig_rs, use_container_width=True)
        
    with col_plot2:
        fig_bo = go.Figure()
        fig_bo.add_trace(go.Scatter(x=p_arr, y=bo_arr, mode='lines', line=dict(color='#28a745', width=4), name='Bo'))
        fig_bo.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text="Pb")
        fig_bo.update_layout(title="Oil FVF (Bo) vs Pressure", xaxis_title="Pressure (psi)", yaxis_title="Bo (rb/stb)", template="plotly_dark", plot_bgcolor='#1e1e1e', paper_bgcolor='#1e1e1e', height=400)
        st.plotly_chart(fig_bo, use_container_width=True)

# ================= TAB 4: RelPerm (ECLIPSE SWOF) =================
with tab4:
    st.markdown("#### 〰️ Corey Relative Permeability Generator")
    st.write("Interactive Kr curves and SWOF keyword data export for ECLIPSE 100/300.")
    
    c1, c2, c3, c4 = st.columns(4)
    swc = c1.number_input("Connate Water (Swc)", min_value=0.01, max_value=0.50, value=0.20, step=0.01)
    sor = c2.number_input("Residual Oil (Sorw)", min_value=0.01, max_value=0.50, value=0.25, step=0.01)
    nw = c3.number_input("Water Exponent (nw)", min_value=1.0, max_value=6.0, value=2.0, step=0.1)
    no = c4.number_input("Oil Exponent (no)", min_value=1.0, max_value=6.0, value=2.0, step=0.1)
    
    krw_max = 0.3 
    kro_max = 0.8 
    
    if swc + sor < 1.0:
        sw_array = np.linspace(swc, 1-sor, 30)
        sn_w = (sw_array - swc) / (1 - swc - sor)
        krw_array = krw_max * (sn_w ** nw)
        
        sn_o = (1 - sw_array - sor) / (1 - swc - sor)
        kro_array = kro_max * (sn_o ** no)
        pc_array = np.zeros_like(sw_array)
        
        col_plot, col_data = st.columns([2, 1])
        
        with col_plot:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=sw_array, y=krw_array, mode='lines', name='Krw (Water)', line=dict(color='#007acc', width=4)))
            fig3.add_trace(go.Scatter(x=sw_array, y=kro_array, mode='lines', name='Krow (Oil)', line=dict(color='#28a745', width=4)))
            
            fig3.update_layout(
                title="Relative Permeability Curves (Water-Oil)", 
                xaxis_title="Water Saturation (Sw)", 
                yaxis_title="Relative Permeability (Kr)", 
                xaxis=dict(range=[0, 1]), 
                yaxis=dict(range=[0, 1]), 
                template="plotly_dark", 
                plot_bgcolor='#1e1e1e', 
                paper_bgcolor='#1e1e1e',
                height=450
            )
            st.plotly_chart(fig3, use_container_width=True)
            
        with col_data:
            swof_df = pd.DataFrame({"Sw": sw_array, "Krw": krw_array, "Krow": kro_array, "Pcow": pc_array})
            st.markdown("**ECLIPSE SWOF Format**")
            st.dataframe(swof_df.style.format("{:.4f}"), height=400)
    else:
        st.error("⚠️ Invalid saturations! (Swc + Sorw) must be less than 1.0.")

# ================= TAB 5: GEOSTEERING SIMULATOR =================
with tab5:
    st.markdown("#### 🎯 Interactive Geosteering Simulator")
    if 'md' not in st.session_state:
        st.session_state.md = [0.0]
        st.session_state.tvd = [5010.0]
        st.session_state.dip = 1.5

    col_inc, col_stand, col_drill, col_reset = st.columns(4)
    with col_inc:
        inc = st.number_input("Target Inclination (deg)", min_value=70.0, max_value=110.0, value=90.0, step=0.1)
    with col_stand:
        step_length = st.number_input("Stand Length (ft MD)", value=90.0, step=30.0)
    with col_drill:
        st.write("")
        if st.button("🛠️ Drill Next Stand"):
            new_md = st.session_state.md[-1] + step_length
            new_tvd = st.session_state.tvd[-1] + step_length * np.cos(np.radians(inc))
            st.session_state.md.append(new_md)
            st.session_state.tvd.append(new_tvd)
    with col_reset:
        st.write("")
        if st.button("🔄 Reset Simulator"):
            st.session_state.md = [0.0]
            st.session_state.tvd = [5010.0]

    md_arr, tvd_arr = np.array(st.session_state.md), np.array(st.session_state.tvd)
    max_md = max(1000, md_arr[-1] + 500)
    plot_md = np.linspace(0, max_md, 100)
    dip_rad = np.radians(st.session_state.dip)
    
    top_tvd = 5000.0 + plot_md * np.tan(dip_rad)
    bot_tvd = top_tvd + 20.0 

    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=plot_md, y=top_tvd, mode='lines', name='Top Sand', line=dict(color='orange', width=2)))
    fig4.add_trace(go.Scatter(x=plot_md, y=bot_tvd, mode='lines', name='Base Sand', fill='tonexty', fillcolor='rgba(255, 165, 0, 0.2)', line=dict(color='orange', width=2)))
    fig4.add_trace(go.Scatter(x=md_arr, y=tvd_arr, mode='lines+markers', name='Trajectory', line=dict(color='#007acc', width=4)))
    fig4.add_trace(go.Scatter(x=[md_arr[-1]], y=[tvd_arr[-1]], mode='markers', name='Bit Position', marker=dict(color='red', size=14, symbol='star')))

    fig4.update_yaxes(autorange="reversed")
    fig4.update_layout(xaxis_title="MD (ft)", yaxis_title="TVD (ft)", template="plotly_dark", plot_bgcolor='#1e1e1e', paper_bgcolor='#1e1e1e', height=500)
    st.plotly_chart(fig4, use_container_width=True)

# ================= TAB 6: RE QUICK CALCS =================
with tab6:
    st.markdown("#### 🧮 Reservoir Engineering Toolkit")
    st.write("Quick analytical calculations for daily well and reservoir monitoring.")
    
    with st.expander("1️⃣ Darcy's Radial Flow (Inflow Performance)"):
        st.write("Calculate theoretical liquid flow rate for a vertical well.")
        c1, c2, c3, c4 = st.columns(4)
        k = c1.number_input("Permeability (md)", value=50.0)
        h = c2.number_input("Net Pay (ft)", value=30.0)
        pr = c3.number_input("Reservoir Pres (psi)", value=2500.0)
        pwf = c4.number_input("Bottomhole Pres (psi)", value=1500.0)
        
        c5, c6, c7, c8 = st.columns(4)
        mu = c5.number_input("Viscosity (cp)", value=1.2)
        bo = c6.number_input("Bo (rb/stb)", value=1.15)
        re = c7.number_input("Drainage Radius (ft)", value=1490.0)
        skin = c8.number_input("Skin Factor", value=2.0)
        
        if st.button("Calculate Flow Rate"):
            rw = 0.328
            q_darcy = (7.08e-3 * k * h * (pr - pwf)) / (mu * bo * (np.log(re/rw) - 0.75 + skin))
            st.success(f"**Theoretical Rate (Q):** {q_darcy:.1f} STB/D")

    with st.expander("2️⃣ Productivity Index (PI) & AOF"):
        st.write("Calculate Well PI (J) and Absolute Open Flow (AOF).")
        p1, p2, p3 = st.columns(3)
        test_rate = p1.number_input("Test Rate (STB/D)", value=1200.0)
        pr_pi = p2.number_input("Res. Pressure (psi)", value=2800.0)
        pwf_pi = p3.number_input("FBHP (psi)", value=1800.0)
        
        if pr_pi > pwf_pi:
            j_pi = test_rate / (pr_pi - pwf_pi)
            aof = j_pi * pr_pi
            st.info(f"**Productivity Index (PI):** {j_pi:.2f} STB/D/psi &nbsp;&nbsp;|&nbsp;&nbsp; **AOF:** {aof:.0f} STB/D")
        else:
            st.warning("Reservoir pressure must be greater than FBHP.")

    with st.expander("3️⃣ Gas Initially In Place (GIIP)"):
        st.write("Volumetric calculation for gas reservoirs.")
        g1, g2, g3, g4, g5 = st.columns(5)
        area_g = g1.number_input("Area (Acres)", key='g_a', value=640.0)
        h_g = g2.number_input("Thickness (ft)", key='g_h', value=50.0)
        poro_g = g3.number_input("Porosity (%)", key='g_p', value=15.0)
        sw_g = g4.number_input("Sw (%)", key='g_s', value=20.0)
        bgi = g5.number_input("Bgi (rcf/scf)", value=0.005)
        
        giip = 43560 * area_g * h_g * (poro_g/100) * (1 - sw_g/100) / bgi
        st.success(f"**Calculated GIIP:** {giip / 1e9:.2f} BSCF (Billion Standard Cubic Feet)")

    with st.expander("4️⃣ Oil Gravity Converter (API ↔ Specific Gravity)"):
        a1, a2 = st.columns(2)
        api_conv = a1.number_input("Oil API Gravity", value=35.0)
        sg_conv = 141.5 / (131.5 + api_conv)
        density_lb = sg_conv * 62.4
        a2.info(f"**Specific Gravity (SG):** {sg_conv:.3f} &nbsp;&nbsp;|&nbsp;&nbsp; **Density:** {density_lb:.1f} lb/ft³")

# 6. Signature Pane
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
