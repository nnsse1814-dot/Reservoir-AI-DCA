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
st.markdown("##### AI-DCA | Volumetrics | PVT | RelPerm | Geosteering | Advanced RE Toolkit")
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
                        fig.update_layout(title=f"Production Window: {well_name}", yaxis_type=yaxis_type, xaxis_title="Producing Months", yaxis_title="Oil Rate (STB/D)", template="plotly_dark", plot_bgcolor='#1e1e1e', paper_bgcolor='#1e1e1e')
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
    rs_arr, bo_arr = np.zeros_like(p_arr), np.zeros_like(p_arr)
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
    c1, c2, c3, c4 = st.columns(4)
    swc = c1.number_input("Connate Water (Swc)", min_value=0.01, max_value=0.50, value=0.20, step=0.01)
    sor = c2.number_input("Residual Oil (Sorw)", min_value=0.01, max_value=0.50, value=0.25, step=0.01)
    nw = c3.number_input("Water Exponent (nw)", min_value=1.0, max_value=6.0, value=2.0, step=0.1)
    no = c4.number_input("Oil Exponent (no)", min_value=1.0, max_value=6.0, value=2.0, step=0.1)
    
    if swc + sor < 1.0:
        sw_array = np.linspace(swc, 1-sor, 30)
        krw_array = 0.3 * (((sw_array - swc) / (1 - swc - sor)) ** nw)
        kro_array = 0.8 * (((1 - sw_array - sor) / (1 - swc - sor)) ** no)
        pc_array = np.zeros_like(sw_array)
        
        col_plot, col_data = st.columns([2, 1])
        with col_plot:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=sw_array, y=krw_array, mode='lines', name='Krw (Water)', line=dict(color='#007acc', width=4)))
            fig3.add_trace(go.Scatter(x=sw_array, y=kro_array, mode='lines', name='Krow (Oil)', line=dict(color='#28a745', width=4)))
            fig3.update_layout(title="Relative Permeability Curves", xaxis_title="Water Saturation (Sw)", yaxis_title="Relative Permeability (Kr)", xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]), template="plotly_dark", plot_bgcolor='#1e1e1e', paper_bgcolor='#1e1e1e', height=450)
            st.plotly_chart(fig3, use_container_width=True)
            
        with col_data:
            swof_df = pd.DataFrame({"Sw": sw_array, "Krw": krw_array, "Krow": kro_array, "Pcow": pc_array})
            st.markdown("**ECLIPSE SWOF Format**")
            st.dataframe(swof_df.style.format("{:.4f}"), height=400)
    else:
        st.error("⚠️ Invalid saturations! (Swc + Sorw) must be less than 1.0.")

# ================= TAB 5: ADVANCED GEOSTEERING =================
with tab5:
    st.markdown("#### 🎯 Advanced Geosteering Simulator (PeriScope Style)")
    
    # إعدادات المكمن (Reservoir Boundaries)
    r1, r2, r3, r4 = st.columns(4)
    entry_tvd = r1.number_input("Entry TVD (ft)", value=5010.0, step=10.0)
    res_thick = r2.number_input("Payzone Thickness (ft)", value=25.0, step=1.0)
    dip_angle = r3.number_input("Formation Dip (deg)", value=1.5, step=0.1)
    sweet_spot = r4.number_input("Target Sweet Spot (ft from Top)", value=10.0, step=1.0)

    if 'md' not in st.session_state or st.button("🔄 Initialize / Reset Wellpath"):
        st.session_state.md = [0.0]
        st.session_state.tvd = [entry_tvd]
        st.session_state.inc = [90.0] # زاوية الدخول الافتراضية

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    target_inc = c1.number_input("Target Inclination (deg)", min_value=70.0, max_value=110.0, value=90.0, step=0.1)
    stand_len = c2.number_input("Stand Length (ft MD)", value=90.0, step=30.0)
    
    with c3:
        st.write("")
        if st.button("🛠️ Drill Next Stand"):
            new_md = st.session_state.md[-1] + stand_len
            new_tvd = st.session_state.tvd[-1] + stand_len * np.cos(np.radians(target_inc))
            st.session_state.md.append(new_md)
            st.session_state.tvd.append(new_tvd)
            st.session_state.inc.append(target_inc)

    md_arr, tvd_arr, inc_arr = np.array(st.session_state.md), np.array(st.session_state.tvd), np.array(st.session_state.inc)
    
    # حساب المسافة للسقف والقاع (Distance to Boundary - DTB)
    current_md = md_arr[-1]
    current_tvd = tvd_arr[-1]
    current_top = entry_tvd + (current_md * np.tan(np.radians(dip_angle)))
    current_base = current_top + res_thick
    dtb_top = current_tvd - current_top
    dtb_base = current_base - current_tvd
    
    # حساب Dogleg Severity (DLS)
    dls = 0.0
    if len(md_arr) > 1:
        dls = abs(inc_arr[-1] - inc_arr[-2]) / (md_arr[-1] - md_arr[-2]) * 100

    # مؤشرات الحفر اللحظية
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f"<div class='metric-box'><b>Current MD / TVD:</b> {current_md:.0f} / {current_tvd:.1f} ft</div>", unsafe_allow_html=True)
    m2.markdown(f"<div class='metric-box'><b>Dogleg (DLS):</b> {dls:.2f} °/100ft</div>", unsafe_allow_html=True)
    m3.markdown(f"<div class='metric-box' style='border-left-color:#ff9800;'><b>DTB Top:</b> {dtb_top:.1f} ft</div>", unsafe_allow_html=True)
    m4.markdown(f"<div class='metric-box' style='border-left-color:#ff9800;'><b>DTB Base:</b> {dtb_base:.1f} ft</div>", unsafe_allow_html=True)

    # رسم الجيولوجيا ومسار البئر
    max_md = max(1000, current_md + 500)
    plot_md = np.linspace(0, max_md, 100)
    top_tvd_plot = entry_tvd + plot_md * np.tan(np.radians(dip_angle))
    bot_tvd_plot = top_tvd_plot + res_thick 
    sweet_tvd_plot = top_tvd_plot + sweet_spot

    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=plot_md, y=top_tvd_plot, mode='lines', name='Top Shale Boundary', line=dict(color='orange', width=2)))
    fig4.add_trace(go.Scatter(x=plot_md, y=bot_tvd_plot, mode='lines', name='Base Boundary', fill='tonexty', fillcolor='rgba(255, 165, 0, 0.2)', line=dict(color='orange', width=2)))
    fig4.add_trace(go.Scatter(x=plot_md, y=sweet_tvd_plot, mode='lines', name='Target Sweet Spot', line=dict(color='green', width=1, dash='dash')))
    fig4.add_trace(go.Scatter(x=md_arr, y=tvd_arr, mode='lines+markers', name='Well Trajectory', line=dict(color='#007acc', width=4)))
    fig4.add_trace(go.Scatter(x=[current_md], y=[current_tvd], mode='markers', name='Bit Position', marker=dict(color='red', size=14, symbol='star')))

    fig4.update_yaxes(autorange="reversed")
    fig4.update_layout(xaxis_title="Measured Depth (MD) - ft", yaxis_title="True Vertical Depth (TVD) - ft", template="plotly_dark", plot_bgcolor='#1e1e1e', paper_bgcolor='#1e1e1e', height=500)
    st.plotly_chart(fig4, use_container_width=True)
    
    if dtb_top < 0:
        st.error("🚨 ALERT: Drill bit exited into the OVERLYING SHALE!")
    elif dtb_base < 0:
        st.error("🚨 ALERT: Drill bit exited into the UNDERLYING SHALE!")

# ================= TAB 6: ADVANCED RE TOOLKIT =================
with tab6:
    st.markdown("#### 🧮 Advanced Reservoir Engineering Toolkit")
    
    with st.expander("1️⃣ Two-Phase IPR (Vogel's Equation)", expanded=True):
        st.write("Generate Inflow Performance Relationship (IPR) for saturated oil wells.")
        v1, v2, v3, v4 = st.columns(4)
        pr_v = v1.number_input("Reservoir Pres (Pr)", value=3000.0)
        pb_v = v2.number_input("Bubble Point (Pb)", value=3000.0) # Assuming Pr = Pb for Vogel
        q_test = v3.number_input("Test Rate (STB/D)", value=1000.0)
        pwf_test = v4.number_input("Test Pwf (psi)", value=2000.0)
        
        if st.button("Generate IPR Curve"):
            if pwf_test < pr_v:
                qmax = q_test / (1 - 0.2*(pwf_test/pr_v) - 0.8*(pwf_test/pr_v)**2)
                pwf_arr = np.linspace(0, pr_v, 20)
                q_arr = qmax * (1 - 0.2*(pwf_arr/pr_v) - 0.8*(pwf_arr/pr_v)**2)
                
                fig_ipr = go.Figure()
                fig_ipr.add_trace(go.Scatter(x=q_arr, y=pwf_arr, mode='lines', name='Vogel IPR', line=dict(color='#007acc', width=3)))
                fig_ipr.add_trace(go.Scatter(x=[q_test], y=[pwf_test], mode='markers', name='Test Point', marker=dict(color='red', size=10)))
                fig_ipr.update_layout(title=f"AOF (Qmax): {qmax:.0f} STB/D", xaxis_title="Rate (STB/D)", yaxis_title="Pwf (psi)", template="plotly_dark", plot_bgcolor='#1e1e1e', paper_bgcolor='#1e1e1e', height=400)
                st.plotly_chart(fig_ipr, use_container_width=True)
            else:
                st.error("Test Pwf must be less than Pr.")

    with st.expander("2️⃣ Gas Material Balance (P/Z Plot)"):
        st.write("Calculate Original Gas In Place (OGIP) using P/Z decline.")
        st.write("Enter historical Pressure and Cumulative Production (Gp) data:")
        
        # جدول إدخال تفاعلي
        pz_df = pd.DataFrame({"Pressure (psi)": [4000, 3500, 3000], "Z-factor": [0.85, 0.82, 0.80], "Gp (BSCF)": [0, 15, 32]})
        edited_pz = st.data_editor(pz_df, num_rows="dynamic")
        
        if st.button("Plot P/Z & Calculate OGIP"):
            try:
                p_arr = edited_pz["Pressure (psi)"].values
                z_arr = edited_pz["Z-factor"].values
                gp_arr = edited_pz["Gp (BSCF)"].values
                pz_calc = p_arr / z_arr
                
                # مطابقة خطية (Linear Fit) لإيجاد تقاطع X (وهو OGIP)
                slope, intercept = np.polyfit(gp_arr, pz_calc, 1)
                ogip = -intercept / slope
                
                fit_gp = np.linspace(0, ogip, 20)
                fit_pz = slope * fit_gp + intercept
                
                fig_pz = go.Figure()
                fig_pz.add_trace(go.Scatter(x=gp_arr, y=pz_calc, mode='markers', name='Historical Data', marker=dict(size=10, color='red')))
                fig_pz.add_trace(go.Scatter(x=fit_gp, y=fit_pz, mode='lines', name='P/Z Straight Line', line=dict(dash='dash', color='blue')))
                fig_pz.update_layout(title=f"Estimated OGIP: {ogip:.1f} BSCF", xaxis_title="Cumulative Gas Production, Gp (BSCF)", yaxis_title="P/Z (psi)", template="plotly_dark", plot_bgcolor='#1e1e1e', paper_bgcolor='#1e1e1e', height=400)
                st.plotly_chart(fig_pz, use_container_width=True)
            except Exception as e:
                st.error("Please enter valid numerical data.")

    with st.expander("3️⃣ Horner Well Test Analysis (Build-up)"):
        st.write("Estimate Permeability (k) and Skin (S) from semi-log Horner slope.")
        h1, h2, h3, h4 = st.columns(4)
        q_h = h1.number_input("Rate before shut-in (STB/D)", value=500.0)
        bo_h = h2.number_input("Bo (rb/stb) ", value=1.2)
        mu_h = h3.number_input("Viscosity (cp) ", value=1.5)
        h_h = h4.number_input("Net Pay h (ft)", value=40.0)
        
        s1, s2 = st.columns(2)
        slope = s1.number_input("Horner Slope m (psi/cycle)", value=50.0)
        p1hr = s2.number_input("P at 1 hr (psi)", value=2500.0)
        
        if st.button("Calculate Permeability & Skin"):
            k_val = (162.6 * q_h * bo_h * mu_h) / (abs(slope) * h_h)
            st.success(f"**Calculated Permeability (k):** {k_val:.1f} md")
            st.info("Note: Skin calculation requires porosity, total compressibility, and wellbore radius to complete (coming in next update).")

    with st.expander("4️⃣ Fractional Flow Curve Predictor (Waterflood)"):
        st.write("Predict water cut behavior based on viscosities.")
        f1, f2 = st.columns(2)
        mu_oil = f1.number_input("Oil Viscosity (cp)", value=2.5)
        mu_wat = f2.number_input("Water Viscosity (cp)", value=0.8)
        
        if st.button("Plot Fractional Flow (fw)"):
            sw_f = np.linspace(0.2, 0.8, 50)
            krw_f = 0.3 * ((sw_f - 0.2) / (0.6))**2
            kro_f = 0.8 * ((0.8 - sw_f) / (0.6))**2
            
            # معادلة التدفق الجزئي المبسطة (تجاهل الجاذبية والضغط الشعري)
            fw = 1 / (1 + (kro_f * mu_wat) / (krw_f * mu_oil + 1e-9))
            
            fig_fw = go.Figure()
            fig_fw.add_trace(go.Scatter(x=sw_f, y=fw, mode='lines', name='Fractional Flow', line=dict(color='cyan', width=4)))
            fig_fw.update_layout(title="Water Fractional Flow vs Saturation", xaxis_title="Water Saturation (Sw)", yaxis_title="Water Cut (fw)", template="plotly_dark", plot_bgcolor='#1e1e1e', paper_bgcolor='#1e1e1e', height=400)
            st.plotly_chart(fig_fw, use_container_width=True)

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
