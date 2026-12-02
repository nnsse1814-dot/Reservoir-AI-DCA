import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image
import io
import base64
import tempfile
import os

# محاولة استيراد مكتبة petrolib (معالجة الخطأ إذا لم تكن مثبتة)
try:
    from petrolib.workflow import Quanti
    PETROLIB_AVAILABLE = True
except ImportError:
    PETROLIB_AVAILABLE = False

# ================= 1. PAGE CONFIG & ADVANCED UI/UX =================
st.set_page_config(page_title="Sirte Reservoir Atlas", layout="wide", initial_sidebar_state="expanded")

def get_base64_image(image_path):
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except Exception:
        return ""

logo_b64 = get_base64_image("logo.png")
header_logo_html = f'<img src="data:image/png;base64,{logo_b64}" width="42" style="vertical-align: text-bottom; margin-right: 12px; filter: drop-shadow(0px 4px 6px rgba(0,0,0,0.3));">' if logo_b64 else "🛢️"
footer_logo_html = f'<img src="data:image/png;base64,{logo_b64}" width="18" style="vertical-align: middle; margin-right: 6px;">' if logo_b64 else "🛢️"

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    footer {visibility: hidden;}
    .stTabs [data-baseweb="tab-list"] { gap: 10px; border-bottom: 1px solid rgba(128,128,128,0.2); }
    .stTabs [data-baseweb="tab"] { border-radius: 8px 8px 0 0; padding: 12px 24px; font-weight: 600; transition: all 0.2s;}
    .stButton > button { background: linear-gradient(90deg, #007acc 0%, #005f9e 100%); color: white; border-radius: 8px; border: none; padding: 10px 20px; font-weight: 600; width: 100%; transition: all 0.3s ease; box-shadow: 0 4px 6px rgba(0,0,0,0.2); }
    .stButton > button:hover { transform: translateY(-2px); box-shadow: 0 6px 12px rgba(0, 122, 204, 0.4); color: white; border: none;}
    .download-btn { background: #0f4c3a; color: white !important; padding: 8px 15px; border-radius: 5px; text-decoration: none; font-weight: 600; font-size: 14px; display: inline-block; margin-top: 10px; margin-bottom: 15px; transition: background 0.3s;}
    .download-btn:hover { background: #0a3528; }
    </style>
""", unsafe_allow_html=True)

def metric_card(title, value, unit="", border_color="#007acc"):
    return f"""
    <div style="background-color: rgba(128, 128, 128, 0.1); border-radius: 10px; padding: 15px 20px; border-left: 5px solid {border_color}; margin-bottom: 15px;">
        <p style="font-size: 13px; margin: 0; text-transform: uppercase; font-weight: 600; opacity: 0.8;">{title}</p>
        <h3 style="font-size: 26px; margin: 5px 0 0 0; font-weight: 800;">{value} <span style="font-size: 14px; font-weight: 600; opacity: 0.8;">{unit}</span></h3>
    </div>
    """

def top_metric_pvt(title, value, unit=""):
    return f"""
    <div style="text-align: left; padding: 10px 0;">
        <p style="font-size: 14px; margin: 0; font-weight: 600; opacity: 0.7;">{title}</p>
        <h3 style="font-size: 28px; margin: 5px 0 0 0; font-weight: 800; color: #d29922;">{value} <span style="font-size: 14px; font-weight: 600; opacity: 0.7; color: #c9d1d9;">{unit}</span></h3>
    </div>
    """

# ================= 2. SMART DATA READERS =================
def smart_read_ofm(uploaded_file):
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
            
        df.dropna(how='all', inplace=True)
        df.dropna(how='all', axis=1, inplace=True)
        df.reset_index(drop=True, inplace=True)
        
        header_idx = -1
        for i in range(min(15, len(df))):
            row_vals = [str(val).lower() for val in df.iloc[i].values]
            if any(key in val for val in row_vals for key in ['date', 'oil', 'rate', 'qo', 'time', 'stb']):
                header_idx = i
                break
                
        if header_idx != -1:
            df.columns = df.iloc[header_idx]
            df = df.iloc[header_idx+1:]
            df.reset_index(drop=True, inplace=True)
            
        df = df.loc[:, df.columns.notna()]
        return df
    except Exception:
        return None

def read_log_data(uploaded_file):
    """قراءة بيانات المجسات (Well Logs) من ملف CSV أو Excel"""
    try:
        if uploaded_file.name.endswith('.csv'):
            return pd.read_csv(uploaded_file)
        else:
            return pd.read_excel(uploaded_file)
    except Exception as e:
        return None

# ================= 3. NEW DATA QC & SURVEILLANCE FUNCTIONS =================
def hampel_filter(series, window=15, k=4.0):
    med = series.rolling(window, center=True, min_periods=5).median()
    mad = (series - med).abs().rolling(window, center=True, min_periods=5).median()
    sigma = 1.4826 * mad.clip(lower=series.abs().median() * 0.01)
    return (series - med).abs() > k * sigma

def perform_data_qc(df, date_col, hrs_col, oil_col, water_col, gas_col, min_hrs=2, max_hrs=24):
    df = df.copy()
    for col in [hrs_col, oil_col, water_col, gas_col]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df = df.dropna(subset=[date_col])
    df = df.sort_values(date_col).set_index(date_col, drop=False)
    
    total_days = len(df)
    df['shut_in'] = df[hrs_col] == 0
    df['partial_lt_min'] = (df[hrs_col] > 0) & (df[hrs_col] < min_hrs)
    df['hrs_gt_24'] = df[hrs_col] > max_hrs
    df['neg_volume'] = (df[[oil_col, water_col, gas_col]] < 0).any(axis=1)
    
    valid_mask = ((df[hrs_col] > min_hrs) & (df[oil_col] > 0) & ~df['neg_volume'])
    df_valid = df[valid_mask].copy()
    
    qc_summary = {
        'Total Calendar Days': total_days,
        'Shut-in Days': df['shut_in'].sum(),
        'Partial Days (< 2 hrs)': df['partial_lt_min'].sum(),
        'Negative Volumes': df['neg_volume'].sum(),
        'Valid Producing Days': len(df_valid)
    }
    return df_valid, qc_summary

def calculate_surveillance_metrics(df, hrs_col, oil_col, water_col, gas_col, roll_window='30D'):
    p = df.copy()
    h = p[hrs_col].clip(upper=24)
    p['q_o'] = p[oil_col] / h * 24
    p['q_w'] = p[water_col] / h * 24
    p['q_g'] = p[gas_col] / h * 24
    p['WC'] = p['q_w'] / (p['q_o'] + p['q_w'].replace(0, 1e-9))
    p['WOR'] = p['q_w'] / p['q_o'].replace(0, 1e-9)
    p['GOR'] = p['q_g'] / p['q_o'].replace(0, 1e-9)
    p['Np'] = p[oil_col].cumsum()
    p['out_GOR'] = hampel_filter(p['GOR'])
    p['out_WC'] = hampel_filter(p['WC'])
    sm = p[['q_o', 'q_w', 'WC', 'WOR', 'GOR']].rolling(roll_window, center=True, min_periods=5).median()
    return p, sm

def create_surveillance_dashboard(p, sm):
    fig = make_subplots(
        rows=2, cols=2, 
        subplot_titles=("Oil Rate (Normalized)", "Water Cut & WOR", "Gas Oil Ratio (GOR)", "Cumulative Oil (Np)"),
        vertical_spacing=0.15, horizontal_spacing=0.1,
        specs=[[{"secondary_y": False}, {"secondary_y": True}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    fig.add_trace(go.Scatter(x=p.index, y=p['q_o'], mode='markers', name='Daily Oil', marker=dict(color='gray', size=4, opacity=0.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['q_o'], mode='lines', name='Oil Trend (30d)', line=dict(color='#3DCD6F', width=2)), row=1, col=1)
    fig.update_yaxes(type="log", title_text="Oil Rate (STB/D)", row=1, col=1)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['WC']*100, mode='markers', name='Daily WC', marker=dict(color='gray', size=4, opacity=0.5)), row=1, col=2, secondary_y=False)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['WC']*100, mode='lines', name='WC Trend (30d)', line=dict(color='#4FA3FF', width=2)), row=1, col=2, secondary_y=False)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['WOR'], mode='lines', name='WOR Trend', line=dict(color='#FF2FB0', width=1.5, dash='dash')), row=1, col=2, secondary_y=True)
    fig.update_yaxes(title_text="Water Cut (%)", range=[0, 105], row=1, col=2, secondary_y=False)
    fig.update_yaxes(type="log", title_text="WOR (bbl/STB)", range=[-2, 2], row=1, col=2, secondary_y=True)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['GOR'], mode='markers', name='Daily GOR', marker=dict(color='gray', size=4, opacity=0.5)), row=2, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['GOR'], mode='lines', name='GOR Trend (30d)', line=dict(color='#FFA500', width=2)), row=2, col=1)
    outliers = p[p['out_GOR']]
    fig.add_trace(go.Scatter(x=outliers.index, y=outliers['GOR'], mode='markers', name='GOR Outliers', marker=dict(color='#f85149', symbol='x', size=6)), row=2, col=1)
    fig.update_yaxes(title_text="GOR (scf/STB)", row=2, col=1)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['Np'], mode='lines', name='Cumulative Oil', line=dict(color='#58a6ff', width=2), fill='tozeroy'), row=2, col=2)
    fig.update_yaxes(title_text="Np (STB)", row=2, col=2)
    
    fig.update_layout(height=700, template='plotly_dark', hovermode='x unified', title_text="Performance Diagnostics", showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig

# ================= 4. HEADER & SIDEBAR =================
st.markdown(f"""
    <div style="background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%); padding: 25px; border-radius: 12px; text-align: center; margin-bottom: 25px; box-shadow: 0 10px 20px rgba(0,0,0,0.3);">
        <h1 style="color: #ffffff; margin:0; font-size: 36px; font-weight: 800; letter-spacing: 1px; display: flex; align-items: center; justify-content: center;">
            {header_logo_html} SIRTE RESERVOIR PLATFORM
        </h1>
        <p style="color: #58a6ff; margin: 8px 0 0 0; font-size: 16px; font-weight: 600;">INTEGRATED RESERVOIR ENGINEERING SUITE V2.0</p>
    </div>
""", unsafe_allow_html=True)

try:
    logo = Image.open('logo.png')
    st.sidebar.image(logo, width=150)
except:
    pass

st.sidebar.markdown("### 🗂️ Project Explorer", unsafe_allow_html=True)

with st.sidebar.expander("📂 1. Project Setup", expanded=True):
    field_name = st.text_input("Field Name", value="", placeholder="")
    well_name = st.text_input("Well Name", value="", placeholder="")
    
    report_tag = f"Field: {field_name} | Well: {well_name}" if field_name and well_name else f"{field_name}{well_name}" if field_name or well_name else "Project Data"

@st.cache_data
def get_template_csv():
    df_temp = pd.DataFrame({
        "Date": ["2026-01-01", "2026-01-02", "2026-01-03"],
        "On-Stream Hrs": [24, 24, 24],
        "Oil Rate (STB/D)": [1500.0, 1485.5, 1470.0],
        "Water Rate (STB/D)": [200.0, 210.0, 215.0],
        "Gas Rate (Mscf/D)": [500.0, 495.0, 490.0]
    })
    return df_temp.to_csv(index=False).encode('utf-8')

@st.cache_data
def get_log_template_csv():
    df_temp = pd.DataFrame({
        "DEPTH": [3000.0, 3000.5, 3001.0],
        "GR": [45.2, 46.1, 44.8],
        "RT": [10.5, 11.2, 10.8],
        "RHOB": [2.25, 2.26, 2.24],
        "NPHI": [0.15, 0.14, 0.16]
    })
    return df_temp.to_csv(index=False).encode('utf-8')
    
with st.sidebar.expander("📂 2. Data Upload", expanded=True):
    st.markdown("<p style='font-size:13px; font-weight:600;'>A. Production Data (OFM)</p>", unsafe_allow_html=True)
    st.download_button(label="📥 Production Template", data=get_template_csv(), file_name="Production_Template.csv", mime="text/csv")
    prod_file = st.file_uploader("Upload Production CSV/Excel", type=['csv', 'xlsx'], key="prod_upload")
    
    st.markdown("<hr style='margin: 10px 0;'>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:13px; font-weight:600;'>B. Well Log Data</p>", unsafe_allow_html=True)
    st.download_button(label="📥 Well Log Template", data=get_log_template_csv(), file_name="WellLog_Template.csv", mime="text/csv")
    log_file = st.file_uploader("Upload Well Log CSV/Excel", type=['csv', 'xlsx'], key="log_upload")

with st.sidebar.expander("📂 3. Economics", expanded=True):
    oil_price = st.number_input("Oil Price ($/bbl)", value=65.0)
    opex_monthly = st.number_input("Well OPEX ($/month)", value=15000.0)
    economic_limit = (opex_monthly / oil_price) / 30.4 if oil_price > 0 else 0
    st.markdown(f"<p style='color: #ff9800; font-weight: bold; text-align: center; background: rgba(255, 152, 0, 0.1); padding: 5px; border-radius: 5px;'>Cut-off: {economic_limit:.1f} STB/D</p>", unsafe_allow_html=True)

# TABS CONFIGURATION (NOW 7 TABS)
tab_qc, tab_petro, tab1, tab2, tab3, tab4, tab5 = st.tabs(["🔎 Data QC", "📑 Petrophysics", "📉 AI-DCA", "📊 Monte Carlo", "🧪 PVT", "〰️ RelPerm", "🧮 Toolkit"])

def arps_equation(t, qi, b, di):
    b = max(b, 0.001)
    return qi / ((1 + b * di * t)**(1/b))

def format_plot_pvt(fig, title, y_title):
    fig.update_layout(
        title=title, xaxis_title="Pressure, psi", yaxis_title=y_title,
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', 
        margin=dict(l=40, r=20, t=40, b=30), height=300,
        xaxis=dict(gridcolor='rgba(128,128,128,0.2)', showline=True, linewidth=1, linecolor='rgba(128,128,128,0.5)'), 
        yaxis=dict(gridcolor='rgba(128,128,128,0.2)', showline=True, linewidth=1, linecolor='rgba(128,128,128,0.5)')
    )
    return fig

# ================= TAB QC =================
with tab_qc:
    if prod_file:
        df_qc = smart_read_ofm(prod_file)
        if df_qc is not None and not df_qc.empty:
            st.markdown(f"#### 🔎 Production Data QC & Surveillance [{report_tag}]")
            st.markdown("<h5 style='color: #007acc; font-weight: 600; margin-top: 15px;'>1. Map OFM Data Columns</h5>", unsafe_allow_html=True)
            
            cols = ["None"] + list(df_qc.columns)
            t_idx, h_idx, o_idx, w_idx, g_idx = 0, 0, 0, 0, 0
            
            for i, col in enumerate(df_qc.columns, start=1):
                c_str = str(col).lower()
                if t_idx == 0 and any(x in c_str for x in ['date', 'time', 'month', 'year']): t_idx = i
                elif h_idx == 0 and any(x in c_str for x in ['hour', 'hrs', 'on_stream', 'uptime', 'days']): h_idx = i
                elif o_idx == 0 and any(x in c_str for x in ['oil', 'qo', 'bbl', 'stb']): o_idx = i
                elif w_idx == 0 and any(x in c_str for x in ['water', 'qw', 'wat']): w_idx = i
                elif g_idx == 0 and any(x in c_str for x in ['gas', 'qg', 'mcf']): g_idx = i

            c1, c2, c3, c4, c5 = st.columns(5)
            date_col = c1.selectbox("Date", cols, index=t_idx, key="qc_date")
            hrs_col = c2.selectbox("Hrs (Optional)", cols, index=h_idx, key="qc_hrs")
            oil_col = c3.selectbox("Oil Rate", cols, index=o_idx, key="qc_oil")
            water_col = c4.selectbox("Water Rate (Optional)", cols, index=w_idx, key="qc_wat")
            gas_col = c5.selectbox("Gas Rate (Optional)", cols, index=g_idx, key="qc_gas")
            
            if st.button("🔍 Run QC & Diagnostics"):
                mapped_vars = [col for col in [hrs_col, oil_col, water_col, gas_col] if col != "None"]
                if date_col == "None" or oil_col == "None":
                    st.error("⚠️ Mandatory fields missing: Please select a valid Date and Oil Rate column.")
                elif date_col in mapped_vars:
                    st.error(f"⚠️ Conflict: Date column ('{date_col}') mapped to multiple variables.")
                elif len(mapped_vars) != len(set(mapped_vars)):
                    st.error("⚠️ Duplicate mappings detected.")
                else:
                    try:
                        df_process = df_qc.copy()
                        if hrs_col == "None":
                            df_process['Assumed_Hrs'] = 24
                            hrs_col = 'Assumed_Hrs'
                        if water_col == "None":
                            df_process['Assumed_Water'] = 0
                            water_col = 'Assumed_Water'
                        if gas_col == "None":
                            df_process['Assumed_Gas'] = 0
                            gas_col = 'Assumed_Gas'

                        df_valid, qc_audit = perform_data_qc(df_process, date_col, hrs_col, oil_col, water_col, gas_col)
                        
                        m1, m2, m3, m4 = st.columns(4)
                        m1.markdown(metric_card("Calendar Days", f"{qc_audit['Total Calendar Days']:,}", "", "#8b949e"), unsafe_allow_html=True)
                        m2.markdown(metric_card("Shut-in Days", f"{qc_audit['Shut-in Days']:,}", "", "#f85149"), unsafe_allow_html=True)
                        m3.markdown(metric_card("Filtered Errors", f"{qc_audit['Negative Volumes'] + qc_audit['Partial Days (< 2 hrs)']:,}", "", "#d29922"), unsafe_allow_html=True)
                        m4.markdown(metric_card("Valid Days", f"{qc_audit['Valid Producing Days']:,}", "", "#3fb950"), unsafe_allow_html=True)
                        
                        if not df_valid.empty:
                            p_data, sm_data = calculate_surveillance_metrics(df_valid, hrs_col, oil_col, water_col, gas_col)
                            fig_dashboard = create_surveillance_dashboard(p_data, sm_data)
                            st.plotly_chart(fig_dashboard, use_container_width=True, theme="streamlit")
                        else:
                            st.error("⚠️ No valid production data left.")
                    except Exception as e:
                        st.error(f"⚠️ Unexpected Error: {str(e)}.")
    else:
        st.info("👈 Upload production data from the Project Explorer to run the Data QC.")

# ================= TAB PETROPHYSICS =================
with tab_petro:
    st.markdown(f"#### 📑 Petrophysics & Log Analysis [{report_tag}]")
    if not PETROLIB_AVAILABLE:
        st.error("⚠️ The 'petrolib' package is not installed. Please add it to your requirements.txt or install it using `pip install petrolib`.")
    else:
        if log_file:
            df_log = read_log_data(log_file)
            if df_log is not None and not df_log.empty:
                st.markdown("<p style='font-size: 14px; opacity: 0.8;'>Map your log curves to perform formation evaluation using Petrolib.</p>", unsafe_allow_html=True)
                
                cols_log = ["None"] + list(df_log.columns)
                
                # Smart mapping for logs
                d_idx, gr_idx, rt_idx, rhob_idx, nphi_idx = 0, 0, 0, 0, 0
                for i, col in enumerate(df_log.columns, start=1):
                    c = str(col).lower()
                    if d_idx == 0 and any(x in c for x in ['depth', 'md', 'tvd']): d_idx = i
                    elif gr_idx == 0 and any(x in c for x in ['gr', 'gamma']): gr_idx = i
                    elif rt_idx == 0 and any(x in c for x in ['rt', 'res', 'lld']): rt_idx = i
                    elif rhob_idx == 0 and any(x in c for x in ['rhob', 'den']): rhob_idx = i
                    elif nphi_idx == 0 and any(x in c for x in ['nphi', 'neu']): nphi_idx = i

                c1, c2, c3, c4, c5 = st.columns(5)
                depth_col = c1.selectbox("Depth", cols_log, index=d_idx)
                gr_col = c2.selectbox("Gamma Ray (GR)", cols_log, index=gr_idx)
                rt_col = c3.selectbox("Resistivity (RT)", cols_log, index=rt_idx)
                rhob_col = c4.selectbox("Density (RHOB)", cols_log, index=rhob_idx)
                nphi_col = c5.selectbox("Neutron (NPHI)", cols_log, index=nphi_idx)
                
                if st.button("⚙️ Run Formation Evaluation"):
                    if "None" in [depth_col, gr_col, rt_col, rhob_col, nphi_col]:
                        st.warning("⚠️ Please map all 5 curves to proceed with the analysis.")
                    else:
                        try:
                            # 1. تجهيز البيانات وتحويلها لأرقام
                            for col in [depth_col, gr_col, rt_col, rhob_col, nphi_col]:
                                df_log[col] = pd.to_numeric(df_log[col], errors='coerce')
                            
                            df_log = df_log.dropna(subset=[depth_col, gr_col, rt_col, rhob_col, nphi_col])
                            
                            ztop = df_log[depth_col].min()
                            zbot = df_log[depth_col].max()
                            
                            # 2. استخدام Quanti من Petrolib كـ Calculation Engine
                            # نمرر اسم وهمي للـ zone (مثل 'Res') لتجنب الأخطاء
                            pp = Quanti(df_log, ['Res_Zone'], [ztop], [zbot], ['Formation'], 
                                      depth_col, gr_col, rt_col, nphi_col, rhob_col, use_mean=True)
                            
                            # حساب المعاملات (show_plot=False لمنع تداخل رسومات Matplotlib مع Streamlit)
                            vsh_df = pp.vshale(method='larionov', show_plot=False)
                            por_df = pp.porosity(method='density', show_plot=False)
                            sw_df = pp.water_saturation(method='archie', show_plot=False)
                            
                            # توليد ملخص السمك المنتج
                            flags = pp.flags(por_cutoff=0.12, vsh_cutoff=0.4, sw_cutoff=0.5, show_plot=False)
                            pay_summary = pp.paySummary(name=well_name if well_name else 'Well_X')
                            
                            st.success("✅ Petrophysical Evaluation Completed Successfully!")
                            
                            # عرض Pay Summary
                            st.markdown("##### 📊 Pay Summary Results")
                            st.dataframe(pay_summary, use_container_width=True)
                            
                            # 3. الرسم باستخدام Plotly ليتناسب مع الواجهة المظلمة
                            st.markdown("##### 📈 Interactive Triple Combo")
                            fig_log = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.02,
                                                    subplot_titles=("GR & Vshale", "Resistivity & Sw", "Density & Neutron"))
                            
                            # Track 1: GR
                            fig_log.add_trace(go.Scatter(x=df_log[gr_col], y=df_log[depth_col], name="GR", line=dict(color="green")), row=1, col=1)
                            
                            # Track 2: RT (Log Scale)
                            fig_log.add_trace(go.Scatter(x=df_log[rt_col], y=df_log[depth_col], name="RT", line=dict(color="red")), row=1, col=2)
                            fig_log.update_xaxes(type="log", row=1, col=2)
                            
                            # Track 3: RHOB and NPHI
                            fig_log.add_trace(go.Scatter(x=df_log[rhob_col], y=df_log[depth_col], name="RHOB", line=dict(color="red")), row=1, col=3)
                            fig_log.add_trace(go.Scatter(x=df_log[nphi_col], y=df_log[depth_col], name="NPHI", line=dict(color="blue", dash='dash')), row=1, col=3)
                            # عادة في مسار النيوترون/كثافة، يتم عكس محور النيوترون
                            fig_log.update_xaxes(autorange="reversed", row=1, col=3)
                            
                            fig_log.update_yaxes(autorange="reversed") # Depth increases downwards
                            fig_log.update_layout(height=800, template="plotly_dark", hovermode="y unified")
                            
                            st.plotly_chart(fig_log, use_container_width=True)
                            
                        except Exception as e:
                            st.error(f"⚠️ Error during evaluation: {e}")
        else:
            st.info("👈 Please upload a Well Log file (CSV/Excel) from the sidebar to start petrophysical analysis.")

# ================= TAB 1: AI-DCA =================
with tab1:
    if prod_file:
        df = smart_read_ofm(prod_file)
        if df is not None and not df.empty:
            time_idx, rate_idx = 0, min(1, len(df.columns)-1)
            for i, col in enumerate(df.columns):
                c_str = str(col).lower()
                if any(x in c_str for x in ['date', 'time', 'month', 'year']): time_idx = i
                if any(x in c_str for x in ['oil', 'rate', 'qo', 'stb', 'prod']): rate_idx = i

            c1, c2, c3 = st.columns(3)
            time_col = c1.selectbox("Time/Date Column", df.columns, index=time_idx)
            rate_col = c2.selectbox("Oil Rate Column (STB/D)", df.columns, index=rate_idx)
            plot_type = c3.selectbox("Y-Axis Scale", ["Logarithmic", "Linear"])
            
            if st.button("🚀 Run AI History Matching & Forecast"):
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
                        m1.markdown(metric_card("Initial Rate (qi)", f"{qi_opt:.0f}", "STB/D", "#58a6ff"), unsafe_allow_html=True)
                        m2.markdown(metric_card("Decline (b-factor)", f"{b_opt:.2f}", "", "#3fb950"), unsafe_allow_html=True)
                        m3.markdown(metric_card("Decline Rate (di)", f"{di_opt:.3f}", "/m", "#d29922"), unsafe_allow_html=True)
                        m4.markdown(metric_card("Economic EUR", f"{eur_eco/1000:.1f}", "MSTB", "#f85149"), unsafe_allow_html=True)
                        
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=t_valid, y=q_valid, mode='markers', name='History', marker=dict(color='#8b949e', size=6)))
                        fig.add_trace(go.Scatter(x=t_eco, y=q_eco, mode='lines', name='AI Forecast', line=dict(color='#58a6ff', width=3)))
                        fig.add_hline(y=economic_limit, line_dash="dot", line_color="#f85149", annotation_text="Economic Limit")
                        
                        yaxis_type = "log" if plot_type == "Logarithmic" else "linear"
                        fig.update_layout(title=f"Decline Curve Analysis - {report_tag}", yaxis_type=yaxis_type, xaxis_title="Producing Months", yaxis_title="Oil Rate (STB/D)", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#c9d1d9'))
                        st.plotly_chart(fig, use_container_width=True, theme="streamlit")
                    except RuntimeError:
                        st.error("⚠️ AI Failed to converge.")
                else:
                    st.warning("⚠️ Insufficient valid production data.")
    else:
        st.info("👈 Upload production data from the Project Explorer to run the AI-DCA.")

# ================= TAB 2: Monte Carlo Volumetrics =================
with tab2:
    st.markdown(f"#### 📊 Probabilistic OOIP Assessment [{report_tag}]")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("<p style='font-size: 14px; font-weight: 600; margin-bottom: 0px;'>Area (Acres)</p>", unsafe_allow_html=True)
        area_min = st.number_input("Min", value=100.0, key="a_min")
        area_ml = st.number_input("Most Likely", value=250.0, key="a_ml")
        area_max = st.number_input("Max", value=400.0, key="a_max")
    with c2:
        st.markdown("<p style='font-size: 14px; font-weight: 600; margin-bottom: 0px;'>Net Pay Thickness (ft)</p>", unsafe_allow_html=True)
        thick_min = st.number_input("Min", value=30.0, key="h_min")
        thick_ml = st.number_input("Most Likely", value=50.0, key="h_ml")
        thick_max = st.number_input("Max", value=80.0, key="h_max")
    with c3:
        st.markdown("<p style='font-size: 14px; font-weight: 600; margin-bottom: 0px;'>Porosity (%)</p>", unsafe_allow_html=True)
        poro_min = st.number_input("Min", value=10.0, key="p_min")
        poro_ml = st.number_input("Most Likely", value=15.0, key="p_ml")
        poro_max = st.number_input("Max", value=20.0, key="p_max")
        
    c4, c5, c6 = st.columns(3)
    with c4:
        st.markdown("<p style='font-size: 14px; font-weight: 600; margin-bottom: 0px;'>Water Saturation, Sw (%)</p>", unsafe_allow_html=True)
        sw_min = st.number_input("Min", value=15.0, key="sw_min")
        sw_ml = st.number_input("Most Likely", value=20.0, key="sw_ml")
        sw_max = st.number_input("Max", value=25.0, key="sw_max")
    with c5:
        st.markdown("<p style='font-size: 14px; font-weight: 600; margin-bottom: 0px;'>Formation Volume Factor, Boi</p>", unsafe_allow_html=True)
        boi_min = st.number_input("Min", value=1.15, key="b_min")
        boi_ml = st.number_input("Most Likely", value=1.20, key="b_ml")
        boi_max = st.number_input("Max", value=1.25, key="b_max")
    
    if st.button("📊 Run Monte Carlo Simulation"):
        if (area_min <= area_ml <= area_max) and (thick_min <= thick_ml <= thick_max) and (poro_min <= poro_ml <= poro_max) and (sw_min <= sw_ml <= sw_max) and (boi_min <= boi_ml <= boi_max):
            N = 10000
            area_dist = np.random.triangular(area_min, area_ml, area_max, N)
            thick_dist = np.random.triangular(thick_min, thick_ml, thick_max, N)
            poro_dist = np.random.triangular(poro_min/100, poro_ml/100, poro_max/100, N)
            sw_dist = np.random.triangular(sw_min/100, sw_ml/100, sw_max/100, N)
            boi_dist = np.random.triangular(boi_min, boi_ml, boi_max, N)
            
            ooip_dist = 7758 * area_dist * thick_dist * poro_dist * (1 - sw_dist) / boi_dist
            p90, p50, p10 = np.percentile(ooip_dist, [10, 50, 90])
            
            m1, m2, m3 = st.columns(3)
            m1.markdown(metric_card("P90 (Proven)", f"{p90/1e6:.2f}", "MMSTB", "#d29922"), unsafe_allow_html=True)
            m2.markdown(metric_card("P50 (Probable)", f"{p50/1e6:.2f}", "MMSTB", "#3fb950"), unsafe_allow_html=True)
            m3.markdown(metric_card("P10 (Possible)", f"{p10/1e6:.2f}", "MMSTB", "#58a6ff"), unsafe_allow_html=True)
            
            fig2 = go.Figure(data=[go.Histogram(x=ooip_dist/1e6, nbinsx=50, marker_color='#3fb950', opacity=0.8)])
            fig2.update_layout(title=f"OOIP Probability Distribution - {report_tag}", xaxis_title="OOIP (MMSTB)", yaxis_title="Frequency", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#c9d1d9'))
            st.plotly_chart(fig2, use_container_width=True, theme="streamlit")
        else:
            st.error("⚠️ Ensure Min <= Most Likely <= Max for all input variables.")

# ================= TAB 3: PVT CALCULATOR =================
with tab3:
    st.markdown(f"#### 🧪 PVT Calculator [{report_tag}]")
    col_input, col_output = st.columns([1, 3])
    
    with col_input:
        st.markdown("<h5 style='color: #007acc; font-weight: 700;'>Reservoir</h5>", unsafe_allow_html=True)
        p_res = st.number_input("Reservoir pressure (psi)", value=4200.0, step=100.0)
        t_res = st.number_input("Reservoir temperature (°F)", value=250.0, step=10.0)
        st.markdown("<h5 style='color: #007acc; font-weight: 700; margin-top: 15px;'>Oil</h5>", unsafe_allow_html=True)
        api = st.number_input("Oil gravity (°API)", value=32.0, step=1.0)
        rsi = st.number_input("Initial GOR, Rsi (scf/STB)", value=412.0, step=10.0)
        st.markdown("<h5 style='color: #007acc; font-weight: 700; margin-top: 15px;'>Gas & Water</h5>", unsafe_allow_html=True)
        yg = st.number_input("Gas gravity (air = 1)", value=0.85, step=0.01)
    
    with col_output:
        a = 0.00091 * t_res - 0.0125 * api
        pb = 18.2 * (((rsi / yg)**0.83) * (10**a) - 1.4)
        sg_o = 141.5 / (131.5 + api)
        bo_pb = 0.9759 + 0.00012 * (rsi * ((yg / sg_o)**0.5) + 1.25 * t_res)**1.2
        x_vis = (t_res ** -1.163) * np.exp(6.9824 - 0.04658 * api)
        mu_od = (10 ** x_vis) - 1
        A_vis = 10.715 * (rsi + 100) ** -0.515
        B_vis = 5.44 * (rsi + 150) ** -0.338
        mu_ob = A_vis * (mu_od ** B_vis)
        
        p_pr = p_res / (709.6 - 58.7*yg)
        t_pr = (t_res + 460) / (170.5 + 307.3*yg)
        z_res = 1 - (3.53*p_pr)/(10**(0.9813*t_pr)) + (0.274*p_pr**2)/(10**(0.8157*t_pr))
        
        t1, t2, t3, t4 = st.columns(4)
        t1.markdown(top_metric_pvt("Bubble point, Pb (psi)", f"{pb:,.0f}"), unsafe_allow_html=True)
        t2.markdown(top_metric_pvt("Bo at Pb (bbl/STB)", f"{bo_pb:.3f}"), unsafe_allow_html=True)
        t3.markdown(top_metric_pvt("Oil viscosity at Pb (cP)", f"{mu_ob:.4f}"), unsafe_allow_html=True)
        t4.markdown(top_metric_pvt("z at reservoir pressure", f"{abs(z_res):.4f}"), unsafe_allow_html=True)
        
        p_arr = np.linspace(15, max(p_res, pb + 500), 25)
        rs_arr, bo_arr, mu_arr, z_arr, bg_arr = [], [], [], [], []
        co = 1.5e-5
        
        for p in p_arr:
            if p <= pb:
                rs_calc = yg * (((p / 18.2) + 1.4) * (10**(-a)))**(1/0.83)
                bo_calc = 0.9759 + 0.00012 * (rs_calc * ((yg / sg_o)**0.5) + 1.25 * t_res)**1.2
                mu_calc = A_vis * (mu_od ** B_vis) 
            else:
                rs_calc = rsi
                bo_calc = bo_pb * np.exp(-co * (p - pb))
                mu_calc = mu_ob * (p/pb)**(1.118*(rs_calc)**0.028) 
            
            p_pr = p / (709.6 - 58.7*yg)
            z_calc = abs(1 - (3.53*p_pr)/(10**(0.9813*t_pr)) + (0.274*p_pr**2)/(10**(0.8157*t_pr)))
            bg_calc = 0.02827 * z_calc * (t_res + 460) / p
            
            rs_arr.append(rs_calc)
            bo_arr.append(bo_calc)
            mu_arr.append(mu_calc)
            z_arr.append(z_calc)
            bg_arr.append(bg_calc)
            
        c_oil1, c_oil2 = st.columns(2)
        with c_oil1:
            fig_rs = go.Figure()
            fig_rs.add_trace(go.Scatter(x=p_arr, y=rs_arr, mode='lines+markers', line=dict(color='#d2691e', width=3), name='Rs'))
            fig_rs.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text="Pb")
            st.plotly_chart(format_plot_pvt(fig_rs, "Solution gas-oil ratio, Rs (scf/STB)", ""), use_container_width=True, theme="streamlit")
        with c_oil2:
            fig_bo = go.Figure()
            fig_bo.add_trace(go.Scatter(x=p_arr, y=bo_arr, mode='lines+markers', line=dict(color='#b87333', width=3), name='Bo'))
            fig_bo.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text="Pb")
            st.plotly_chart(format_plot_pvt(fig_bo, "Oil formation volume factor, Bo (bbl/STB)", ""), use_container_width=True, theme="streamlit")
            
        st.markdown("<h4 style='color: #c9d1d9; margin-top: 15px;'>Results table</h4>", unsafe_allow_html=True)
        df_results = pd.DataFrame({
            "Pressure (psi)": np.round(p_arr, 1),
            "z-factor": np.round(z_arr, 4),
            "Bg (rcf/scf)": np.round(bg_arr, 5),
            "Rs (scf/STB)": np.round(rs_arr, 0),
            "Bo (bbl/STB)": np.round(bo_arr, 3)
        })
        st.dataframe(df_results, use_container_width=True, height=250)

# ================= TAB 4: RelPerm (ECLIPSE SWOF) =================
with tab4:
    st.markdown(f"#### 〰️ Corey Relative Permeability Generator [{report_tag}]")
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
            fig3.add_trace(go.Scatter(x=sw_array, y=krw_array, mode='lines', name='Krw (Water)', line=dict(color='#58a6ff', width=4)))
            fig3.add_trace(go.Scatter(x=sw_array, y=kro_array, mode='lines', name='Krow (Oil)', line=dict(color='#3fb950', width=4)))
            fig3.update_layout(title=f"Relative Permeability Curves - {report_tag}", xaxis_title="Sw", yaxis_title="Kr", xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#c9d1d9'))
            st.plotly_chart(fig3, use_container_width=True, theme="streamlit")
        with col_data:
            swof_df = pd.DataFrame({"Sw": sw_array, "Krw": krw_array, "Krow": kro_array, "Pcow": pc_array})
            st.dataframe(swof_df.style.format("{:.4f}"), height=350, use_container_width=True)

# ================= TAB 5: 11-TOOLKIT =================
with tab5:
    st.markdown(f"#### 🧮 Comprehensive Reservoir Engineering Toolkit [{report_tag}]")
    
    with st.expander("1️⃣ Nodal Analysis (IPR vs VLP Intersection)"):
        n1, n2, n3, n4 = st.columns(4)
        pr_n = n1.number_input("Reservoir Pres (Pr)", value=2500.0, key='n_pr')
        pi_n = n2.number_input("PI (J)", value=2.5, key='n_pi')
        pwh_n = n3.number_input("THP (psi)", value=200.0, key='n_pwh')
        tvd_n = n4.number_input("TVD (ft)", value=5000.0, key='n_tvd')
        
        if st.button("Plot Nodal Analysis", key='btn_nodal'):
            q_arr_n = np.linspace(0, pr_n * pi_n * 1.2, 50)
            ipr_p = np.where(pr_n - (q_arr_n / pi_n) < 0, 0, pr_n - (q_arr_n / pi_n))
            vlp_p = pwh_n + (0.433 * 0.85 * tvd_n) + 0.0001 * (q_arr_n ** 1.8)
            fig_nodal = go.Figure()
            fig_nodal.add_trace(go.Scatter(x=q_arr_n, y=ipr_p, mode='lines', name='IPR', line=dict(color='#3fb950', width=4)))
            fig_nodal.add_trace(go.Scatter(x=q_arr_n, y=vlp_p, mode='lines', name='VLP', line=dict(color='#d29922', width=4)))
            st.plotly_chart(fig_nodal, use_container_width=True, theme="streamlit")

# ================= FOOTER =================
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(
    f"""
    <div style="text-align: center; padding: 25px; border-top: 1px solid rgba(128,128,128,0.2); margin-top: 40px;">
        <p style="margin-bottom: 10px; font-weight: 800; letter-spacing: 1px; opacity: 0.9;">
            ⚡ POWERED BY <b style="color: #58a6ff;">NASR BALASH</b>
        </p>
        <p style="font-size: 14px; opacity: 0.8; margin-bottom: 15px;">
            Engineering Equations Reviewed by <b style="color: #58a6ff;">MOHSEN ALI</b>
        </p>
        <div style="font-size: 14px; opacity: 0.8; margin: 0; display: flex; align-items: center; justify-content: center;">
            Reservoir Engineers &nbsp;|&nbsp; {footer_logo_html} <span style="font-weight: 600;">Sirte Oil Company</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
