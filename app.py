import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image
import io
import base64

# محاولة استيراد مكتبات البتروفيزياء
try:
    from petrolib.workflow import Quanti
    import lasio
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

def format_plot_pvt(fig, title, y_title):
    fig.update_layout(
        title=title, xaxis_title="Pressure, psi", yaxis_title=y_title,
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', 
        margin=dict(l=40, r=20, t=40, b=30), height=300,
        xaxis=dict(gridcolor='rgba(128,128,128,0.2)', showline=True, linewidth=1, linecolor='rgba(128,128,128,0.5)'), 
        yaxis=dict(gridcolor='rgba(128,128,128,0.2)', showline=True, linewidth=1, linecolor='rgba(128,128,128,0.5)')
    )
    return fig

def arps_equation(t, qi, b, di):
    b = max(b, 0.001)
    return qi / ((1 + b * di * t)**(1/b))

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
    """دالة قراءة بيانات البئر تدعم ملفات LAS، CSV، و Excel"""
    try:
        file_name = uploaded_file.name.lower()
        if file_name.endswith('.las'):
            bytes_data = uploaded_file.read().decode('utf-8', errors='replace')
            las = lasio.read(bytes_data)
            df = las.df()
            df.reset_index(inplace=True)
            return df
        elif file_name.endswith('.csv'):
            return pd.read_csv(uploaded_file)
        elif file_name.endswith(('.xls', '.xlsx')):
            return pd.read_excel(uploaded_file)
        else:
            return None
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return None

# ================= 3. DATA QC & SURVEILLANCE FUNCTIONS =================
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
    st.markdown("<p style='font-size:13px; font-weight:600;'>B. Well Log Data (LAS/CSV)</p>", unsafe_allow_html=True)
    st.download_button(label="📥 Log CSV Template", data=get_log_template_csv(), file_name="WellLog_Template.csv", mime="text/csv")
    log_file = st.file_uploader("Upload Well Log File (.las, .csv, .xlsx)", type=['las', 'csv', 'xlsx'], key="log_upload")

with st.sidebar.expander("📂 3. Economics", expanded=True):
    oil_price = st.number_input("Oil Price ($/bbl)", value=65.0)
    opex_monthly = st.number_input("Well OPEX ($/month)", value=15000.0)
    economic_limit = (opex_monthly / oil_price) / 30.4 if oil_price > 0 else 0
    st.markdown(f"<p style='color: #ff9800; font-weight: bold; text-align: center; background: rgba(255, 152, 0, 0.1); padding: 5px; border-radius: 5px;'>Cut-off: {economic_limit:.1f} STB/D</p>", unsafe_allow_html=True)

# TABS CONFIGURATION (7 TABS)
tab_qc, tab_petro, tab1, tab2, tab3, tab4, tab5 = st.tabs(["🔎 Data QC", "📑 Petrophysics", "📉 AI-DCA", "📊 Monte Carlo", "🧪 PVT Calculator", "〰️ RelPerm", "🧮 RE Toolkit"])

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
        st.error("⚠️ Requirements missing. Please ensure `petrolib` and `lasio` are installed via requirements.txt.")
    else:
        if log_file:
            df_log = read_log_data(log_file)
            if df_log is not None and not df_log.empty:
                st.markdown("<p style='font-size: 14px; opacity: 0.8;'>Map your log curves to perform formation evaluation. Density & Neutron are optional if missing from the LAS file.</p>", unsafe_allow_html=True)
                
                cols_log = ["None"] + list(df_log.columns)
                
                d_idx, gr_idx, rt_idx, rhob_idx, nphi_idx = 0, 0, 0, 0, 0
                for i, col in enumerate(df_log.columns, start=1):
                    c = str(col).lower()
                    if d_idx == 0 and any(x in c for x in ['dept', 'depth', 'md', 'tvd']): d_idx = i
                    elif gr_idx == 0 and any(x in c for x in ['gr', 'gamma', 'sgr', 'cgr']): gr_idx = i
                    elif rt_idx == 0 and any(x in c for x in ['rt', 'res', 'lld', 'ild', 'rd', 'atr', 'deep']): rt_idx = i
                    elif rhob_idx == 0 and any(x in c for x in ['rhob', 'rhoz', 'den', 'zden', 'bden']): rhob_idx = i
                    elif nphi_idx == 0 and any(x in c for x in ['nphi', 'tnph', 'neu', 'cnc', 'npor', 'cnl']): nphi_idx = i

                c1, c2, c3, c4, c5 = st.columns(5)
                depth_col = c1.selectbox("Depth *", cols_log, index=d_idx, key="petro_depth")
                gr_col = c2.selectbox("Gamma Ray (GR) *", cols_log, index=gr_idx, key="petro_gr")
                rt_col = c3.selectbox("Resistivity (RT) *", cols_log, index=rt_idx, key="petro_rt")
                rhob_col = c4.selectbox("Density (Optional)", cols_log, index=rhob_idx, key="petro_rhob")
                nphi_col = c5.selectbox("Neutron (Optional)", cols_log, index=nphi_idx, key="petro_nphi")
                
                if st.button("⚙️ Run Formation Evaluation"):
                    if "None" in [depth_col, gr_col, rt_col]:
                        st.warning("⚠️ Depth, Gamma Ray (GR), and Resistivity (RT) are mandatory.")
                    else:
                        try:
                            df_work = df_log.copy()
                            has_rhob = rhob_col != "None"
                            has_nphi = nphi_col != "None"

                            # تنظيف القيم الشاذة الشائعة في LAS مثل -999.25
                            df_work.replace([-999.25, -999, -9999], np.nan, inplace=True)

                            for col in [depth_col, gr_col, rt_col]:
                                df_work[col] = pd.to_numeric(df_work[col], errors='coerce')
                            
                            if has_rhob:
                                df_work[rhob_col] = pd.to_numeric(df_work[rhob_col], errors='coerce')
                            else:
                                df_work['__DUMMY_RHOB__'] = 2.35
                                
                            if has_nphi:
                                df_work[nphi_col] = pd.to_numeric(df_work[nphi_col], errors='coerce')
                            else:
                                df_work['__DUMMY_NPHI__'] = 0.18

                            df_work = df_work.dropna(subset=[depth_col, gr_col, rt_col]).sort_values(depth_col)

                            if df_work.empty:
                                st.error("⚠️ No valid numeric rows found after cleaning null values (-999.25).")
                            else:
                                active_rhob = rhob_col if has_rhob else '__DUMMY_RHOB__'
                                active_nphi = nphi_col if has_nphi else '__DUMMY_NPHI__'

                                # إعداد الـ DataFrame بحيث يكون العمق هو الـ Index كما تتطلبه مكتبة petrolib
                                df_petro = df_work.set_index(depth_col, drop=False)
                                ztop = float(df_work[depth_col].min())
                                zbot = float(df_work[depth_col].max())

                                try:
                                    pp = Quanti(df_petro, ['Res_Zone'], [ztop], [zbot], ['Formation'], 
                                                depth_col, gr_col, rt_col, active_nphi, active_rhob, use_mean=True)
                                    vsh_res = pp.vshale(method='larionov', show_plot=False)
                                    df_work['VSH'] = np.clip(vsh_res['VSH'].values if isinstance(vsh_res, pd.DataFrame) and 'VSH' in vsh_res else (df_work[gr_col] - df_work[gr_col].min()) / (df_work[gr_col].max() - df_work[gr_col].min() + 1e-9), 0, 1)

                                    if has_rhob:
                                        pp.porosity(method='density', show_plot=False)
                                        pp.water_saturation(method='archie', show_plot=False)
                                        pp.flags(por_cutoff=0.12, vsh_cutoff=0.4, sw_cutoff=0.5, show_plot=False)
                                        pay_summary = pp.paySummary(name=well_name if well_name else 'Well_X')
                                        st.success("✅ Full Petrophysical Evaluation Completed via Petrolib!")
                                        st.markdown("##### 📊 Pay Summary Results")
                                        st.dataframe(pay_summary, use_container_width=True)
                                    else:
                                        st.success("✅ Vshale & Log Evaluation Completed! (Upload Density log for full Net Pay summary)")
                                except Exception:
                                    # حساب احتياطي مباشر إذا رفض Quanti نطاق العمق في ملف LAS
                                    gr_min, gr_max = df_work[gr_col].quantile(0.05), df_work[gr_col].quantile(0.95)
                                    igr = np.clip((df_work[gr_col] - gr_min) / (gr_max - gr_min + 1e-9), 0, 1)
                                    df_work['VSH'] = 0.33 * (2**(2 * igr) - 1)
                                    st.success("✅ Vshale (Larionov) & Log Evaluation Completed!")

                                # عرض ملخص سريع للأعماق و Vshale
                                m1, m2, m3 = st.columns(3)
                                m1.markdown(metric_card("Top Depth", f"{ztop:,.1f}", "", "#58a6ff"), unsafe_allow_html=True)
                                m2.markdown(metric_card("Bottom Depth", f"{zbot:,.1f}", "", "#58a6ff"), unsafe_allow_html=True)
                                m3.markdown(metric_card("Avg Vshale", f"{df_work['VSH'].mean()*100:.1f}", "%", "#3fb950"), unsafe_allow_html=True)

                                # رسم المسارات التفاعلية (GR + Vshale + RT + RHOB/NPHI)
                                num_tracks = 4 if (has_rhob or has_nphi) else 3
                                titles = ["Gamma Ray (GR)", "Vshale (frac)", "Resistivity (RT)", "Density & Neutron"] if num_tracks == 4 else ["Gamma Ray (GR)", "Vshale (frac)", "Resistivity (RT)"]
                                
                                st.markdown("##### 📈 Interactive Well Log Plot")
                                fig_log = make_subplots(rows=1, cols=num_tracks, shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=titles)
                                
                                # Track 1: GR
                                fig_log.add_trace(go.Scatter(x=df_work[gr_col], y=df_work[depth_col], name="GR", line=dict(color="#3fb950", width=1.5)), row=1, col=1)
                                
                                # Track 2: Vshale
                                fig_log.add_trace(go.Scatter(x=df_work['VSH'], y=df_work[depth_col], name="Vshale", fill='tozerox', line=dict(color="#d29922", width=1.5)), row=1, col=2)
                                fig_log.update_xaxes(range=[0, 1], row=1, col=2)

                                # Track 3: RT
                                fig_log.add_trace(go.Scatter(x=df_work[rt_col], y=df_work[depth_col], name="RT", line=dict(color="#f85149", width=1.5)), row=1, col=3)
                                fig_log.update_xaxes(type="log", row=1, col=3)
                                
                                # Track 4: RHOB / NPHI
                                if num_tracks == 4:
                                    if has_rhob:
                                        fig_log.add_trace(go.Scatter(x=df_work[rhob_col], y=df_work[depth_col], name="RHOB", line=dict(color="#f85149", width=1.5)), row=1, col=4)
                                    if has_nphi:
                                        fig_log.add_trace(go.Scatter(x=df_work[nphi_col], y=df_work[depth_col], name="NPHI", line=dict(color="#58a6ff", width=1.5, dash='dash')), row=1, col=4)
                                    fig_log.update_xaxes(autorange="reversed", row=1, col=4)
                                
                                fig_log.update_yaxes(autorange="reversed", title_text="Depth")
                                fig_log.update_layout(height=800, template="plotly_dark", hovermode="y unified", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                
                                st.plotly_chart(fig_log, use_container_width=True)
                            
                        except Exception as e:
                            st.error(f"⚠️ Error during evaluation: {e}")
        else:
            st.info("👈 Please upload a Well Log file (.las/.csv/.xlsx) from the sidebar to start petrophysical analysis.")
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
            time_col = c1.selectbox("Time/Date Column", df.columns, index=time_idx, key="dca_time")
            rate_col = c2.selectbox("Oil Rate Column (STB/D)", df.columns, index=rate_idx, key="dca_rate")
            plot_type = c3.selectbox("Y-Axis Scale", ["Logarithmic", "Linear"], key="dca_scale")
            
            st.markdown("<br>", unsafe_allow_html=True)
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
                        
                        st.markdown("<br>", unsafe_allow_html=True)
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
                        fig.update_layout(title=f"Decline Curve Analysis - {report_tag}", yaxis_type=yaxis_type, xaxis_title="Producing Months", yaxis_title="Oil Rate (STB/D)", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#c9d1d9'), xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
                        st.plotly_chart(fig, use_container_width=True, theme="streamlit")
                    except RuntimeError:
                        st.error("⚠️ AI Failed to converge.")
                else:
                    st.warning("⚠️ Insufficient valid production data.")
        else:
            st.error("⚠️ Could not read data.")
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
        
    st.markdown("<br>", unsafe_allow_html=True)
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
    with c6:
        st.empty()
    
    st.markdown("<br>", unsafe_allow_html=True)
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
            
            st.markdown("<br>", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.markdown(metric_card("P90 (Proven)", f"{p90/1e6:.2f}", "MMSTB", "#d29922"), unsafe_allow_html=True)
            m2.markdown(metric_card("P50 (Probable)", f"{p50/1e6:.2f}", "MMSTB", "#3fb950"), unsafe_allow_html=True)
            m3.markdown(metric_card("P10 (Possible)", f"{p10/1e6:.2f}", "MMSTB", "#58a6ff"), unsafe_allow_html=True)
            
            fig2 = go.Figure(data=[go.Histogram(x=ooip_dist/1e6, nbinsx=50, marker_color='#3fb950', opacity=0.8)])
            fig2.update_layout(title=f"OOIP Probability Distribution - {report_tag}", xaxis_title="OOIP (MMSTB)", yaxis_title="Frequency", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#c9d1d9'), xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
            st.plotly_chart(fig2, use_container_width=True, theme="streamlit")
        else:
            st.error("⚠️ Ensure Min <= Most Likely <= Max for all input variables.")

# ================= TAB 3: PVT CALCULATOR =================
with tab3:
    st.markdown(f"#### 🧪 PVT Calculator [{report_tag}]")
    st.markdown("<p style='font-size: 14px; opacity: 0.8;'>Oil and gas properties against pressure, using Standing correlations. Change an input and every chart and table updates.</p>", unsafe_allow_html=True)
    
    col_input, col_output = st.columns([1, 3])
    
    with col_input:
        st.markdown("<h5 style='color: #007acc; font-weight: 700; margin-bottom: 5px;'>Reservoir</h5>", unsafe_allow_html=True)
        p_res = st.number_input("Reservoir pressure (psi)", value=4200.0, step=100.0)
        t_res = st.number_input("Reservoir temperature (°F)", value=250.0, step=10.0)
        
        st.markdown("<h5 style='color: #007acc; font-weight: 700; margin-top: 15px; margin-bottom: 5px;'>Oil</h5>", unsafe_allow_html=True)
        api = st.number_input("Oil gravity (°API)", value=32.0, step=1.0)
        rsi = st.number_input("Initial GOR, Rsi (scf/STB)", value=412.0, step=10.0)
        
        st.markdown("<h5 style='color: #007acc; font-weight: 700; margin-top: 15px; margin-bottom: 5px;'>Gas & Water</h5>", unsafe_allow_html=True)
        yg = st.number_input("Gas gravity (air = 1)", value=0.85, step=0.01)
        co2 = st.number_input("CO₂ (%)", value=2.0, step=0.1)
        n2 = st.number_input("N₂ (%)", value=1.0, step=0.1)
        h2s = st.number_input("H₂S (ppm)", value=8.0, step=1.0)
        water_cut = st.number_input("Water cut (%)", value=0.0, step=1.0)
    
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
        
        st.markdown("<div style='display: flex; flex-wrap: wrap; gap: 20px; margin-bottom: 20px;'>", unsafe_allow_html=True)
        t1, t2, t3, t4 = st.columns(4)
        t1.markdown(top_metric_pvt("Bubble point, Pb (psi)", f"{pb:,.0f}"), unsafe_allow_html=True)
        t2.markdown(top_metric_pvt("Bo at Pb (bbl/STB)", f"{bo_pb:.3f}"), unsafe_allow_html=True)
        t3.markdown(top_metric_pvt("Oil viscosity at Pb (cP)", f"{mu_ob:.4f}"), unsafe_allow_html=True)
        t4.markdown(top_metric_pvt("z at reservoir pressure", f"{abs(z_res):.4f}"), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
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
            
        st.markdown("<h4 style='color: #c9d1d9;'>Oil properties</h4>", unsafe_allow_html=True)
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
            
        st.markdown("<h4 style='color: #c9d1d9; margin-top: 10px;'>Gas properties</h4>", unsafe_allow_html=True)
        c_gas1, c_gas2 = st.columns(2)
        with c_gas1:
            fig_z = go.Figure()
            fig_z.add_trace(go.Scatter(x=p_arr, y=z_arr, mode='lines+markers', line=dict(color='#007acc', width=3), name='z'))
            fig_z.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text="Pb")
            st.plotly_chart(format_plot_pvt(fig_z, "Gas z-factor", ""), use_container_width=True, theme="streamlit")
        with c_gas2:
            fig_bg = go.Figure()
            fig_bg.add_trace(go.Scatter(x=p_arr, y=bg_arr, mode='lines+markers', line=dict(color='#005f9e', width=3), name='Bg'))
            fig_bg.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text="Pb")
            st.plotly_chart(format_plot_pvt(fig_bg, "Gas formation volume factor, Bg (rcf/scf)", ""), use_container_width=True, theme="streamlit")

        st.markdown("<h4 style='color: #c9d1d9; margin-top: 15px;'>Results table</h4>", unsafe_allow_html=True)
        df_results = pd.DataFrame({
            "Pressure (psi)": np.round(p_arr, 1),
            "z-factor": np.round(z_arr, 4),
            "Bg (rcf/scf)": np.round(bg_arr, 5),
            "Rs (scf/STB)": np.round(rs_arr, 0),
            "Bo (bbl/STB)": np.round(bo_arr, 3),
            "Oil visc. (cP)": np.round(mu_arr, 4)
        })
        df_results = df_results.sort_values(by="Pressure (psi)", ascending=False).reset_index(drop=True)
        
        csv_data = df_results.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download PVT CSV",
            data=csv_data,
            file_name=f"PVT_Export_{field_name}_{well_name}.csv" if field_name else "PVT_Export.csv",
            mime="text/csv",
            help="Download the PVT table for reservoir simulation"
        )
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
            fig3.update_layout(title=f"Relative Permeability Curves - {report_tag}", xaxis_title="Sw", yaxis_title="Kr", xaxis=dict(range=[0, 1], gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(range=[0, 1], gridcolor='rgba(128,128,128,0.2)'), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#c9d1d9'), height=450)
            st.plotly_chart(fig3, use_container_width=True, theme="streamlit")
            
        with col_data:
            swof_df = pd.DataFrame({"Sw": sw_array, "Krw": krw_array, "Krow": kro_array, "Pcow": pc_array})
            st.markdown("<p style='font-weight:bold; opacity: 0.8;'>ECLIPSE SWOF FORMAT</p>", unsafe_allow_html=True)
            
            swof_csv_data = swof_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download SWOF CSV",
                data=swof_csv_data,
                file_name=f"SWOF_RelPerm_{field_name}_{well_name}.csv" if field_name else "SWOF_RelPerm.csv",
                mime="text/csv",
                help="Download the SWOF table for reservoir simulation"
            )
            st.dataframe(swof_df.style.format("{:.4f}"), height=350, use_container_width=True)
    else:
        st.error("⚠️ Invalid saturations! (Swc + Sorw) must be less than 1.0.")

# ================= TAB 5: 11-TOOLKIT =================
with tab5:
    st.markdown(f"#### 🧮 Comprehensive Reservoir Engineering Toolkit [{report_tag}]")
    
    with st.expander("1️⃣ Two-Phase IPR (Vogel's Equation)"):
        v1, v2, v3, v4 = st.columns(4)
        pr_v = v1.number_input("Reservoir Pres (Pr)", value=3000.0, key='v_pr')
        pb_v = v2.number_input("Bubble Point (Pb)", value=3000.0, key='v_pb')
        q_test = v3.number_input("Test Rate (STB/D)", value=1000.0, key='v_q')
        pwf_test = v4.number_input("Test Pwf (psi)", value=2000.0, key='v_pwf')
        if st.button("Generate IPR Curve", key='btn_vogel'):
            if pwf_test < pr_v:
                qmax = q_test / (1 - 0.2*(pwf_test/pr_v) - 0.8*(pwf_test/pr_v)**2)
                pwf_arr = np.linspace(0, pr_v, 20)
                q_arr = qmax * (1 - 0.2*(pwf_arr/pr_v) - 0.8*(pwf_arr/pr_v)**2)
                fig_ipr = go.Figure()
                fig_ipr.add_trace(go.Scatter(x=q_arr, y=pwf_arr, mode='lines', name='Vogel IPR', line=dict(color='#3fb950', width=4)))
                fig_ipr.add_trace(go.Scatter(x=[q_test], y=[pwf_test], mode='markers', name='Test Point', marker=dict(color='#f85149', size=12)))
                fig_ipr.update_layout(title=f"AOF (Qmax): {qmax:.0f} STB/D | {report_tag}", xaxis_title="Rate (STB/D)", yaxis_title="Pwf (psi)", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#c9d1d9'), xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
                st.plotly_chart(fig_ipr, use_container_width=True, theme="streamlit")

    with st.expander("2️⃣ Horizontal Well Productivity (Joshi's Equation)"):
        j1, j2, j3, j4 = st.columns(4)
        kh_j = j1.number_input("Horizontal Perm (md)", value=50.0, key='j_kh')
        kv_j = j2.number_input("Vertical Perm (md)", value=5.0, key='j_kv')
        h_j = j3.number_input("Reservoir Height (ft)", value=40.0, key='j_h')
        L_j = j4.number_input("Horizontal Length (ft)", value=2000.0, key='j_l')
        j5, j6, j7, j8 = st.columns(4)
        re_j = j5.number_input("Drainage Radius (ft)", value=1500.0, key='j_re')
        rw_j = j6.number_input("Wellbore Radius (ft)", value=0.328, key='j_rw')
        mu_j = j7.number_input("Viscosity (cp)", value=1.2, key='j_mu')
        dP_j = j8.number_input("Drawdown dP (psi)", value=500.0, key='j_dp')
        
        if st.button("Calculate Flow Rates", key='btn_joshi'):
            beta = np.sqrt(kh_j / kv_j)
            a_j = (L_j / 2) * (0.5 + np.sqrt(0.25 + (2 * re_j / L_j)**2))
            denom_h = np.log((a_j + np.sqrt(a_j**2 - (L_j/2)**2)) / (L_j/2)) + (beta * h_j / L_j) * np.log(beta * h_j / (2 * rw_j))
            Qh = (7.08e-3 * kh_j * h_j * dP_j) / (mu_j * 1.15 * denom_h)
            Qv = (7.08e-3 * kh_j * h_j * dP_j) / (mu_j * 1.15 * np.log(re_j / rw_j))
            
            st.markdown("<br>", unsafe_allow_html=True)
            r1, r2, r3 = st.columns(3)
            r1.markdown(metric_card("Horizontal Rate", f"{Qh:.0f}", "STB/D", "#58a6ff"), unsafe_allow_html=True)
            r2.markdown(metric_card("Vertical Rate", f"{Qv:.0f}", "STB/D", "#8b949e"), unsafe_allow_html=True)
            r3.markdown(metric_card("Productivity Multiplier", f"{Qh/Qv:.1f}x", "", "#3fb950"), unsafe_allow_html=True)

    with st.expander("3️⃣ Nodal Analysis (IPR vs VLP Intersection)"):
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
            fig_nodal.update_layout(title=f"Nodal Analysis - {report_tag}", xaxis_title="Rate (STB/D)", yaxis_title="Pressure (psi)", yaxis_range=[0, pr_n+500], paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#c9d1d9'), xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
            st.plotly_chart(fig_nodal, use_container_width=True, theme="streamlit")

    with st.expander("4️⃣ Water Coning Critical Rate (Schols)"):
        w1, w2, w3, w4 = st.columns(4)
        kh_w = w1.number_input("Permeability (md)", value=50.0, key='c_kh')
        h_w = w2.number_input("Oil Thickness (ft)", value=50.0, key='c_h')
        hp_w = w3.number_input("Perf Interval (ft)", value=20.0, key='c_hp')
        sg_w = w4.number_input("Density Diff g/cc", value=0.25, key='c_sg')
        if st.button("Calculate Critical Rate", key='btn_cone'):
            Qc = (0.00708 * kh_w * (sg_w * 0.433) * (h_w**2 - hp_w**2)) / (1.2 * 1.15 * np.log(1000.0 / 0.328))
            st.error(f"🚨 **Critical Oil Rate (Qc) for {report_tag}:** {Qc:.0f} STB/D")

    with st.expander("5️⃣ Gas Material Balance (P/Z Plot)"):
        pz_df = pd.DataFrame({"Pressure (psi)": [4000, 3500, 3000], "Z-factor": [0.85, 0.82, 0.80], "Gp (BSCF)": [0, 15, 32]})
        edited_pz = st.data_editor(pz_df, num_rows="dynamic", key='pz_data')
        if st.button("Calculate OGIP", key='btn_pz'):
            try:
                p_arr, z_arr, gp_arr = edited_pz["Pressure (psi)"].values, edited_pz["Z-factor"].values, edited_pz["Gp (BSCF)"].values
                slope, intercept = np.polyfit(gp_arr, p_arr / z_arr, 1)
                ogip = -intercept / slope
                
                fig_pz = go.Figure()
                fig_pz.add_trace(go.Scatter(x=gp_arr, y=p_arr/z_arr, mode='markers', name='Data', marker=dict(size=12, color='#f85149')))
                fig_pz.add_trace(go.Scatter(x=np.linspace(0, ogip, 20), y=slope * np.linspace(0, ogip, 20) + intercept, mode='lines', name='Trend', line=dict(dash='dash', color='#58a6ff')))
                fig_pz.update_layout(title=f"Estimated OGIP: {ogip:.1f} BSCF | {report_tag}", xaxis_title="Gp (BSCF)", yaxis_title="P/Z (psi)", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#c9d1d9'), xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
                st.plotly_chart(fig_pz, use_container_width=True, theme="streamlit")
            except:
                st.error("Invalid data.")

    with st.expander("6️⃣ Horner Well Test Analysis (Build-up)"):
        h1, h2, h3, h4 = st.columns(4)
        q_h = h1.number_input("Rate (STB/D)", value=500.0, key='h_q')
        bo_h = h2.number_input("Bo", value=1.2, key='h_bo')
        mu_h = h3.number_input("Viscosity (cp)", value=1.5, key='h_mu')
        h_h = h4.number_input("Net Pay (ft)", value=40.0, key='h_h')
        s1, s2 = st.columns(2)
        slope = s1.number_input("Horner Slope m (psi/cycle)", value=50.0, key='h_m')
        p1hr = s2.number_input("P at 1 hr (psi)", value=2500.0, key='h_p1')
        if st.button("Calculate Permeability", key='btn_horner'):
            k_val = (162.6 * q_h * bo_h * mu_h) / (abs(slope) * h_h)
            st.success(f"**Calculated Permeability (k) for {report_tag}:** {k_val:.1f} md")

    with st.expander("7️⃣ Fractional Flow Curve (Waterflood)"):
        f1, f2 = st.columns(2)
        mu_oil = f1.number_input("Oil Viscosity (cp)", value=2.5, key='f_muo')
        mu_wat = f2.number_input("Water Viscosity (cp)", value=0.8, key='f_muw')
        if st.button("Plot Fractional Flow", key='btn_fw'):
            sw_f = np.linspace(0.2, 0.8, 50)
            krw_f = 0.3 * ((sw_f - 0.2) / 0.6)**2
            kro_f = 0.8 * ((0.8 - sw_f) / 0.6)**2
            fw = 1 / (1 + (kro_f * mu_wat) / (krw_f * mu_oil + 1e-9))
            fig_fw = go.Figure()
            fig_fw.add_trace(go.Scatter(x=sw_f, y=fw, mode='lines', name='Fractional Flow', line=dict(color='#58a6ff', width=4)))
            fig_fw.update_layout(title=f"Water Fractional Flow - {report_tag}", xaxis_title="Sw", yaxis_title="Water Cut (fw)", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#c9d1d9'), xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
            st.plotly_chart(fig_fw, use_container_width=True, theme="streamlit")

    with st.expander("8️⃣ Darcy's Radial Flow (Inflow Performance)"):
        d1, d2, d3, d4 = st.columns(4)
        k_d = d1.number_input("Permeability (md)", value=50.0, key='d_k')
        h_d = d2.number_input("Net Pay (ft)", value=30.0, key='d_h')
        pr_d = d3.number_input("Reservoir Pres (psi)", value=2500.0, key='d_pr')
        pwf_d = d4.number_input("Bottomhole Pres (psi)", value=1500.0, key='d_pwf')
        d5, d6, d7, d8 = st.columns(4)
        mu_d = d5.number_input("Viscosity (cp)", value=1.2, key='d_mu')
        bo_d = d6.number_input("Bo (rb/stb)", value=1.15, key='d_bo')
        re_d = d7.number_input("Drainage Radius (ft)", value=1490.0, key='d_re')
        skin_d = d8.number_input("Skin Factor", value=2.0, key='d_skin')
        if st.button("Calculate Flow Rate", key='btn_darcy'):
            q_darcy = (7.08e-3 * k_d * h_d * (pr_d - pwf_d)) / (mu_d * bo_d * (np.log(re_d/0.328) - 0.75 + skin_d))
            st.success(f"**Theoretical Rate (Q) for {report_tag}:** {q_darcy:.1f} STB/D")

    with st.expander("9️⃣ Productivity Index (PI) & AOF"):
        pi1, pi2, pi3 = st.columns(3)
        q_pi = pi1.number_input("Test Rate (STB/D)", value=1200.0, key='pi_q')
        pr_pi = pi2.number_input("Res. Pressure (psi)", value=2800.0, key='pi_pr')
        pwf_pi = pi3.number_input("FBHP (psi)", value=1800.0, key='pi_pwf')
        if st.button("Calculate PI", key='btn_pi'):
            if pr_pi > pwf_pi:
                j_pi = q_pi / (pr_pi - pwf_pi)
                st.info(f"**PI:** {j_pi:.2f} STB/D/psi &nbsp;&nbsp;|&nbsp;&nbsp; **AOF:** {j_pi * pr_pi:.0f} STB/D")

    with st.expander("🔟 Gas Initially In Place (GIIP) - Volumetric"):
        g1, g2, g3, g4, g5 = st.columns(5)
        a_g = g1.number_input("Area (Acres)", value=640.0, key='g_a')
        h_g = g2.number_input("Thickness (ft)", value=50.0, key='g_h')
        p_g = g3.number_input("Porosity (%)", value=15.0, key='g_p')
        sw_g = g4.number_input("Sw (%)", value=20.0, key='g_sw')
        bgi_g = g5.number_input("Bgi (rcf/scf)", value=0.005, key='g_bgi')
        if st.button("Calculate GIIP", key='btn_giip'):
            giip = 43560 * a_g * h_g * (p_g/100) * (1 - sw_g/100) / bgi_g
            st.success(f"**Calculated GIIP for {report_tag}:** {giip / 1e9:.2f} BSCF")

    with st.expander("1️⃣1️⃣ Oil Gravity Converter (API ↔ Specific Gravity)"):
        a1, a2 = st.columns(2)
        api_conv = a1.number_input("Oil API Gravity", value=35.0, key='api_val')
        sg_conv = 141.5 / (131.5 + api_conv)
        a2.info(f"**Specific Gravity (SG):** {sg_conv:.3f} &nbsp;&nbsp;|&nbsp;&nbsp; **Density:** {sg_conv * 62.4:.1f} lb/ft³")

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
