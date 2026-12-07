import base64

import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import curve_fit
from plotly.subplots import make_subplots
import plotly.graph_objects as go

from i18n import LANGUAGES, is_rtl, t
from ui_theme import (
    APP_ROOT,
    configure_plot_theme,
    doc_kwargs,
    empty_state,
    html_block,
    load_theme,
    metric_card,
    plotly_chart,
    render_footer,
    render_help_hint,
    render_hero,
    render_sidebar_brand,
    section_header,
    set_document_state,
    subsection_title,
    input_group,
    top_metric_pvt,
)

# محاولة استيراد مكتبات البتروفيزياء
try:
    from petrolib.workflow import Quanti
    import lasio
    PETROLIB_AVAILABLE = True
except ImportError:
    PETROLIB_AVAILABLE = False

# ================= 1. PAGE CONFIG & ADVANCED UI/UX =================
st.set_page_config(
    page_title="Sirte Reservoir Atlas",
    page_icon=str(APP_ROOT / "logo.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)

if "sr_lang" not in st.session_state:
    st.session_state.sr_lang = "en"
if "sr_theme" not in st.session_state:
    st.session_state.sr_theme = "dark"

lang = st.session_state.sr_lang
theme = st.session_state.sr_theme
rtl = is_rtl(lang)

load_theme(theme)
configure_plot_theme(theme)
set_document_state(lang, theme)


def tr(key: str) -> str:
    """Short alias for the bilingual label lookup."""
    return t(key, lang)


def chart_label(en: str, ar: str) -> str:
    """Return an axis, legend or title label for the active language."""
    return ar if lang == "ar" else en


def get_base64_image(image_path):
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except Exception:
        return ""


logo_b64 = get_base64_image(APP_ROOT / "logo.png")


def format_plot_pvt(fig, title, y_title):
    fig.update_layout(
        title=title,
        xaxis_title=chart_label("Pressure · psi", "الضغط · psi"),
        yaxis_title=y_title,
        height=320,
        margin=dict(l=54, r=22, t=64, b=46),
        showlegend=False,
    )
    return fig


def arps_equation(t, qi, b, di):
    b = max(b, 0.001)
    return qi / ((1 + b * di * t)**(1/b))

# ================= 2. SMART DATA READERS =================
def smart_read_ofm(uploaded_file):
    try:
        uploaded_file.seek(0)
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
        uploaded_file.seek(0)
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
        subplot_titles=(chart_label("Oil Rate (Normalized)", "معدل النفط (مطبَّع)"), chart_label("Water Cut & WOR", "نسبة الماء ونسبة WOR"), chart_label("Gas Oil Ratio (GOR)", "نسبة الغاز إلى النفط (GOR)"), chart_label("Cumulative Oil (Np)", "النفط التراكمي (Np)")),
        vertical_spacing=0.15, horizontal_spacing=0.1,
        specs=[[{"secondary_y": False}, {"secondary_y": True}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    fig.add_trace(go.Scatter(x=p.index, y=p['q_o'], mode='markers', name=chart_label('Daily Oil', 'النفط اليومي'), marker=dict(color='gray', size=4, opacity=0.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['q_o'], mode='lines', name=chart_label('Oil Trend (30d)', 'اتجاه النفط (30 يومًا)'), line=dict(color='#3DCD6F', width=2)), row=1, col=1)
    fig.update_yaxes(type="log", title_text=chart_label("Oil Rate (STB/D)", "معدل النفط (bbl/d)"), row=1, col=1)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['WC']*100, mode='markers', name=chart_label('Daily WC', 'نسبة الماء اليومية'), marker=dict(color='gray', size=4, opacity=0.5)), row=1, col=2, secondary_y=False)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['WC']*100, mode='lines', name=chart_label('WC Trend (30d)', 'اتجاه نسبة الماء (30 يومًا)'), line=dict(color='#60a5fa', width=2)), row=1, col=2, secondary_y=False)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['WOR'], mode='lines', name=chart_label('WOR Trend', 'اتجاه WOR'), line=dict(color='#FF2FB0', width=1.5, dash='dash')), row=1, col=2, secondary_y=True)
    fig.update_yaxes(title_text=chart_label("Water Cut (%)", "نسبة الماء (%)"), range=[0, 105], row=1, col=2, secondary_y=False)
    fig.update_yaxes(type="log", title_text=chart_label("WOR (bbl/STB)", "نسبة الماء إلى النفط (bbl/STB)"), range=[-2, 2], row=1, col=2, secondary_y=True)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['GOR'], mode='markers', name=chart_label('Daily GOR', 'نسبة الغاز إلى النفط اليومية'), marker=dict(color='gray', size=4, opacity=0.5)), row=2, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['GOR'], mode='lines', name=chart_label('GOR Trend (30d)', 'اتجاه GOR (30 يومًا)'), line=dict(color='#FFA500', width=2)), row=2, col=1)
    outliers = p[p['out_GOR']]
    fig.add_trace(go.Scatter(x=outliers.index, y=outliers['GOR'], mode='markers', name=chart_label('GOR Outliers', 'قيم GOR الشاذة'), marker=dict(color='#fb7185', symbol='x', size=6)), row=2, col=1)
    fig.update_yaxes(title_text=chart_label("GOR (scf/STB)", "نسبة الغاز إلى النفط (scf/STB)"), row=2, col=1)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['Np'], mode='lines', name=chart_label('Cumulative Oil', 'النفط التراكمي'), line=dict(color='#6d9cff', width=2), fill='tozeroy'), row=2, col=2)
    fig.update_yaxes(title_text=chart_label("Np (STB)", "الإنتاج التراكمي (STB)"), row=2, col=2)
    
    fig.update_layout(height=700, template='sirte', hovermode='x unified', title_text=chart_label("Performance Diagnostics", "تشخيص أداء الإنتاج"), showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig

# ================= 4. HEADER & SIDEBAR =================
render_sidebar_brand(logo_b64, lang)

with st.sidebar.container():
    html_block('<div class="sr-controls"><div class="sr-controls-title"><span>'
                + tr("ui.language") + ' · ' + tr("ui.theme") + '</span><i></i></div></div>')
    ctrl_lang, ctrl_theme = st.columns(2)
    lang_key = ctrl_lang.radio(
        tr("ui.language"), list(LANGUAGES.keys()),
        format_func=lambda code: LANGUAGES[code],
        index=list(LANGUAGES).index(lang),
        horizontal=True, key="ctrl_lang", **doc_kwargs(t("help.language", lang)),
    )
    theme_key = ctrl_theme.radio(
        tr("ui.theme"), ["dark", "light"],
        format_func=lambda mode: tr("ui.theme_dark") if mode == "dark" else tr("ui.theme_light"),
        index=0 if theme == "dark" else 1,
        horizontal=True, key="ctrl_theme", **doc_kwargs(t("help.theme", lang)),
    )
    help_on = st.sidebar.toggle(
        tr("ui.help_on"), value=st.session_state.get("sr_help", True),
        key="ctrl_help", **doc_kwargs(t("help.help_toggle", lang)),
    )

if lang_key != lang or theme_key != theme or help_on != st.session_state.get("sr_help", True):
    st.session_state.sr_lang = lang_key
    st.session_state.sr_theme = theme_key
    st.session_state.sr_help = help_on
    st.rerun()

with st.sidebar.expander(tr("side.project"), expanded=True):
    field_name = st.text_input(tr("side.field_name"), value="", placeholder=tr("side.field_ph"))
    well_name = st.text_input(tr("side.well_name"), value="", placeholder=tr("side.well_ph"))
    
    report_tag = (
        f"{tr('app.field')}: {field_name} · {tr('app.well')}: {well_name}"
        if field_name and well_name
        else f"{field_name}{well_name}"
        if field_name or well_name
        else tr("app.project_data")
    )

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
    
with st.sidebar.expander(tr("side.data"), expanded=True):
    html_block(f"<div class=\"sr-sidebar-section-label\">{tr('side.production_group')}</div>")
    st.download_button(
        label=tr("side.production_template"), data=get_template_csv(),
        file_name="Production_Template.csv", mime="text/csv",
        **doc_kwargs(t("help.upload_production", lang)),
    )
    prod_file = st.file_uploader(
        tr("side.upload_production"), type=['csv', 'xlsx'], key="prod_upload",
        **doc_kwargs(t("help.upload_production", lang)),
    )
    
    html_block("<div class=\"sr-sidebar-divider\"></div>")
    html_block(f"<div class=\"sr-sidebar-section-label\">{tr('side.log_group')}</div>")
    st.download_button(
        label=tr("side.log_template"), data=get_log_template_csv(),
        file_name="WellLog_Template.csv", mime="text/csv",
        **doc_kwargs(t("help.upload_log", lang)),
    )
    log_file = st.file_uploader(
        tr("side.upload_log"), type=['las', 'csv', 'xlsx'], key="log_upload",
        **doc_kwargs(t("help.upload_log", lang)),
    )

with st.sidebar.expander(tr("side.economics"), expanded=False):
    oil_price = st.number_input(tr("side.oil_price"), value=65.0, **doc_kwargs(t("help.economics", lang)))
    opex_monthly = st.number_input(tr("side.opex"), value=15000.0, **doc_kwargs(t("help.economics", lang)))
    economic_limit = (opex_monthly / oil_price) / 30.4 if oil_price > 0 else 0
    html_block(
        f"<div class=\"sr-cutoff\"><span>{tr('side.economic_limit')}</span>"
        f"<strong>{economic_limit:.1f}</strong><small>STB/D</small></div>",
    )

st.sidebar.html(
    f"<div class=\"sr-sidebar-foot\">Sirte Oil Company<br>{tr('side.footer_dept')}</div>",
)

# TABS CONFIGURATION (7 TABS)
render_hero(logo_b64, report_tag, lang)
if st.session_state.get("sr_help", True):
    render_help_hint(lang)

tab_qc, tab_petro, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "01  " + tr("ws.qc"),
    "02  " + tr("ws.petro"),
    "03  " + tr("ws.dca"),
    "04  " + tr("ws.mc"),
    "05  " + tr("ws.pvt"),
    "06  " + tr("ws.relperm"),
    "07  " + tr("ws.toolkit"),
])

# ================= TAB QC =================
with tab_qc:
    section_header(
        "01", tr("qc.eyebrow"),
        tr("qc.title"),
        tr("qc.desc"),
        report_tag, lang,
    )
    if prod_file:
        df_qc = smart_read_ofm(prod_file)
        if df_qc is not None and not df_qc.empty:
            subsection_title(tr("qc.sub_mapping"))
            
            cols = ["None"] + list(df_qc.columns)
            t_idx, h_idx, o_idx, w_idx, g_idx = 0, 0, 0, 0, 0
            
            for i, col in enumerate(df_qc.columns, start=1):
                c_str = str(col).lower()
                if t_idx == 0 and any(x in c_str for x in ['date', 'time', 'month', 'year']): t_idx = i
                elif h_idx == 0 and any(x in c_str for x in ['hour', 'hrs', 'on_stream', 'uptime', 'days']): h_idx = i
                elif o_idx == 0 and any(x in c_str for x in ['oil', 'qo', 'bbl', 'stb']): o_idx = i
                elif w_idx == 0 and any(x in c_str for x in ['water', 'qw', 'wat']): w_idx = i
                elif g_idx == 0 and any(x in c_str for x in ['gas', 'qg', 'mcf']): g_idx = i

            c1, c2, c3 = st.columns(3, gap="medium")
            date_col = c1.selectbox(tr("qc.col_date"), cols, index=t_idx, key="qc_date",
                                    **doc_kwargs(t("help.qc_date", lang)))
            hrs_col = c2.selectbox(tr("qc.col_hrs"), cols, index=h_idx, key="qc_hrs",
                                   **doc_kwargs(t("help.qc_hours", lang)))
            oil_col = c3.selectbox(tr("qc.col_oil"), cols, index=o_idx, key="qc_oil",
                                   **doc_kwargs(t("help.qc_oil", lang)))
            c4, c5, c6 = st.columns(3, gap="medium")
            water_col = c4.selectbox(tr("qc.col_water"), cols, index=w_idx, key="qc_wat",
                                     **doc_kwargs(t("help.qc_water", lang)))
            gas_col = c5.selectbox(tr("qc.col_gas"), cols, index=g_idx, key="qc_gas",
                                   **doc_kwargs(t("help.qc_gas", lang)))
            action_col = c6
            with action_col:
                html_block("<div class='sr-button-slot'></div>")
                run_qc = st.button(tr("qc.run"), key="run_qc", type="primary",
                                   **doc_kwargs(t("help.qc_run", lang)))
            
            if run_qc:
                mapped_vars = [col for col in [hrs_col, oil_col, water_col, gas_col] if col != "None"]
                if date_col == "None" or oil_col == "None":
                    st.error(tr("qc.err_mandatory"))
                elif date_col in mapped_vars:
                    st.error(f"{tr('qc.err_conflict')} ({date_col})")
                elif len(mapped_vars) != len(set(mapped_vars)):
                    st.error(tr("qc.err_duplicate"))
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
                        m1.html(metric_card(tr("qc.kpi_calendar"), f"{qc_audit['Total Calendar Days']:,}", "", "#8b949e"))
                        m2.html(metric_card(tr("qc.kpi_shutin"), f"{qc_audit['Shut-in Days']:,}", "", "#fb7185"))
                        m3.html(metric_card(tr("qc.kpi_errors"), f"{qc_audit['Negative Volumes'] + qc_audit['Partial Days (< 2 hrs)']:,}", "", "#fbbf24"))
                        m4.html(metric_card(tr("qc.kpi_valid"), f"{qc_audit['Valid Producing Days']:,}", "", "#34d399"))
                        
                        if not df_valid.empty:
                            p_data, sm_data = calculate_surveillance_metrics(df_valid, hrs_col, oil_col, water_col, gas_col)
                            fig_dashboard = create_surveillance_dashboard(p_data, sm_data)
                            plotly_chart(fig_dashboard)
                        else:
                            st.error(tr("qc.err_empty"))
                    except Exception as e:
                        st.error(f"{e}")
    else:
        empty_state(
            "database", tr("qc.empty_kicker"),
            tr("qc.empty_title"),
            tr("qc.empty_body"),
            (tr("qc.step1"), tr("qc.step2"), tr("qc.step3")),
        )

# ================= TAB PETROPHYSICS =================
with tab_petro:
    section_header(
        "02", tr("petro.eyebrow"),
        tr("petro.title"),
        tr("petro.desc"),
        report_tag, lang,
    )
    if not PETROLIB_AVAILABLE:
        st.error(tr("petro.err_requirements"))
    else:
        if log_file:
            # قراءة الملف مع الاحتفاظ بمعلومات الـ LAS Header إن وجدت
            las_header_info = {}
            try:
                if log_file.name.lower().endswith('.las'):
                    log_file.seek(0)
                    raw_las = lasio.read(log_file.read().decode('utf-8', errors='replace'))
                    df_log = raw_las.df().reset_index()
                    for item in raw_las.well:
                        las_header_info[item.mnemonic] = f"{item.value} ({item.descr})"
                else:
                    log_file.seek(0)
                    df_log = read_log_data(log_file)
            except Exception as e:
                st.error(f"Error reading log file: {e}")
                df_log = None

            if df_log is not None and not df_log.empty:
                # 1. عرض معلومات رأس البئر (LAS Header) في قائمة قابلة للطي
                if las_header_info:
                    with st.expander(tr("petro.header_expander"), expanded=False):
                        h_cols = st.columns(3)
                        items = list(las_header_info.items())
                        for idx, (k, v) in enumerate(items[:9]):
                            h_cols[idx % 3].markdown(f"**{k}:** `{v}`")

                # 2. ربط المنحنيات (Curve Mapping)
                subsection_title(tr("petro.sub_mapping"))
                cols_log = ["None"] + list(df_log.columns)
                
                d_idx, gr_idx, rt_idx, rhob_idx, nphi_idx, dt_idx = 0, 0, 0, 0, 0, 0
                for i, col in enumerate(df_log.columns, start=1):
                    c = str(col).lower()
                    if d_idx == 0 and any(x in c for x in ['dept', 'depth', 'md', 'tvd']): d_idx = i
                    elif gr_idx == 0 and any(x in c for x in ['gr', 'gamma', 'sgr', 'cgr']): gr_idx = i
                    elif rt_idx == 0 and any(x in c for x in ['rt', 'res', 'lld', 'ild', 'rd', 'atr', 'deep']): rt_idx = i
                    elif rhob_idx == 0 and any(x in c for x in ['rhob', 'rhoz', 'den', 'zden', 'bden']): rhob_idx = i
                    elif nphi_idx == 0 and any(x in c for x in ['nphi', 'tnph', 'neu', 'cnc', 'npor', 'cnl']): nphi_idx = i
                    elif dt_idx == 0 and any(x in c for x in ['dt', 'ac', 'sonic', 'dtc']): dt_idx = i

                c1, c2, c3, c4, c5, c6 = st.columns(6, gap="medium")
                depth_col = c1.selectbox(tr("petro.col_depth"), cols_log, index=d_idx, key="p_dept",
                                         label_visibility="visible", **doc_kwargs(t("help.petro_depth", lang)))
                gr_col = c2.selectbox(tr("petro.col_gr"), cols_log, index=gr_idx, key="p_gr",
                                      **doc_kwargs(t("help.petro_gr", lang)))
                rt_col = c3.selectbox(tr("petro.col_rt"), cols_log, index=rt_idx, key="p_rt",
                                      **doc_kwargs(t("help.petro_rt", lang)))
                rhob_col = c4.selectbox(tr("petro.col_rhob"), cols_log, index=rhob_idx, key="p_rhob",
                                        **doc_kwargs(t("help.petro_rhob", lang)))
                nphi_col = c5.selectbox(tr("petro.col_nphi"), cols_log, index=nphi_idx, key="p_nphi",
                                        **doc_kwargs(t("help.petro_nphi", lang)))
                dt_col = c6.selectbox(tr("petro.col_dt"), cols_log, index=dt_idx, key="p_dt",
                                      **doc_kwargs(t("help.petro_dt", lang)))

                # 3. إعدادات التقييم البتروفيزيائي ونقاط القطع
                with st.expander(tr("petro.params_expander"), expanded=True):
                    p1, p2, p3, p4 = st.columns(4)
                    vsh_method = p1.selectbox(tr("petro.vsh_method"), ["Larionov (Tertiary)", "Larionov (Older Rocks)", "Linear", "Clavier", "Steiber"],
                                              **doc_kwargs(t("help.petro_params", lang)))
                    por_method = p2.selectbox(tr("petro.por_method"), ["Density", "Neutron-Density (RMS)", "Sonic (Wyllie)"],
                                              **doc_kwargs(t("help.petro_params", lang)))
                    rho_ma = p3.number_input(tr("petro.rho_ma"), value=2.65, step=0.01,
                                             **doc_kwargs(t("help.petro_rho_ma", lang)))
                    rho_fl = p4.number_input(tr("petro.rho_fl"), value=1.00, step=0.05,
                                             **doc_kwargs(t("help.petro_rho_fl", lang)))

                    a1, a2, a3, a4 = st.columns(4)
                    rw_val = a1.number_input(tr("petro.rw"), value=0.05, step=0.01, format="%.3f",
                                             **doc_kwargs(t("help.petro_rw", lang)))
                    archie_a = a2.number_input(tr("petro.archie_a"), value=1.0, step=0.1,
                                               **doc_kwargs(t("help.petro_archie", lang)))
                    archie_m = a3.number_input(tr("petro.archie_m"), value=2.0, step=0.1,
                                               **doc_kwargs(t("help.petro_archie", lang)))
                    archie_n = a4.number_input(tr("petro.archie_n"), value=2.0, step=0.1,
                                               **doc_kwargs(t("help.petro_archie", lang)))

                    cut1, cut2, cut3 = st.columns(3)
                    vsh_cut = cut1.slider(tr("petro.cut_vsh"), 0.10, 0.80, 0.40, 0.05,
                                          **doc_kwargs(t("help.petro_cutoffs", lang)))
                    por_cut = cut2.slider(tr("petro.cut_poro"), 0.03, 0.30, 0.10, 0.01,
                                          **doc_kwargs(t("help.petro_cutoffs", lang)))
                    sw_cut = cut3.slider(tr("petro.cut_sw"), 0.20, 0.90, 0.50, 0.05,
                                         **doc_kwargs(t("help.petro_cutoffs", lang)))

                # تقسيم العرض إلى تبويبات فرعية احترافية
                sub_eval, sub_xplot, sub_ml = st.tabs([
                    tr("petro.tab_eval"),
                    tr("petro.tab_xplot"),
                    tr("petro.tab_ml"),
                ])

                # تنظيف البيانات الأساسي
                df_work = df_log.copy()
                df_work.replace([-999.25, -999, -9999], np.nan, inplace=True)
                if depth_col != "None" and gr_col != "None" and rt_col != "None":
                    for col in [depth_col, gr_col, rt_col, rhob_col, nphi_col, dt_col]:
                        if col != "None" and col in df_work.columns:
                            df_work[col] = pd.to_numeric(df_work[col], errors='coerce')
                    df_work = df_work.dropna(subset=[depth_col, gr_col, rt_col]).sort_values(depth_col).reset_index(drop=True)

                    # اختيار نطاق العمق (Zone Interval)
                    min_d, max_d = float(df_work[depth_col].min()), float(df_work[depth_col].max())
                    z_range = st.slider(tr("petro.zone"), min_d, max_d, (min_d, max_d),
                                        **doc_kwargs(t("help.petro_zone", lang)))
                    df_zone = df_work[(df_work[depth_col] >= z_range[0]) & (df_work[depth_col] <= z_range[1])].copy()

                    # ---------------- SUB-TAB 1: EVALUATION & 5-TRACK LOG ----------------
                    with sub_eval:
                        if st.button(tr("petro.run"), type="primary",
                                    **doc_kwargs(t("help.petro_run", lang))):
                            if df_zone.empty:
                                st.error(tr("petro.err_zone"))
                            else:
                                # 1. حساب Vshale
                                gr_min, gr_max = df_zone[gr_col].quantile(0.05), df_zone[gr_col].quantile(0.95)
                                igr = np.clip((df_zone[gr_col] - gr_min) / (gr_max - gr_min + 1e-9), 0, 1)
                                if vsh_method == "Larionov (Tertiary)":
                                    df_zone['VSH'] = 0.083 * (2**(3.7 * igr) - 1)
                                elif vsh_method == "Larionov (Older Rocks)":
                                    df_zone['VSH'] = 0.33 * (2**(2 * igr) - 1)
                                elif vsh_method == "Clavier":
                                    df_zone['VSH'] = 1.7 - np.sqrt(3.38 - (igr + 0.7)**2)
                                elif vsh_method == "Steiber":
                                    df_zone['VSH'] = igr / (3 - 2 * igr)
                                else:
                                    df_zone['VSH'] = igr
                                df_zone['VSH'] = np.clip(df_zone['VSH'], 0, 1)

                                # 2. حساب Porosity (PHIT & PHIE)
                                has_rhob = rhob_col != "None" and df_zone[rhob_col].notna().sum() > 5
                                has_nphi = nphi_col != "None" and df_zone[nphi_col].notna().sum() > 5
                                has_dt = dt_col != "None" and df_zone[dt_col].notna().sum() > 5

                                if por_method == "Density" and has_rhob:
                                    df_zone['PHIT'] = np.clip((rho_ma - df_zone[rhob_col]) / (rho_ma - rho_fl), 0.001, 0.45)
                                elif por_method == "Neutron-Density (RMS)" and has_rhob and has_nphi:
                                    phid = np.clip((rho_ma - df_zone[rhob_col]) / (rho_ma - rho_fl), 0.001, 0.45)
                                    phin = np.clip(df_zone[nphi_col], 0.001, 0.45)
                                    df_zone['PHIT'] = np.sqrt((phid**2 + phin**2) / 2)
                                elif por_method == "Sonic (Wyllie)" and has_dt:
                                    df_zone['PHIT'] = np.clip((df_zone[dt_col] - 55.5) / (189.0 - 55.5), 0.001, 0.45)
                                elif has_rhob:
                                    df_zone['PHIT'] = np.clip((rho_ma - df_zone[rhob_col]) / (rho_ma - rho_fl), 0.001, 0.45)
                                else:
                                    # تقدير أولي في حال غياب مسجلات المسامية
                                    df_zone['PHIT'] = np.clip(0.22 * (1 - df_zone['VSH']), 0.01, 0.35)
                                    st.info(tr("petro.info_porosity"))

                                phish = 0.08
                                df_zone['PHIE'] = np.clip(df_zone['PHIT'] - (df_zone['VSH'] * phish), 0.001, 0.45)

                                # 3. حساب Water Saturation (Archie)
                                rt_clean = df_zone[rt_col].clip(lower=0.01)
                                sw_archie = ((archie_a * rw_val) / ((df_zone['PHIE']**archie_m) * rt_clean))**(1 / archie_n)
                                df_zone['SW'] = np.clip(sw_archie, 0.0, 1.0)

                                # 4. تحديد Net Pay & Net Reservoir Flags
                                df_zone['NET_RES'] = ((df_zone['VSH'] <= vsh_cut) & (df_zone['PHIE'] >= por_cut)).astype(int)
                                df_zone['NET_PAY'] = ((df_zone['NET_RES'] == 1) & (df_zone['SW'] <= sw_cut)).astype(int)

                                step = np.median(np.diff(df_zone[depth_col])) if len(df_zone) > 1 else 0.5
                                gross_thick = z_range[1] - z_range[0]
                                net_res_thick = df_zone['NET_RES'].sum() * step
                                net_pay_thick = df_zone['NET_PAY'].sum() * step
                                ntg = (net_pay_thick / gross_thick * 100) if gross_thick > 0 else 0

                                pay_df = df_zone[df_zone['NET_PAY'] == 1]
                                avg_por = pay_df['PHIE'].mean() * 100 if not pay_df.empty else 0
                                avg_sw = pay_df['SW'].mean() * 100 if not pay_df.empty else 0
                                avg_vsh = pay_df['VSH'].mean() * 100 if not pay_df.empty else 0

                                # عرض البطاقات الهندسية (Pay Summary Cards)
                                subsection_title(tr("petro.summary"))
                                m1, m2, m3, m4, m5, m6 = st.columns(6)
                                m1.html(metric_card(tr("petro.kpi_gross"), f"{gross_thick:.1f}", "ft/m", "#8b949e"))
                                m2.html(metric_card(tr("petro.kpi_netres"), f"{net_res_thick:.1f}", "ft/m", "#6d9cff"))
                                m3.html(metric_card(tr("petro.kpi_netpay"), f"{net_pay_thick:.1f}", "ft/m", "#34d399"))
                                m4.html(metric_card(tr("petro.kpi_ntg"), f"{ntg:.1f}", "%", "#fbbf24"))
                                m5.html(metric_card(tr("petro.kpi_poro"), f"{avg_por:.1f}", "%", "#34d399"))
                                m6.html(metric_card(tr("petro.kpi_sw"), f"{avg_sw:.1f}", "%", "#fb7185"))

                                # زر تصدير نتائج التقييم (CSV)
                                export_cols = [depth_col, gr_col, rt_col, 'VSH', 'PHIT', 'PHIE', 'SW', 'NET_RES', 'NET_PAY']
                                st.download_button(
                                    label=tr("petro.download"),
                                    data=df_zone[export_cols].to_csv(index=False).encode('utf-8'),
                                    file_name=f"Petrophysics_Eval_{well_name if well_name else 'Well'}.csv",
                                    mime="text/csv"
                                )

                                # رسم 5 مسارات متكاملة (5-Track Composite Plot)
                                subsection_title(tr("petro.track"))
                                fig_5 = make_subplots(
                                    rows=1, cols=5, shared_yaxes=True, horizontal_spacing=0.02,
                                    column_widths=[0.20, 0.18, 0.22, 0.22, 0.18],
                                    subplot_titles=(chart_label("GR", "أشعة غاما (GR)"), chart_label("Vshale", "حجم السجيل"), chart_label("Resistivity (RT)", "المقاومية (RT)"), chart_label("Porosity (PHIE)", "المسامية الفعالة (PHIE)"), chart_label("Sw & Net Pay", "تشبع الماء والصافي المنتج"))
                                )

                                # Track 1: GR
                                fig_5.add_trace(go.Scatter(x=df_zone[gr_col], y=df_zone[depth_col], name=chart_label("GR", "أشعة غاما (GR)"), line=dict(color="#34d399", width=1.5)), row=1, col=1)
                                fig_5.add_vline(x=gr_min, line_dash="dot", line_color="yellow", row=1, col=1)
                                fig_5.add_vline(x=gr_max, line_dash="dot", line_color="gray", row=1, col=1)

                                # Track 2: Vshale
                                fig_5.add_trace(go.Scatter(x=df_zone['VSH'], y=df_zone[depth_col], name=chart_label("Vshale", "حجم السجيل"), fill='tozerox', fillcolor='rgba(210, 153, 34, 0.3)', line=dict(color="#fbbf24", width=1.5)), row=1, col=2)
                                fig_5.add_vline(x=vsh_cut, line_dash="dash", line_color="#fb7185", row=1, col=2)
                                fig_5.update_xaxes(range=[0, 1], row=1, col=2)

                                # Track 3: Resistivity (Log)
                                fig_5.add_trace(go.Scatter(x=df_zone[rt_col], y=df_zone[depth_col], name=chart_label("RT", "المقاومية (RT)"), line=dict(color="#fb7185", width=1.5)), row=1, col=3)
                                fig_5.update_xaxes(type="log", row=1, col=3)

                                # Track 4: Porosity
                                fig_5.add_trace(go.Scatter(x=df_zone['PHIT'], y=df_zone[depth_col], name=chart_label("PHIT", "المسامية الكلية (PHIT)"), line=dict(color="#8b949e", width=1, dash='dot')), row=1, col=4)
                                fig_5.add_trace(go.Scatter(x=df_zone['PHIE'], y=df_zone[depth_col], name=chart_label("PHIE", "المسامية الفعالة (PHIE)"), fill='tozerox', fillcolor='rgba(88, 166, 255, 0.3)', line=dict(color="#6d9cff", width=1.5)), row=1, col=4)
                                fig_5.add_vline(x=por_cut, line_dash="dash", line_color="#fb7185", row=1, col=4)
                                fig_5.update_xaxes(range=[0.4, 0], row=1, col=4)

                                # Track 5: Sw & Net Pay Flag
                                fig_5.add_trace(go.Scatter(x=df_zone['SW'], y=df_zone[depth_col], name=chart_label("Sw", "تشبع الماء (Sw)"), fill='tozerox', fillcolor='rgba(79, 163, 255, 0.35)', line=dict(color="#60a5fa", width=1.5)), row=1, col=5)
                                fig_5.add_trace(go.Scatter(x=df_zone['NET_PAY'], y=df_zone[depth_col], name=chart_label("Net Pay Flag", "مؤشر الصافي المنتج"), fill='tozerox', fillcolor='rgba(63, 185, 80, 0.45)', line=dict(color="#34d399", width=0.5)), row=1, col=5)
                                fig_5.add_vline(x=sw_cut, line_dash="dash", line_color="#fb7185", row=1, col=5)
                                fig_5.update_xaxes(range=[1, 0], row=1, col=5)

                                fig_5.update_yaxes(autorange="reversed", title_text=chart_label("Depth", "العمق"))
                                fig_5.update_layout(height=850, template="sirte", hovermode="y unified", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', legend=dict(orientation="h", y=1.05))
                                plotly_chart(fig_5)

                    # ---------------- SUB-TAB 2: CROSSPLOTS ----------------
                    with sub_xplot:
                        subsection_title(tr("petro.xplot"))
                        xp1, xp2 = st.columns(2)
                        with xp1:
                            if rhob_col != "None" and nphi_col != "None":
                                fig_nd = go.Figure(data=go.Scatter(
                                    x=df_zone[nphi_col], y=df_zone[rhob_col], mode='markers',
                                    marker=dict(size=6, color=df_zone[gr_col], colorscale='Viridis', showscale=True, colorbar=dict(title=chart_label("GR", "أشعة غاما (GR)"))),
                                    text=df_zone[depth_col], hovertemplate="NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<br>Depth: %{text}"
                                ))
                                fig_nd.update_yaxes(autorange="reversed", title_text=chart_label("Bulk Density RHOB (g/cc)", "الكثافة الكلية RHOB (g/cc)"))
                                fig_nd.update_xaxes(title_text=chart_label("Neutron Porosity NPHI (v/v)", "مسامية النيوترون NPHI (v/v)"))
                                fig_nd.update_layout(title=chart_label("Neutron-Density Crossplot (Colored by GR)", "مخطط تقاطعي للنيوترون والكثافة (ملوّن بأشعة غاما)"), height=450, template="sirte", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                plotly_chart(fig_nd)
                            else:
                                st.info(tr("petro.info_xplot"))

                        with xp2:
                            # Pickett Plot (Log RT vs Log Porosity proxy or GR vs RT)
                            fig_gr_rt = go.Figure(data=go.Scatter(
                                x=df_zone[gr_col], y=df_zone[rt_col], mode='markers',
                                marker=dict(size=6, color=df_zone[depth_col], colorscale='Plasma', showscale=True, colorbar=dict(title=chart_label("Depth", "العمق"))),
                            ))
                            fig_gr_rt.update_yaxes(type="log", title_text=chart_label("Resistivity RT (ohm.m)", "المقاومية RT (ohm·m)"))
                            fig_gr_rt.update_xaxes(title_text=chart_label("Gamma Ray GR (API)", "أشعة غاما GR (API)"))
                            fig_gr_rt.update_layout(title=chart_label("GR vs Resistivity Diagnostic Plot", "مخطط تشخيصي لأشعة غاما مقابل المقاومية"), height=450, template="sirte", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                            plotly_chart(fig_gr_rt)

                    # ---------------- SUB-TAB 3: MACHINE LEARNING ----------------
                    with sub_ml:
                        subsection_title(tr("petro.ml"))
                        from sklearn.ensemble import RandomForestRegressor
                        from sklearn.cluster import KMeans
                        from sklearn.preprocessing import StandardScaler
                        from sklearn.metrics import r2_score

                        ml_col1, ml_col2 = st.columns(2)

                        # 1. التنبؤ بسجل مفقود أو تكميل الفجوات (Synthetic Log Prediction)
                        with ml_col1:
                            html_block(f"**{tr('petro.ml1')}**")
                            avail_curves = [c for c in [gr_col, rt_col, rhob_col, nphi_col, dt_col] if c != "None" and c in df_work.columns]
                            if len(avail_curves) >= 2:
                                target_curve = st.selectbox(
                                    tr("petro.ml_target"), avail_curves, index=len(avail_curves)-1,
                                    **doc_kwargs(t("help.petro_ml_target", lang)),
                                )
                                feature_curves = [c for c in avail_curves if c != target_curve]
                                
                                if st.button(tr("petro.ml_train"), **doc_kwargs(t("help.petro_ml_train", lang))):
                                    df_ml = df_work[[depth_col] + avail_curves].copy()
                                    train_df = df_ml.dropna(subset=avail_curves)
                                    
                                    if len(train_df) > 20:
                                        X_train = train_df[feature_curves]
                                        y_train = train_df[target_curve]
                                        
                                        rf = RandomForestRegressor(n_estimators=100, random_state=42)
                                        rf.fit(X_train, y_train)
                                        
                                        r2 = r2_score(y_train, rf.predict(X_train))
                                        valid_pred_rows = df_ml.dropna(subset=feature_curves).copy()
                                        valid_pred_rows['Predicted'] = rf.predict(valid_pred_rows[feature_curves])
                                        
                                        st.success(f"{tr('petro.ml_ok')} R² = **{r2:.3f}**")
                                        
                                        fig_ml = go.Figure()
                                        fig_ml.add_trace(go.Scatter(x=train_df[target_curve], y=train_df[depth_col], name=f"Actual {target_curve}", line=dict(color="#6d9cff", width=1.5)))
                                        fig_ml.add_trace(go.Scatter(x=valid_pred_rows['Predicted'], y=valid_pred_rows[depth_col], name=f"AI Predicted {target_curve}", line=dict(color="#fb7185", width=1.5, dash='dash')))
                                        fig_ml.update_yaxes(autorange="reversed", title_text=chart_label("Depth", "العمق"))
                                        fig_ml.update_layout(title=chart_label(f"AI Synthetic Log: {target_curve}", f"التسجيل الصناعي الذكي: {target_curve}"), height=500, template="sirte", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                        plotly_chart(fig_ml)
                                    else:
                                        st.warning(tr("petro.ml_rows"))
                            else:
                                st.info(tr("petro.ml_curves"))

                        # 2. التصنيف الآلي للسحنات (Electrofacies Clustering - KMeans)
                        with ml_col2:
                            st.html(f"**{tr('petro.ml2')}**")
                            n_facies = st.slider(tr("petro.facies_n"), 2, 6, 4,
                                                 **doc_kwargs(t("help.petro_facies_n", lang)))
                            if st.button(tr("petro.facies_run"), **doc_kwargs(t("help.petro_facies_run", lang))):
                                cluster_df = df_zone[[depth_col] + avail_curves].dropna().copy()
                                if len(cluster_df) > 10:
                                    scaler = StandardScaler()
                                    X_scaled = scaler.fit_transform(cluster_df[avail_curves])
                                    
                                    kmeans = KMeans(n_clusters=n_facies, random_state=42, n_init=10)
                                    cluster_df['Facies'] = kmeans.fit_predict(X_scaled) + 1
                                    
                                    st.success(tr("petro.facies_ok").format(n=f"{len(cluster_df):,}", k=n_facies))
                                    
                                    fig_fac = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.6, 0.4], subplot_titles=(chart_label("GR Response", "استجابة أشعة غاما"), chart_label("AI Electrofacies", "السحنات الكهربائية الذكية")))
                                    fig_fac.add_trace(go.Scatter(x=cluster_df[gr_col], y=cluster_df[depth_col], name=chart_label("GR", "أشعة غاما (GR)"), line=dict(color="#34d399")), row=1, col=1)
                                    fig_fac.add_trace(go.Bar(x=np.ones(len(cluster_df)), y=cluster_df[depth_col], orientation='h', marker=dict(color=cluster_df['Facies'], colorscale='Turbo'), name=chart_label("Facies", "السحنة")), row=1, col=2)
                                    fig_fac.update_yaxes(autorange="reversed", title_text=chart_label("Depth", "العمق"))
                                    fig_fac.update_layout(height=500, template="sirte", showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                    plotly_chart(fig_fac)
                                else:
                                    st.warning(tr("petro.facies_rows"))
                else:
                    st.warning(tr("petro.map_warn"))
        else:
            empty_state(
                "log", tr("petro.empty_kicker"),
                tr("petro.empty_title"),
                tr("petro.empty_body"),
                (tr("petro.step1"), tr("petro.step2"), tr("petro.step3")),
            )
# ================= TAB 1: AI-DCA =================
with tab1:
    section_header(
        "03", tr("dca.eyebrow"),
        tr("dca.title"),
        tr("dca.desc"),
        report_tag, lang,
    )
    if prod_file:
        df = smart_read_ofm(prod_file)
        if df is not None and not df.empty:
            time_idx, rate_idx = 0, min(1, len(df.columns)-1)
            for i, col in enumerate(df.columns):
                c_str = str(col).lower()
                if any(x in c_str for x in ['date', 'time', 'month', 'year']): time_idx = i
                if any(x in c_str for x in ['oil', 'rate', 'qo', 'stb', 'prod']): rate_idx = i

            c1, c2, c3 = st.columns(3)
            time_col = c1.selectbox(tr("dca.time_col"), df.columns, index=time_idx, key="dca_time",
                                    **doc_kwargs(t("help.dca_time", lang)))
            rate_col = c2.selectbox(tr("dca.rate_col"), df.columns, index=rate_idx, key="dca_rate",
                                    **doc_kwargs(t("help.dca_rate", lang)))
            plot_type = c3.selectbox(tr("dca.scale"), ["Logarithmic", "Linear"], key="dca_scale",
                                     **doc_kwargs(t("help.dca_scale", lang)))
            
            st.markdown("<br>")
            if st.button(tr("dca.run"), key="run_dca", type="primary",
                         **doc_kwargs(t("help.dca_run", lang))):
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
                        
                        html_block("<br>")
                        m1, m2, m3, m4 = st.columns(4)
                        m1.html(metric_card(tr("dca.kpi_qi"), f"{qi_opt:.0f}", "STB/D", "#6d9cff"))
                        m2.html(metric_card(tr("dca.kpi_b"), f"{b_opt:.2f}", "", "#34d399"))
                        m3.html(metric_card(tr("dca.kpi_di"), f"{di_opt:.3f}", tr("dca.per_month"), "#fbbf24"))
                        m4.html(metric_card(tr("dca.kpi_eur"), f"{eur_eco/1000:.1f}", "MSTB", "#fb7185"))
                        
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=t_valid, y=q_valid, mode='markers', name=chart_label('History', 'تاريخ الإنتاج'), marker=dict(color='#8b949e', size=6)))
                        fig.add_trace(go.Scatter(x=t_eco, y=q_eco, mode='lines', name=chart_label('AI Forecast', 'التوقع الذكي'), line=dict(color='#6d9cff', width=3)))
                        fig.add_hline(y=economic_limit, line_dash="dot", line_color="#fb7185", annotation_text=chart_label("Economic Limit", "الحد الاقتصادي"))
                        
                        yaxis_type = "log" if plot_type == "Logarithmic" else "linear"
                        fig.update_layout(title=chart_label(f"Decline Curve Analysis - {report_tag}", f"تحليل اضمحلال الإنتاج — {report_tag}"), yaxis_type=yaxis_type, xaxis_title=chart_label("Producing Months", "أشهر الإنتاج"), yaxis_title=chart_label("Oil Rate (STB/D)", "معدل النفط (bbl/d)"), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
                        plotly_chart(fig)
                    except RuntimeError:
                        st.error(tr("dca.err_converge"))
                else:
                    st.warning(tr("dca.err_insufficient"))
        else:
            st.error(tr("dca.err_unreadable"))
    else:
        empty_state(
            "decline", tr("dca.empty_kicker"),
            tr("dca.empty_title"),
            tr("dca.empty_body"),
            (tr("dca.step1"), tr("dca.step2"), tr("dca.step3")),
        )

# ================= TAB 2: Monte Carlo Volumetrics =================
with tab2:
    section_header(
        "04", tr("mc.eyebrow"),
        tr("mc.title"),
        tr("mc.desc"),
        report_tag, lang,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        input_group(tr("mc.area"))
        area_min = st.number_input(tr("mc.min"), value=100.0, key="a_min", **doc_kwargs(t("help.mc_input", lang)))
        area_ml = st.number_input(tr("mc.ml"), value=250.0, key="a_ml", **doc_kwargs(t("help.mc_input", lang)))
        area_max = st.number_input(tr("mc.max"), value=400.0, key="a_max", **doc_kwargs(t("help.mc_input", lang)))
    with c2:
        input_group(tr("mc.thickness"))
        thick_min = st.number_input(tr("mc.min"), value=30.0, key="h_min", **doc_kwargs(t("help.mc_input", lang)))
        thick_ml = st.number_input(tr("mc.ml"), value=50.0, key="h_ml", **doc_kwargs(t("help.mc_input", lang)))
        thick_max = st.number_input(tr("mc.max"), value=80.0, key="h_max", **doc_kwargs(t("help.mc_input", lang)))
    with c3:
        input_group(tr("mc.porosity"))
        poro_min = st.number_input(tr("mc.min"), value=10.0, key="p_min", **doc_kwargs(t("help.mc_input", lang)))
        poro_ml = st.number_input(tr("mc.ml"), value=15.0, key="p_ml", **doc_kwargs(t("help.mc_input", lang)))
        poro_max = st.number_input(tr("mc.max"), value=20.0, key="p_max", **doc_kwargs(t("help.mc_input", lang)))
        
    html_block("<br>")
    c4, c5 = st.columns(2)
    with c4:
        input_group(tr("mc.sw"))
        sw_min = st.number_input(tr("mc.min"), value=15.0, key="sw_min", **doc_kwargs(t("help.mc_input", lang)))
        sw_ml = st.number_input(tr("mc.ml"), value=20.0, key="sw_ml", **doc_kwargs(t("help.mc_input", lang)))
        sw_max = st.number_input(tr("mc.max"), value=25.0, key="sw_max", **doc_kwargs(t("help.mc_input", lang)))
    with c5:
        input_group(tr("mc.boi"))
        boi_min = st.number_input(tr("mc.min"), value=1.15, key="b_min", **doc_kwargs(t("help.mc_input", lang)))
        boi_ml = st.number_input(tr("mc.ml"), value=1.20, key="b_ml", **doc_kwargs(t("help.mc_input", lang)))
        boi_max = st.number_input(tr("mc.max"), value=1.25, key="b_max", **doc_kwargs(t("help.mc_input", lang)))
    
    html_block("<br>")
    if st.button(tr("mc.run"), type="primary", **doc_kwargs(t("help.mc_run", lang))):
        if (area_min <= area_ml <= area_max) and (thick_min <= thick_ml <= thick_max) and (poro_min <= poro_ml <= poro_max) and (sw_min <= sw_ml <= sw_max) and (boi_min <= boi_ml <= boi_max):
            N = 10000
            area_dist = np.random.triangular(area_min, area_ml, area_max, N)
            thick_dist = np.random.triangular(thick_min, thick_ml, thick_max, N)
            poro_dist = np.random.triangular(poro_min/100, poro_ml/100, poro_max/100, N)
            sw_dist = np.random.triangular(sw_min/100, sw_ml/100, sw_max/100, N)
            boi_dist = np.random.triangular(boi_min, boi_ml, boi_max, N)
            
            ooip_dist = 7758 * area_dist * thick_dist * poro_dist * (1 - sw_dist) / boi_dist
            p90, p50, p10 = np.percentile(ooip_dist, [10, 50, 90])
            
            html_block("<br>")
            m1, m2, m3 = st.columns(3)
            m1.html(metric_card(tr("mc.p90"), f"{p90/1e6:.2f}", "MMSTB", "#fbbf24"))
            m2.html(metric_card(tr("mc.p50"), f"{p50/1e6:.2f}", "MMSTB", "#34d399"))
            m3.html(metric_card(tr("mc.p10"), f"{p10/1e6:.2f}", "MMSTB", "#6d9cff"))
            
            fig2 = go.Figure(data=[go.Histogram(x=ooip_dist/1e6, nbinsx=50, marker_color='#34d399', opacity=0.8)])
            fig2.update_layout(title=chart_label(f"OOIP Probability Distribution - {report_tag}", f"التوزيع الاحتمالي للنفط الأصلي في الموقع — {report_tag}"), xaxis_title=chart_label("OOIP (MMSTB)", "النفط الأصلي في الموقع (MMSTB)"), yaxis_title=chart_label("Frequency", "التكرار"), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
            plotly_chart(fig2)
        else:
            st.error(tr("mc.err_order"))

# ================= TAB 3: PVT CALCULATOR =================
with tab3:
    section_header(
        "05", tr("pvt.eyebrow"),
        tr("pvt.title"),
        tr("pvt.desc"),
        report_tag, lang,
    )
    
    col_input, col_output = st.columns([1, 3])
    
    with col_input:
        input_group(tr("pvt.group_reservoir"))
        p_res = st.number_input(tr("pvt.p_res"), value=4200.0, step=100.0, **doc_kwargs(t("help.pvt_p_res", lang)))
        t_res = st.number_input(tr("pvt.t_res"), value=250.0, step=10.0, **doc_kwargs(t("help.pvt_t_res", lang)))
        
        input_group(tr("pvt.group_oil"))
        api = st.number_input(tr("pvt.api"), value=32.0, step=1.0, **doc_kwargs(t("help.pvt_api", lang)))
        rsi = st.number_input(tr("pvt.rsi"), value=412.0, step=10.0, **doc_kwargs(t("help.pvt_rsi", lang)))
        
        input_group(tr("pvt.group_gas"))
        yg = st.number_input(tr("pvt.yg"), value=0.85, step=0.01, **doc_kwargs(t("help.pvt_yg", lang)))
        co2 = st.number_input(tr("pvt.co2"), value=2.0, step=0.1, **doc_kwargs(t("help.pvt_yg", lang)))
        n2 = st.number_input(tr("pvt.n2"), value=1.0, step=0.1, **doc_kwargs(t("help.pvt_yg", lang)))
        h2s = st.number_input(tr("pvt.h2s"), value=8.0, step=1.0, **doc_kwargs(t("help.pvt_yg", lang)))
        water_cut = st.number_input(tr("pvt.water_cut"), value=0.0, step=1.0, **doc_kwargs(t("help.pvt_water_cut", lang)))
    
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
        t1.html(top_metric_pvt(tr("pvt.kpi_pb"), f"{pb:,.0f}"))
        t2.html(top_metric_pvt(tr("pvt.kpi_bo"), f"{bo_pb:.3f}"))
        t3.html(top_metric_pvt(tr("pvt.kpi_mu"), f"{mu_ob:.4f}"))
        t4.html(top_metric_pvt(tr("pvt.kpi_z"), f"{abs(z_res):.4f}"))
        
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
            
        subsection_title(tr("pvt.sub_oil"))
        c_oil1, c_oil2 = st.columns(2)
        with c_oil1:
            fig_rs = go.Figure()
            fig_rs.add_trace(go.Scatter(x=p_arr, y=rs_arr, mode='lines+markers', line=dict(color='#f6ad55', width=3), name=chart_label('Rs', 'الغاز المذاب (Rs)')))
            fig_rs.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text=chart_label("Pb", "ضغط الفقاعة Pb"))
            plotly_chart(format_plot_pvt(fig_rs, chart_label("Solution gas-oil ratio, Rs (scf/STB)", "نسبة الغاز المذاب إلى النفط Rs (scf/STB)"), ""))
        with c_oil2:
            fig_bo = go.Figure()
            fig_bo.add_trace(go.Scatter(x=p_arr, y=bo_arr, mode='lines+markers', line=dict(color='#2dd4bf', width=3), name=chart_label('Bo', 'معامل الحجم (Bo)')))
            fig_bo.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text=chart_label("Pb", "ضغط الفقاعة Pb"))
            plotly_chart(format_plot_pvt(fig_bo, chart_label("Oil formation volume factor, Bo (bbl/STB)", "معامل حجم النفط Bo (bbl/STB)"), ""))
            
        subsection_title(tr("pvt.sub_gas"))
        c_gas1, c_gas2 = st.columns(2)
        with c_gas1:
            fig_z = go.Figure()
            fig_z.add_trace(go.Scatter(x=p_arr, y=z_arr, mode='lines+markers', line=dict(color='#5b8cff', width=3), name=chart_label('z', 'معامل الانضغاطية (z)')))
            fig_z.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text=chart_label("Pb", "ضغط الفقاعة Pb"))
            plotly_chart(format_plot_pvt(fig_z, chart_label("Gas z-factor", "معامل الانضغاطية للغاز z"), ""))
        with c_gas2:
            fig_bg = go.Figure()
            fig_bg.add_trace(go.Scatter(x=p_arr, y=bg_arr, mode='lines+markers', line=dict(color='#f472b6', width=3), name=chart_label('Bg', 'معامل حجم الغاز (Bg)')))
            fig_bg.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text=chart_label("Pb", "ضغط الفقاعة Pb"))
            plotly_chart(format_plot_pvt(fig_bg, chart_label("Gas formation volume factor, Bg (rcf/scf)", "معامل حجم الغاز Bg (rcf/scf)"), ""))

        subsection_title(tr("pvt.sub_table"))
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
            label=tr("pvt.download"),
            data=csv_data,
            file_name=f"PVT_Export_{field_name}_{well_name}.csv" if field_name else "PVT_Export.csv",
            mime="text/csv",
            **doc_kwargs(t("pvt.download_help", lang)),
        )
        st.dataframe(df_results, height=250, width='stretch')

# ================= TAB 4: RelPerm (ECLIPSE SWOF) =================
with tab4:
    section_header(
        "06", tr("relperm.eyebrow"),
        tr("relperm.title"),
        tr("relperm.desc"),
        report_tag, lang,
    )
    c1, c2, c3, c4 = st.columns(4)
    swc = c1.number_input(tr("relperm.swc"), min_value=0.01, max_value=0.50, value=0.20, step=0.01,
                          **doc_kwargs(t("help.relperm_swc", lang)))
    sor = c2.number_input(tr("relperm.sor"), min_value=0.01, max_value=0.50, value=0.25, step=0.01,
                          **doc_kwargs(t("help.relperm_sor", lang)))
    nw = c3.number_input(tr("relperm.nw"), min_value=1.0, max_value=6.0, value=2.0, step=0.1,
                         **doc_kwargs(t("help.relperm_nw", lang)))
    no = c4.number_input(tr("relperm.no"), min_value=1.0, max_value=6.0, value=2.0, step=0.1,
                         **doc_kwargs(t("help.relperm_no", lang)))
    
    if swc + sor < 1.0:
        sw_array = np.linspace(swc, 1-sor, 30)
        krw_array = 0.3 * (((sw_array - swc) / (1 - swc - sor)) ** nw)
        kro_array = 0.8 * (((1 - sw_array - sor) / (1 - swc - sor)) ** no)
        pc_array = np.zeros_like(sw_array)
        
        col_plot, col_data = st.columns([2, 1])
        with col_plot:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=sw_array, y=krw_array, mode='lines', name=chart_label('Krw (Water)', 'نفاذية الماء النسبية (Krw)'), line=dict(color='#6d9cff', width=4)))
            fig3.add_trace(go.Scatter(x=sw_array, y=kro_array, mode='lines', name=chart_label('Krow (Oil)', 'نفاذية النفط النسبية (Krow)'), line=dict(color='#34d399', width=4)))
            fig3.update_layout(title=chart_label(f"Relative Permeability Curves - {report_tag}", f"منحنيات النفاذية النسبية — {report_tag}"), xaxis_title=chart_label("Sw", "تشبع الماء (Sw)"), yaxis_title=chart_label("Kr", "النفاذية النسبية (Kr)"), xaxis=dict(range=[0, 1], gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(range=[0, 1], gridcolor='rgba(128,128,128,0.2)'), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=450)
            plotly_chart(fig3)
            
        with col_data:
            swof_df = pd.DataFrame({"Sw": sw_array, "Krw": krw_array, "Krow": kro_array, "Pcow": pc_array})
            subsection_title(tr("relperm.swof"))
            
            swof_csv_data = swof_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label=tr("relperm.download"),
                data=swof_csv_data,
                file_name=f"SWOF_RelPerm_{field_name}_{well_name}.csv" if field_name else "SWOF_RelPerm.csv",
                mime="text/csv",
                **doc_kwargs(t("relperm.download_help", lang)),
            )
            st.dataframe(swof_df.style.format("{:.4f}"), height=350, width='stretch')
    else:
        st.error(tr("relperm.err"))

# ================= TAB 5: 11-TOOLKIT =================
with tab5:
    section_header(
        "07", tr("tk.eyebrow"),
        tr("tk.title"),
        tr("tk.desc"),
        report_tag, lang,
    )
    
    with st.expander(tr("tk.t1")):
        v1, v2, v3, v4 = st.columns(4)
        pr_v = v1.number_input(tr("tk.pr"), value=3000.0, key='v_pr', **doc_kwargs(t("help.tk_vogel", lang)))
        pb_v = v2.number_input(tr("tk.pb"), value=3000.0, key='v_pb', **doc_kwargs(t("help.tk_vogel", lang)))
        q_test = v3.number_input(tr("tk.test_rate"), value=1000.0, key='v_q', **doc_kwargs(t("help.tk_vogel", lang)))
        pwf_test = v4.number_input(tr("tk.pwf"), value=2000.0, key='v_pwf', **doc_kwargs(t("help.tk_vogel", lang)))
        if st.button(tr("tk.run_vogel"), key='btn_vogel', **doc_kwargs(t("help.tk_vogel", lang))):
            if pwf_test < pr_v:
                qmax = q_test / (1 - 0.2*(pwf_test/pr_v) - 0.8*(pwf_test/pr_v)**2)
                pwf_arr = np.linspace(0, pr_v, 20)
                q_arr = qmax * (1 - 0.2*(pwf_arr/pr_v) - 0.8*(pwf_arr/pr_v)**2)
                fig_ipr = go.Figure()
                fig_ipr.add_trace(go.Scatter(x=q_arr, y=pwf_arr, mode='lines', name=chart_label('Vogel IPR', 'منحنى فوغل IPR'), line=dict(color='#34d399', width=4)))
                fig_ipr.add_trace(go.Scatter(x=[q_test], y=[pwf_test], mode='markers', name=chart_label('Test Point', 'نقطة الاختبار'), marker=dict(color='#fb7185', size=12)))
                fig_ipr.update_layout(title=chart_label(f"AOF (Qmax): {qmax:.0f} STB/D | {report_tag}", f"التدفق المفتوح المطلق: {qmax:.0f} STB/D | {report_tag}"), xaxis_title=chart_label("Rate (STB/D)", "المعدل (bbl/d)"), yaxis_title=chart_label("Pwf (psi)", "ضغط قاع البئر (psi)"), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
                plotly_chart(fig_ipr)

    with st.expander(tr("tk.t2")):
        j1, j2, j3, j4 = st.columns(4)
        kh_j = j1.number_input(tr("tk.kh"), value=50.0, key='j_kh', **doc_kwargs(t("help.tk_joshi", lang)))
        kv_j = j2.number_input(tr("tk.kv"), value=5.0, key='j_kv', **doc_kwargs(t("help.tk_joshi", lang)))
        h_j = j3.number_input(tr("tk.height"), value=40.0, key='j_h', **doc_kwargs(t("help.tk_joshi", lang)))
        L_j = j4.number_input(tr("tk.h_length"), value=2000.0, key='j_l', **doc_kwargs(t("help.tk_joshi", lang)))
        j5, j6, j7, j8 = st.columns(4)
        re_j = j5.number_input(tr("tk.re"), value=1500.0, key='j_re', **doc_kwargs(t("help.tk_joshi", lang)))
        rw_j = j6.number_input(tr("tk.rw"), value=0.328, key='j_rw', **doc_kwargs(t("help.tk_joshi", lang)))
        mu_j = j7.number_input(tr("tk.visc"), value=1.2, key='j_mu', **doc_kwargs(t("help.tk_joshi", lang)))
        dP_j = j8.number_input(tr("tk.drawdown"), value=500.0, key='j_dp', **doc_kwargs(t("help.tk_joshi", lang)))
        
        if st.button(tr("tk.run_joshi"), key='btn_joshi', **doc_kwargs(t("help.tk_joshi", lang))):
            beta = np.sqrt(kh_j / kv_j)
            a_j = (L_j / 2) * (0.5 + np.sqrt(0.25 + (2 * re_j / L_j)**2))
            denom_h = np.log((a_j + np.sqrt(a_j**2 - (L_j/2)**2)) / (L_j/2)) + (beta * h_j / L_j) * np.log(beta * h_j / (2 * rw_j))
            Qh = (7.08e-3 * kh_j * h_j * dP_j) / (mu_j * 1.15 * denom_h)
            Qv = (7.08e-3 * kh_j * h_j * dP_j) / (mu_j * 1.15 * np.log(re_j / rw_j))
            
            html_block("<br>")
            r1, r2, r3 = st.columns(3)
            r1.html(metric_card(tr("tk.qh"), f"{Qh:.0f}", "STB/D", "#6d9cff"))
            r2.html(metric_card(tr("tk.qv"), f"{Qv:.0f}", "STB/D", "#8b949e"))
            r3.html(metric_card(tr("tk.multiplier"), f"{Qh/Qv:.1f}x", "", "#34d399"))

    with st.expander(tr("tk.t3")):
        n1, n2, n3, n4 = st.columns(4)
        pr_n = n1.number_input(tr("tk.pr"), value=2500.0, key='n_pr', **doc_kwargs(t("help.tk_nodal", lang)))
        pi_n = n2.number_input(tr("tk.pi"), value=2.5, key='n_pi', **doc_kwargs(t("help.tk_nodal", lang)))
        pwh_n = n3.number_input(tr("tk.thp"), value=200.0, key='n_pwh', **doc_kwargs(t("help.tk_nodal", lang)))
        tvd_n = n4.number_input(tr("tk.tvd"), value=5000.0, key='n_tvd', **doc_kwargs(t("help.tk_nodal", lang)))
        
        if st.button(tr("tk.run_nodal"), key='btn_nodal', **doc_kwargs(t("help.tk_nodal", lang))):
            q_arr_n = np.linspace(0, pr_n * pi_n * 1.2, 50)
            ipr_p = np.where(pr_n - (q_arr_n / pi_n) < 0, 0, pr_n - (q_arr_n / pi_n))
            vlp_p = pwh_n + (0.433 * 0.85 * tvd_n) + 0.0001 * (q_arr_n ** 1.8)
            
            fig_nodal = go.Figure()
            fig_nodal.add_trace(go.Scatter(x=q_arr_n, y=ipr_p, mode='lines', name=chart_label('IPR', 'منحنى IPR'), line=dict(color='#34d399', width=4)))
            fig_nodal.add_trace(go.Scatter(x=q_arr_n, y=vlp_p, mode='lines', name=chart_label('VLP', 'منحنى VLP'), line=dict(color='#fbbf24', width=4)))
            fig_nodal.update_layout(title=chart_label(f"Nodal Analysis - {report_tag}", f"التحليل العقدي — {report_tag}"), xaxis_title=chart_label("Rate (STB/D)", "المعدل (bbl/d)"), yaxis_title=chart_label("Pressure (psi)", "الضغط (psi)"), yaxis_range=[0, pr_n+500], paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
            plotly_chart(fig_nodal)

    with st.expander(tr("tk.t4")):
        w1, w2, w3, w4 = st.columns(4)
        kh_w = w1.number_input(tr("tk.perm"), value=50.0, key='c_kh', **doc_kwargs(t("help.tk_cone", lang)))
        h_w = w2.number_input(tr("tk.oil_thick"), value=50.0, key='c_h', **doc_kwargs(t("help.tk_cone", lang)))
        hp_w = w3.number_input(tr("tk.perf"), value=20.0, key='c_hp', **doc_kwargs(t("help.tk_cone", lang)))
        sg_w = w4.number_input(tr("tk.drho"), value=0.25, key='c_sg', **doc_kwargs(t("help.tk_cone", lang)))
        if st.button(tr("tk.run_cone"), key='btn_cone', **doc_kwargs(t("help.tk_cone", lang))):
            Qc = (0.00708 * kh_w * (sg_w * 0.433) * (h_w**2 - hp_w**2)) / (1.2 * 1.15 * np.log(1000.0 / 0.328))
            st.warning(tr("tk.cone_result").format(q=f"{Qc:.0f}", tag=report_tag))

    with st.expander(tr("tk.t5")):
        pz_df = pd.DataFrame({"Pressure (psi)": [4000, 3500, 3000], "Z-factor": [0.85, 0.82, 0.80], "Gp (BSCF)": [0, 15, 32]})
        edited_pz = st.data_editor(pz_df, num_rows="dynamic", key='pz_data')
        if st.button(tr("tk.run_pz"), key='btn_pz', **doc_kwargs(t("help.tk_pz", lang))):
            try:
                p_arr, z_arr, gp_arr = edited_pz["Pressure (psi)"].values, edited_pz["Z-factor"].values, edited_pz["Gp (BSCF)"].values
                slope, intercept = np.polyfit(gp_arr, p_arr / z_arr, 1)
                ogip = -intercept / slope
                
                fig_pz = go.Figure()
                fig_pz.add_trace(go.Scatter(x=gp_arr, y=p_arr/z_arr, mode='markers', name=chart_label('Data', 'البيانات'), marker=dict(size=12, color='#fb7185')))
                fig_pz.add_trace(go.Scatter(x=np.linspace(0, ogip, 20), y=slope * np.linspace(0, ogip, 20) + intercept, mode='lines', name=chart_label('Trend', 'خط الاتجاه'), line=dict(dash='dash', color='#6d9cff')))
                fig_pz.update_layout(title=chart_label(f"Estimated OGIP: {ogip:.1f} BSCF | {report_tag}", f"الغاز الأصلي المقدَّر: {ogip:.1f} BSCF | {report_tag}"), xaxis_title=chart_label("Gp (BSCF)", "الغاز المنتج (BSCF)"), yaxis_title=chart_label("P/Z (psi)", "P/Z (psi)"), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
                plotly_chart(fig_pz)
            except Exception:
                st.error(tr("tk.err_data"))

    with st.expander(tr("tk.t6")):
        h1, h2, h3, h4 = st.columns(4)
        q_h = h1.number_input(tr("tk.rate"), value=500.0, key='h_q', **doc_kwargs(t("help.tk_horner", lang)))
        bo_h = h2.number_input(tr("tk.bo"), value=1.2, key='h_bo', **doc_kwargs(t("help.tk_horner", lang)))
        mu_h = h3.number_input(tr("tk.visc"), value=1.5, key='h_mu', **doc_kwargs(t("help.tk_horner", lang)))
        h_h = h4.number_input(tr("tk.net_pay"), value=40.0, key='h_h', **doc_kwargs(t("help.tk_horner", lang)))
        s1, s2 = st.columns(2)
        slope = s1.number_input(tr("tk.slope"), value=50.0, key='h_m', **doc_kwargs(t("help.tk_horner", lang)))
        p1hr = s2.number_input(tr("tk.p1hr"), value=2500.0, key='h_p1', **doc_kwargs(t("help.tk_horner", lang)))
        if st.button(tr("tk.run_horner"), key='btn_horner', **doc_kwargs(t("help.tk_horner", lang))):
            k_val = (162.6 * q_h * bo_h * mu_h) / (abs(slope) * h_h)
            st.success(f"**Calculated Permeability (k) for {report_tag}:** {k_val:.1f} md")

    with st.expander(tr("tk.t7")):
        f1, f2 = st.columns(2)
        mu_oil = f1.number_input(tr("tk.mu_oil"), value=2.5, key='f_muo', **doc_kwargs(t("help.tk_fw", lang)))
        mu_wat = f2.number_input(tr("tk.mu_water"), value=0.8, key='f_muw', **doc_kwargs(t("help.tk_fw", lang)))
        if st.button(tr("tk.run_fw"), key='btn_fw', **doc_kwargs(t("help.tk_fw", lang))):
            sw_f = np.linspace(0.2, 0.8, 50)
            krw_f = 0.3 * ((sw_f - 0.2) / 0.6)**2
            kro_f = 0.8 * ((0.8 - sw_f) / 0.6)**2
            fw = 1 / (1 + (kro_f * mu_wat) / (krw_f * mu_oil + 1e-9))
            fig_fw = go.Figure()
            fig_fw.add_trace(go.Scatter(x=sw_f, y=fw, mode='lines', name=chart_label('Fractional Flow', 'التدفق الجزئي'), line=dict(color='#6d9cff', width=4)))
            fig_fw.update_layout(title=chart_label(f"Water Fractional Flow - {report_tag}", f"التدفق الجزئي للماء — {report_tag}"), xaxis_title=chart_label("Sw", "تشبع الماء (Sw)"), yaxis_title=chart_label("Water Cut (fw)", "نسبة الماء (fw)"), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(gridcolor='rgba(128,128,128,0.2)'), yaxis=dict(gridcolor='rgba(128,128,128,0.2)'))
            plotly_chart(fig_fw)

    with st.expander(tr("tk.t8")):
        d1, d2, d3, d4 = st.columns(4)
        k_d = d1.number_input(tr("tk.perm"), value=50.0, key='d_k', **doc_kwargs(t("help.tk_darcy", lang)))
        h_d = d2.number_input(tr("tk.net_pay"), value=30.0, key='d_h', **doc_kwargs(t("help.tk_darcy", lang)))
        pr_d = d3.number_input(tr("tk.pr_psi"), value=2500.0, key='d_pr', **doc_kwargs(t("help.tk_darcy", lang)))
        pwf_d = d4.number_input(tr("tk.pwf_bh"), value=1500.0, key='d_pwf', **doc_kwargs(t("help.tk_darcy", lang)))
        d5, d6, d7, d8 = st.columns(4)
        mu_d = d5.number_input(tr("tk.visc"), value=1.2, key='d_mu', **doc_kwargs(t("help.tk_darcy", lang)))
        bo_d = d6.number_input(tr("tk.bo_rb"), value=1.15, key='d_bo', **doc_kwargs(t("help.tk_darcy", lang)))
        re_d = d7.number_input(tr("tk.re"), value=1490.0, key='d_re', **doc_kwargs(t("help.tk_darcy", lang)))
        skin_d = d8.number_input(tr("tk.skin"), value=2.0, key='d_skin', **doc_kwargs(t("help.tk_darcy", lang)))
        if st.button(tr("tk.run_darcy"), key='btn_darcy', **doc_kwargs(t("help.tk_darcy", lang))):
            q_darcy = (7.08e-3 * k_d * h_d * (pr_d - pwf_d)) / (mu_d * bo_d * (np.log(re_d/0.328) - 0.75 + skin_d))
            st.success(f"**Theoretical Rate (Q) for {report_tag}:** {q_darcy:.1f} STB/D")

    with st.expander(tr("tk.t9")):
        pi1, pi2, pi3 = st.columns(3)
        q_pi = pi1.number_input(tr("tk.test_rate"), value=1200.0, key='pi_q', **doc_kwargs(t("help.tk_pi", lang)))
        pr_pi = pi2.number_input(tr("tk.pr_psi"), value=2800.0, key='pi_pr', **doc_kwargs(t("help.tk_pi", lang)))
        pwf_pi = pi3.number_input(tr("tk.fbhp"), value=1800.0, key='pi_pwf', **doc_kwargs(t("help.tk_pi", lang)))
        if st.button(tr("tk.run_pi"), key='btn_pi', **doc_kwargs(t("help.tk_pi", lang))):
            if pr_pi > pwf_pi:
                j_pi = q_pi / (pr_pi - pwf_pi)
                st.info(f"**PI:** {j_pi:.2f} STB/D/psi &nbsp;&nbsp;|&nbsp;&nbsp; **AOF:** {j_pi * pr_pi:.0f} STB/D")

    with st.expander(tr("tk.t10")):
        g1, g2, g3, g4, g5 = st.columns(5)
        a_g = g1.number_input(tr("tk.area"), value=640.0, key='g_a', **doc_kwargs(t("help.tk_giip", lang)))
        h_g = g2.number_input(tr("tk.thick_ft"), value=50.0, key='g_h', **doc_kwargs(t("help.tk_giip", lang)))
        p_g = g3.number_input(tr("tk.poro"), value=15.0, key='g_p', **doc_kwargs(t("help.tk_giip", lang)))
        sw_g = g4.number_input(tr("tk.sw"), value=20.0, key='g_sw', **doc_kwargs(t("help.tk_giip", lang)))
        bgi_g = g5.number_input(tr("tk.bgi"), value=0.005, key='g_bgi', **doc_kwargs(t("help.tk_giip", lang)))
        if st.button(tr("tk.run_giip"), key='btn_giip', **doc_kwargs(t("help.tk_giip", lang))):
            giip = 43560 * a_g * h_g * (p_g/100) * (1 - sw_g/100) / bgi_g
            st.success(f"**Calculated GIIP for {report_tag}:** {giip / 1e9:.2f} BSCF")

    with st.expander(tr("tk.t11")):
        a1, a2 = st.columns(2)
        api_conv = a1.number_input(tr("tk.api"), value=35.0, key='api_val',
                                   **doc_kwargs(t("help.tk_api", lang)))
        sg_conv = 141.5 / (131.5 + api_conv)
        a2.info(f"**Specific Gravity (SG):** {sg_conv:.3f} &nbsp;&nbsp;|&nbsp;&nbsp; **Density:** {sg_conv * 62.4:.1f} lb/ft³")

# ================= FOOTER =================
render_footer(logo_b64, lang)
