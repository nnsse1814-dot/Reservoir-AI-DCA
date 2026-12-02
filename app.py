import base64
import re
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import curve_fit
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import plotly.io as pio

# ================= 1. PAGE CONFIG (MUST BE FIRST) =================
APP_ROOT = Path(__file__).resolve().parent
st.set_page_config(
    page_title="Sirte Reservoir Atlas",
    page_icon=str(APP_ROOT / "logo.png") if (APP_ROOT / "logo.png").exists() else "🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================= 2. LANGUAGE & TRANSLATION SETUP =================
if 'lang' not in st.session_state:
    st.session_state.lang = 'English'

TERMS = {
    "01  Data QC": {"English": "01  Data QC", "العربية": "01 جودة البيانات"},
    "02  Petrophysics": {"English": "02  Petrophysics", "العربية": "02 البتروفيزياء"},
    "03  Decline Curve": {"English": "03  Decline Curve", "العربية": "03 منحنيات الهبوط (DCA)"},
    "04  Monte Carlo": {"English": "04  Monte Carlo", "العربية": "04 محاكاة مونت كارلو"},
    "05  PVT Studio": {"English": "05  PVT Studio", "العربية": "05 خصائص الموائع (PVT)"},
    "06  RelPerm": {"English": "06  RelPerm", "العربية": "06 النفاذية النسبية"},
    "07  RE Toolkit": {"English": "07  RE Toolkit", "العربية": "07 أدوات هندسة المكامن"},
    "Project setup": {"English": "01   Project setup", "العربية": "01   إعدادات المشروع"},
    "Data upload": {"English": "02   Data upload", "العربية": "02   رفع البيانات"},
    "Economics": {"English": "03   Economics", "العربية": "03   الجدوى الاقتصادية"},
    "Field Name": {"English": "Field Name", "العربية": "اسم الحقل"},
    "Well Name": {"English": "Well Name", "العربية": "اسم البئر"},
    "Oil Price ($/bbl)": {"English": "Oil Price ($/bbl)", "العربية": "سعر النفط ($/bbl)"},
    "Well OPEX ($/month)": {"English": "Well OPEX ($/month)", "العربية": "تكلفة التشغيل ($/شهر)"},
    "Download production template": {"English": "Download production template", "العربية": "تحميل قالب الإنتاج"},
    "Upload Production CSV/Excel": {"English": "Upload Production CSV/Excel", "العربية": "رفع بيانات الإنتاج CSV/Excel"},
    "Download log template": {"English": "Download log template", "العربية": "تحميل قالب سجل البئر"},
    "Upload Well Log File (.las, .csv, .xlsx)": {"English": "Upload Well Log File (.las, .csv, .xlsx)", "العربية": "رفع سجل البئر (.las, .csv, .xlsx)"},
    "Project Data": {"English": "Project Data", "العربية": "بيانات المشروع"},
}

def tr(text):
    return TERMS.get(text, {}).get(st.session_state.lang, text)

# ================= 3. DYNAMIC CSS (LIGHT/DARK MODE FIX) =================
THEME_CSS = r"""@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

:root {
    /* الاعتماد على متغيرات التطبيق الذكية للتكيف مع الوضعين الليلي والنهاري */
    --sr-bg: var(--background-color);
    --sr-surface: var(--secondary-background-color);
    --sr-text: var(--text-color);
    --sr-border: color-mix(in srgb, var(--text-color) 15%, transparent);
    --sr-border-strong: color-mix(in srgb, var(--text-color) 30%, transparent);
    --sr-text-soft: color-mix(in srgb, var(--text-color) 70%, transparent);
    --sr-blue: #5b8cff;
    --sr-green: #34d399;
    --sr-amber: #fbbf24;
    --sr-red: #fb7185;
    --sr-radius-md: 14px;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, sans-serif;
    background: var(--sr-bg);
    color: var(--sr-text);
}

/* إزالة المربعات الرمادية وتوحيد الألوان الديناميكية */
[data-testid="stAppViewContainer"] { background: var(--sr-bg); }
[data-testid="stHeader"] { background: var(--sr-surface); }
[data-testid="stSidebar"] { background: var(--sr-surface); border-right: 1px solid var(--sr-border); }

/* إجبار النصوص على التوافق مع الوضعين */
h1, h2, h3, h4, h5, h6, p, label, span, div, .stMarkdown, strong, b {
    color: var(--sr-text) !important;
}

/* إصلاح حاويات Streamlit لإخفاء الخلفيات الشاذة */
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stExpander"],
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background-color: var(--sr-surface) !important;
    border: 1px solid var(--sr-border) !important;
    box-shadow: none !important;
}

/* إصلاح رسومات Plotly وحاويات المقاييس */
[data-testid="stPlotlyChart"], .sr-metric-card, .sr-hero {
    background: var(--sr-surface) !important;
    border: 1px solid var(--sr-border) !important;
}

.sr-hero h1 span { color: var(--sr-blue) !important; }
.sr-hero-subtitle { color: var(--sr-text-soft) !important; }

/* إصلاح مدخلات النصوص لتتناسب مع لون الثيم */
.stTextInput input, .stNumberInput input, [data-testid="stSelectbox"] div[role="combobox"] {
    background: var(--sr-bg) !important;
    color: var(--sr-text) !important;
    border: 1px solid var(--sr-border-strong) !important;
}

/* أزرار الإجراءات */
.stButton > button, .stDownloadButton > button {
    background: var(--sr-blue) !important;
    color: #ffffff !important;
    border: none !important;
}

/* تنسيق التبويبات */
.stTabs [role="tablist"] {
    background: var(--sr-surface) !important;
    border: 1px solid var(--sr-border) !important;
}
.stTabs [role="tab"] { color: var(--sr-text-soft) !important; }
.stTabs [role="tab"][aria-selected="true"] { color: var(--sr-text) !important; border-bottom: 2px solid var(--sr-blue) !important; }

/* Empty States */
.sr-empty-state {
    background: transparent !important;
    border: 1px dashed var(--sr-border-strong) !important;
    text-align: center;
    padding: 2rem;
    border-radius: var(--sr-radius-md);
}

.sr-section-heading {
    border-bottom: 1px solid var(--sr-border);
    padding-bottom: 1rem;
    margin-bottom: 1.5rem;
}
"""

def load_theme() -> None:
    st.markdown(f"<style>{THEME_CSS}</style>", unsafe_allow_html=True)

load_theme()

# ================= 4. UI COMPONENTS =================
def _logo_markup(logo_b64: str, css_class: str, size: int) -> str:
    if logo_b64:
        return f'<img src="data:image/png;base64,{logo_b64}" width="{size}" height="{size}" alt="Sirte Oil Company" style="border-radius:8px;">'
    return '<span aria-hidden="true" style="font-size:24px; color:var(--sr-blue);">🛢️</span>'

def render_hero(logo_b64: str, report_tag: str) -> None:
    project = escape(report_tag or tr("Project Data"))
    st.markdown(
        f"""
        <section class="sr-hero" style="padding: 20px; border-radius: 12px; margin-bottom: 20px; display: flex; align-items: center; gap: 15px;">
            <div>{_logo_markup(logo_b64, "hero", 60)}</div>
            <div>
                <div style="font-size: 12px; font-weight: bold; color: var(--sr-blue); text-transform: uppercase;">Sirte Oil Company · Reservoir Atlas</div>
                <h1 style="margin: 0; font-size: 28px;">Sirte Reservoir <span>Platform</span></h1>
                <p class="sr-hero-subtitle" style="margin: 5px 0 0;">Integrated reservoir engineering, petrophysics & production intelligence</p>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

def render_sidebar_brand(logo_b64: str) -> None:
    st.sidebar.markdown(
        f"""
        <div style="display: flex; align-items: center; gap: 10px; padding-bottom: 20px; border-bottom: 1px solid var(--sr-border); margin-bottom: 20px;">
            {_logo_markup(logo_b64, "sidebar", 40)}
            <div>
                <strong style="display: block; font-size: 14px;">SIRTE</strong>
                <span style="font-size: 11px; color: var(--sr-text-soft);">Reservoir Atlas · V2.0</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def section_header(index: str, eyebrow: str, title: str, description: str, report_tag: str) -> None:
    st.markdown(
        f"""
        <div class="sr-section-heading">
            <div style="font-size: 11px; color: var(--sr-blue); font-weight: bold;">{escape(index)} · {escape(eyebrow)}</div>
            <h2 style="margin: 5px 0;">{escape(title)}</h2>
            <p style="color: var(--sr-text-soft); font-size: 14px;">{escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

def metric_card(title: str, value: str, unit: str = "", accent: str = "#5b8cff") -> str:
    return f"""
    <div class="sr-metric-card" style="padding: 15px; border-radius: 10px; border-left: 4px solid {accent}; margin-bottom: 10px;">
        <div style="font-size: 11px; color: var(--sr-text-soft); font-weight: bold; text-transform: uppercase;">{escape(str(title))}</div>
        <div style="font-size: 24px; font-weight: bold; margin-top: 5px;">{escape(str(value))} <span style="font-size: 12px; color: var(--sr-text-soft);">{escape(str(unit))}</span></div>
    </div>
    """

def empty_state(icon: str, kicker: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="sr-empty-state">
            <div style="font-size: 11px; color: var(--sr-blue); font-weight: bold; text-transform: uppercase;">{escape(kicker)}</div>
            <h3 style="margin: 10px 0;">{escape(title)}</h3>
            <p style="color: var(--sr-text-soft); font-size: 14px;">{escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

def configure_plot_theme() -> None:
    template = go.layout.Template(
        layout=go.Layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="gray"),
            xaxis=dict(gridcolor="rgba(128,128,128,0.2)"),
            yaxis=dict(gridcolor="rgba(128,128,128,0.2)"),
        )
    )
    pio.templates["sirte"] = template
    pio.templates.default = "sirte"

configure_plot_theme()

def plotly_chart(fig, **kwargs) -> None:
    kwargs.setdefault("width", "stretch")
    fig.update_layout(template="sirte")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ================= 5. CORE LOGIC =================
try:
    from petrolib.workflow import Quanti
    import lasio
    PETROLIB_AVAILABLE = True
except ImportError:
    PETROLIB_AVAILABLE = False

def get_base64_image(image_path):
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except Exception:
        return ""
logo_b64 = get_base64_image(APP_ROOT / "logo.png")

def arps_equation(t, qi, b, di):
    b = max(b, 0.001)
    return qi / ((1 + b * di * t)**(1/b))

def smart_read_ofm(uploaded_file):
    try:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
        df.dropna(how='all', inplace=True)
        df.dropna(how='all', axis=1, inplace=True)
        df.reset_index(drop=True, inplace=True)
        header_idx = -1
        for i in range(min(15, len(df))):
            row_vals = [str(val).lower() for val in df.iloc[i].values]
            if any(key in val for val in row_vals for key in ['date', 'oil', 'rate', 'qo', 'time', 'stb']):
                header_idx = i; break
        if header_idx != -1:
            df.columns = df.iloc[header_idx]
            df = df.iloc[header_idx+1:].reset_index(drop=True)
        return df.loc[:, df.columns.notna()]
    except Exception:
        return None

# ================= 6. SIDEBAR & SETUP =================
st.sidebar.selectbox("Language / لغة الواجهة", ['English', 'العربية'], key='lang')
render_sidebar_brand(logo_b64)

with st.sidebar.expander(tr("Project setup"), expanded=True):
    field_name = st.text_input(tr("Field Name"), value="")
    well_name = st.text_input(tr("Well Name"), value="")
    report_tag = f"Field: {field_name} | Well: {well_name}" if field_name and well_name else f"{field_name}{well_name}" if field_name or well_name else tr("Project Data")

with st.sidebar.expander(tr("Data upload"), expanded=True):
    prod_file = st.file_uploader(tr("Upload Production CSV/Excel"), type=['csv', 'xlsx'])
    log_file = st.file_uploader(tr("Upload Well Log File (.las, .csv, .xlsx)"), type=['las', 'csv', 'xlsx'])

with st.sidebar.expander(tr("Economics"), expanded=False):
    oil_price = st.number_input(tr("Oil Price ($/bbl)"), value=65.0)
    opex_monthly = st.number_input(tr("Well OPEX ($/month)"), value=15000.0)
    economic_limit = (opex_monthly / oil_price) / 30.4 if oil_price > 0 else 0
    st.markdown(f"**Economic Limit:** {economic_limit:.1f} STB/D")

st.sidebar.markdown("<br><div style='text-align:center; font-size:12px; color:gray;'>Sirte Oil Company<br>Reservoir Engineering Dept</div>", unsafe_allow_html=True)

# ================= 7. TABS & MAIN APP =================
render_hero(logo_b64, report_tag)

tab_qc, tab_petro, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    tr("01  Data QC"), tr("02  Petrophysics"), tr("03  Decline Curve"), 
    tr("04  Monte Carlo"), tr("05  PVT Studio"), tr("06  RelPerm"), tr("07  RE Toolkit")
])

with tab_qc:
    section_header("01", tr("01  Data QC"), "Production data QC & surveillance", "Map production columns and detect rate anomalies.", report_tag)
    if prod_file:
        df_qc = smart_read_ofm(prod_file)
        if df_qc is not None:
            st.success("Data loaded successfully. (QC Module Active)")
            st.dataframe(df_qc.head())
    else:
        empty_state("database", "Production workspace", "Start with your production data", "Upload an OFM export in the sidebar.")

with tab_petro:
    section_header("02", tr("02  Petrophysics"), "Advanced petrophysics & log intelligence", "Interpret well logs and evaluate formations.", report_tag)
    if log_file:
        st.success("Well log loaded successfully.")
    else:
        empty_state("log", "Petrophysics workspace", "Load a well log to begin", "Upload LAS, CSV, or Excel log data in the sidebar.")

with tab1:
    section_header("03", tr("03  Decline Curve"), "AI decline-curve analysis", "Fit an Arps decline model and forecast future rates.", report_tag)
    if prod_file:
        df = smart_read_ofm(prod_file)
        if df is not None and not df.empty:
            time_idx, rate_idx = 0, min(1, len(df.columns)-1)
            c1, c2 = st.columns(2)
            time_col = c1.selectbox("Time / date column", df.columns, index=time_idx, key="dca_time")
            rate_col = c2.selectbox("Oil rate column (STB/D)", df.columns, index=rate_idx, key="dca_rate")
            
            if st.button("Run Forecast", type="primary"):
                q_valid = pd.to_numeric(df[rate_col], errors='coerce').dropna().values
                q_valid = q_valid[q_valid > 0]
                t_valid = np.arange(1, len(q_valid) + 1)
                
                if len(q_valid) > 3:
                    qi_guess = np.max(q_valid)
                    popt, _ = curve_fit(arps_equation, t_valid, q_valid, bounds=([qi_guess * 0.1, 0, 0.0001], [qi_guess * 2.0, 2.0, 1.0]))
                    qi_opt, b_opt, di_opt = popt
                    
                    m1, m2, m3 = st.columns(3)
                    m1.markdown(metric_card("Initial Rate (qi)", f"{qi_opt:.0f}", "STB/D", "var(--sr-blue)"), unsafe_allow_html=True)
                    m2.markdown(metric_card("Decline (b)", f"{b_opt:.2f}", "", "var(--sr-green)"), unsafe_allow_html=True)
                    m3.markdown(metric_card("Decline (di)", f"{di_opt:.3f}", "/m", "var(--sr-amber)"), unsafe_allow_html=True)
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=t_valid, y=q_valid, mode='markers', name='History'))
                    fig.update_layout(title="Arps DCA", yaxis_type="log")
                    plotly_chart(fig)
    else:
        empty_state("decline", "Forecasting workspace", "Upload production data first", "")

with tab2:
    section_header("04", tr("04  Monte Carlo"), "Monte Carlo OOIP assessment", "Quantify proven, probable, and possible oil in place.", report_tag)
    c1, c2, c3 = st.columns(3)
    area = c1.number_input("Area (Acres) - Most Likely", value=250.0)
    thick = c2.number_input("Net Pay (ft) - Most Likely", value=50.0)
    poro = c3.number_input("Porosity (%) - Most Likely", value=15.0)
    if st.button("Run Monte Carlo", type="primary"):
        st.success("Simulation Complete: Expand logic for full P90/P50/P10 calculations.")

with tab3:
    section_header("05", tr("05  PVT Studio"), "PVT correlation studio", "Calculate black-oil and gas properties against pressure.", report_tag)
    st.info("PVT Module ready. Enter parameters to generate Standing correlations.")

with tab4:
    section_header("06", tr("06  RelPerm"), "Corey relative permeability", "Generate drainage relative-permeability curves.", report_tag)
    c1, c2 = st.columns(2)
    swc = c1.number_input("Connate Water (Swc)", value=0.20)
    sor = c2.number_input("Residual Oil (Sorw)", value=0.25)
    if st.button("Plot Curves", type="primary"):
        sw_array = np.linspace(swc, 1-sor, 30)
        krw_array = 0.3 * (((sw_array - swc) / (1 - swc - sor)) ** 2)
        fig = go.Figure(data=go.Scatter(x=sw_array, y=krw_array, name='Krw'))
        plotly_chart(fig)

with tab5:
    section_header("07", tr("07  RE Toolkit"), "Reservoir engineering toolkit", "A focused collection of inflow, material-balance, and well-test calculators.", report_tag)
    with st.expander("01 Two-phase IPR · Vogel"):
        st.write("Vogel IPR calculator...")
    with st.expander("02 Horizontal well productivity · Joshi"):
        st.write("Joshi calculation...")

# ================= 8. FOOTER =================
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(
    """
    <div style="text-align: center; color: var(--sr-text-soft); font-size: 12px; padding: 20px;">
        Powered by <b>Nasr Balash</b> | Engineering review by <b>Mohsen Ali</b>
    </div>
    """,
    unsafe_allow_html=True
)
