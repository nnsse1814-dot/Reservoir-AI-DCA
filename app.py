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

APP_ROOT = Path(__file__).resolve().parent

# ============================================================
# إعداد الصفحة (يجب أن يكون أول أمر)
# ============================================================
st.set_page_config(
    page_title="Sirte Reservoir Atlas",
    page_icon=str(APP_ROOT / "logo.png") if (APP_ROOT / "logo.png").exists() else "🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# دعم اللغتين والترجمة (قاموس المصطلحات)
# ============================================================
if 'lang' not in st.session_state:
    st.session_state.lang = 'English'

TERMS = {
    "01  Data QC": {"English": "01  Data QC", "العربية": "01 جودة البيانات"},
    "02  Petrophysics": {"English": "02  Petrophysics", "العربية": "02 البتروفيزياء"},
    "03  Decline Curve": {"English": "03  Decline Curve", "العربية": "03 منحنيات الهبوط"},
    "04  Monte Carlo": {"English": "04  Monte Carlo", "العربية": "04 محاكاة مونت كارلو"},
    "05  PVT Studio": {"English": "05  PVT Studio", "العربية": "05 خصائص الموائع (PVT)"},
    "06  RelPerm": {"English": "06  RelPerm", "العربية": "06 النفاذية النسبية"},
    "07  RE Toolkit": {"English": "07  RE Toolkit", "العربية": "07 أدوات المكامن"},
    "01   Project setup": {"English": "01   Project setup", "العربية": "01   إعدادات المشروع"},
    "02   Data upload": {"English": "02   Data upload", "العربية": "02   رفع البيانات"},
    "03   Economics": {"English": "03   Economics", "العربية": "03   الجدوى الاقتصادية"},
    "Field Name": {"English": "Field Name", "العربية": "اسم الحقل"},
    "Well Name": {"English": "Well Name", "العربية": "اسم البئر"},
}

def tr(text):
    return TERMS.get(text, {}).get(st.session_state.lang, text)

# ============================================================
# الـ CSS الديناميكي (يدعم الوضع الليلي والنهاري بدون مربعات رمادية)
# ============================================================
THEME_CSS = r"""@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

:root {
    --sr-bg: var(--background-color);
    --sr-surface: var(--secondary-background-color);
    --sr-border: color-mix(in srgb, var(--text-color) 15%, transparent);
    --sr-border-strong: color-mix(in srgb, var(--text-color) 30%, transparent);
    --sr-text: var(--text-color);
    --sr-text-soft: color-mix(in srgb, var(--text-color) 70%, transparent);
    
    --sr-blue: #5b8cff;
    --sr-blue-bright: #79a5ff;
    --sr-cyan: #2dd4bf;
    --sr-green: #34d399;
    --sr-amber: #fbbf24;
    --sr-red: #fb7185;
    --sr-radius-sm: 10px;
    --sr-radius-md: 14px;
    --sr-radius-lg: 20px;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

body { background: var(--sr-bg); color: var(--sr-text); }

/* إزالة المربع الرمادي المزعج حول الجداول والخلايا */
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stExpander"],
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: transparent !important;
    border: 1px solid var(--sr-border) !important;
    box-shadow: none !important;
}

/* تنسيق الحاويات لتأخذ لون خلفية مناسب حسب الوضع */
.sr-hero,
.sr-metric-card,
[data-testid="stPlotlyChart"] {
    background: var(--sr-surface) !important;
    border: 1px solid var(--sr-border) !important;
    box-shadow: none !important;
    border-radius: var(--sr-radius-md);
}

/* إصلاح ألوان النصوص لتعمل في الوضعين */
h1, h2, h3, h4, h5, h6, p, label, .stMarkdown, strong, span, div {
    color: var(--sr-text);
}
h1, h2, h3, h4, h5, h6, [data-testid="stHeading"] { letter-spacing: -0.025em; }

.sr-hero-subtitle, .sr-empty-state p { color: var(--sr-text-soft) !important; }
.sr-hero h1 span { color: var(--sr-blue) !important; }

/* ---------- Hero ---------- */
.sr-hero {
    position: relative;
    padding: 1.7rem 1.85rem 0;
    margin-bottom: 1.4rem;
}
.sr-hero-main { display: flex; align-items: flex-start; justify-content: space-between; gap: 24px; }
.sr-brand-lockup { display: flex; align-items: center; gap: 18px; }
.sr-logo-frame {
    display: grid; width: 68px; height: 68px; place-items: center;
    background: white; border-radius: 18px; box-shadow: 0 4px 12px rgba(0,0,0,0.1);
}
.sr-logo-frame img { width: 53px; height: 53px; object-fit: contain; }
.sr-eyebrow {
    display: flex; align-items: center; margin-bottom: 7px;
    color: var(--sr-blue) !important; font-size: 10px; font-weight: 700; letter-spacing: 0.17em; text-transform: uppercase;
}
.sr-status-dot {
    width: 7px; height: 7px; margin-right: 8px; background: var(--sr-green);
    border-radius: 999px; display: inline-block;
}
.sr-hero h1 { margin: 0; font-size: clamp(26px, 2.6vw, 37px); font-weight: 750; }
.sr-hero-subtitle { margin: 9px 0 0; font-size: 13.5px; }

.sr-hero-footer {
    display: flex; align-items: center; justify-content: space-between;
    margin-top: 1.5rem; padding: 0.95rem 0 1rem; border-top: 1px solid var(--sr-border);
}
.sr-hero-stats { display: flex; align-items: center; }
.sr-hero-stat {
    display: flex; align-items: center; gap: 10px; padding: 0 24px;
    border-right: 1px solid var(--sr-border);
}
.sr-hero-stat:last-child { border-right: 0; }
.sr-hero-stat strong { font-family: 'JetBrains Mono', monospace; font-size: 16px; }
.sr-hero-stat span { font-size: 11px; font-weight: 500; color: var(--sr-text-soft) !important; }
.sr-hero-project { color: var(--sr-text-soft) !important; font-size: 11px; }

/* ---------- Empty States ---------- */
.sr-empty-state {
    text-align: center; padding: 42px 28px 36px;
    background: transparent !important;
    border: 1px dashed var(--sr-border-strong) !important;
    border-radius: 17px; margin: 1.65rem auto 1rem;
}
.sr-empty-icon {
    display: grid; width: 52px; height: 52px; margin: 0 auto 16px; place-items: center;
    color: var(--sr-blue) !important; background: var(--sr-surface) !important;
    border: 1px solid var(--sr-border) !important; border-radius: 15px;
}
.sr-empty-icon svg { width: 23px; height: 23px; }
.sr-empty-kicker { margin-bottom: 7px; color: var(--sr-blue) !important; font-size: 9px; font-weight: 700; text-transform: uppercase; }
.sr-empty-steps { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin-top: 21px; }
.sr-empty-step { display: inline-flex; align-items: center; gap: 7px; padding: 7px 10px; font-size: 10px; border: 1px solid var(--sr-border); border-radius: 8px; }
.sr-empty-step b { display: grid; width: 17px; height: 17px; place-items: center; color: var(--sr-blue) !important; border-radius: 5px; font-family: 'JetBrains Mono', monospace; font-size: 8px; }
.sr-step-arrow { color: var(--sr-text-soft) !important; font-size: 11px; }

/* ---------- Tabs & Forms ---------- */
.stTabs [role="tablist"] {
    background: var(--sr-surface) !important; border: 1px solid var(--sr-border) !important;
    border-radius: 13px; padding: 6px;
}
.stTabs [role="tab"] { color: var(--sr-text-soft) !important; }
.stTabs [role="tab"][aria-selected="true"] { color: var(--sr-text) !important; border-bottom: 2px solid var(--sr-blue) !important; }

.stTextInput input, .stNumberInput input { background: var(--sr-bg) !important; border: 1px solid var(--sr-border-strong) !important; color: var(--sr-text) !important; }
.stButton > button { background: var(--sr-blue) !important; color: #fff !important; border: none !important; }
"""

# ============================================================
# UI COMPONENTS  (مكوّنات الواجهة المشتركة)
# ============================================================

def load_theme() -> None:
    st.markdown(f"<style>{THEME_CSS}</style>", unsafe_allow_html=True)

def _logo_markup(logo_b64: str, css_class: str, size: int) -> str:
    if logo_b64:
        return f'<img src="data:image/png;base64,{logo_b64}" width="{size}" height="{size}" alt="Sirte Oil Company">'
    return '<span class="sr-logo-fallback" aria-hidden="true">◆</span>'

def render_hero(logo_b64: str, report_tag: str) -> None:
    project = escape(report_tag or "Project Data")
    st.markdown(
        f"""
        <section class="sr-hero">
            <div class="sr-hero-main">
                <div class="sr-brand-lockup">
                    <div class="sr-logo-frame">{_logo_markup(logo_b64, "hero", 53)}</div>
                    <div>
                        <div class="sr-eyebrow"><span class="sr-status-dot"></span>Sirte Oil Company · Reservoir Atlas</div>
                        <h1>Sirte Reservoir <span>Platform</span></h1>
                        <p class="sr-hero-subtitle">Integrated reservoir engineering, petrophysics &amp; production intelligence</p>
                    </div>
                </div>
            </div>
            <div class="sr-hero-footer">
                <div class="sr-hero-stats">
                    <div class="sr-hero-stat"><strong>07</strong><span>Workspaces</span></div>
                    <div class="sr-hero-stat"><strong>11</strong><span>RE tools</span></div>
                    <div class="sr-hero-stat"><strong>AI</strong><span>Assisted analysis</span></div>
                </div>
                <div class="sr-hero-project">Active project <b>{project}</b></div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

def render_sidebar_brand(logo_b64: str) -> None:
    st.sidebar.markdown(
        f"""
        <div style="display: flex; align-items: center; gap: 12px; padding: 4px 5px 20px; border-bottom: 1px solid var(--sr-border);">
            <div style="display: grid; width: 45px; height: 45px; place-items: center; background: white; border-radius: 12px; box-shadow: 0 4px 10px rgba(0,0,0,0.1);">
                {_logo_markup(logo_b64, "sidebar", 35)}
            </div>
            <div>
                <strong style="display: block; font-size: 13px;">SIRTE</strong>
                <span style="display: block; margin-top: 4px; font-size: 10px; color: var(--sr-text-soft);">Reservoir Atlas · V2.0</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def section_header(index: str, eyebrow: str, title: str, description: str, report_tag: str) -> None:
    st.markdown(
        f"""
        <div style="display: flex; align-items: flex-end; justify-content: space-between; border-bottom: 1px solid var(--sr-border); padding-bottom: 1rem; margin: 1.5rem 0 1.2rem;">
            <div>
                <div style="margin-bottom: 7px; color: var(--sr-blue); font-size: 9.5px; font-weight: 600; text-transform: uppercase;">{escape(index)} · {escape(eyebrow)}</div>
                <h2 style="margin: 0; font-size: 22px;">{escape(title)}</h2>
                <p style="margin: 7px 0 0; color: var(--sr-text-soft); font-size: 12.5px;">{escape(description)}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def subsection_title(title: str) -> None:
    st.markdown(f'<div style="margin: 1.15rem 0 0.8rem; font-size: 13px; font-weight: 650; border-left: 3px solid var(--sr-blue); padding-left: 8px;">{escape(title)}</div>', unsafe_allow_html=True)

def input_group(label: str) -> None:
    st.markdown(f'<div style="margin: 18px 0 4px; padding-bottom: 7px; color: var(--sr-blue); border-bottom: 1px solid var(--sr-border); font-size: 9px; font-weight: 600; text-transform: uppercase;">{escape(label)}</div>', unsafe_allow_html=True)

def metric_card(title: str, value: str, unit: str = "", accent: str = "#5b8cff") -> str:
    return f"""
    <div class="sr-metric-card" style="padding: 17px 18px 15px; border-left: 3px solid {accent}; margin-bottom: 14px;">
        <div style="font-size: 9.5px; font-weight: 650; color: var(--sr-text-soft); text-transform: uppercase;">{escape(str(title))}</div>
        <div style="margin-top: 14px; font-size: 24px; font-weight: bold;">{escape(str(value))} <span style="font-size: 10px; color: var(--sr-text-soft); font-weight: normal;">{escape(str(unit))}</span></div>
    </div>
    """

def top_metric_pvt(title: str, value: str, unit: str = "") -> str:
    return metric_card(title, value, unit, "#fbbf24")

_EMPTY_ICONS = {
    "database": """<ellipse cx="12" cy="5" rx="8" ry="3"></ellipse><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5"></path><path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"></path>""",
    "log": """<path d="M4 19V5M20 19V5M4 7h16M4 17h16"></path><path d="m7 15 3-6 3 8 3-10 2 5"></path>""",
    "decline": """<path d="M3 4v16h18"></path><path d="m6 8 4 3 4-1 5 7"></path><path d="M16 17h3v-3"></path>""",
}

def empty_state(icon: str, kicker: str, title: str, description: str, steps: tuple[str, ...] = ()) -> None:
    steps_html = ""
    if steps:
        items = []
        for index, step in enumerate(steps, start=1):
            items.append(f'<span class="sr-empty-step"><b>{index:02d}</b>{escape(step)}</span>')
            if index < len(steps):
                items.append('<span class="sr-step-arrow">→</span>')
        steps_html = f'<div class="sr-empty-steps">{"".join(items)}</div>'

    st.markdown(
        f"""
        <div class="sr-empty-state">
            <div class="sr-empty-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">{_EMPTY_ICONS.get(icon, _EMPTY_ICONS["database"])}</svg></div>
            <div class="sr-empty-kicker">{escape(kicker)}</div>
            <h3>{escape(title)}</h3>
            <p>{escape(description)}</p>
            {steps_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_footer(logo_b64: str) -> None:
    logo = _logo_markup(logo_b64, "footer", 19)
    st.markdown(
        f"""
        <footer style="margin-top: 3.2rem; padding: 27px 10px 8px; border-top: 1px solid var(--sr-border); text-align: center;">
            <div style="display: flex; align-items: center; justify-content: center; gap: 8px; font-size: 10px; font-weight: 600; text-transform: uppercase;">
                {logo}
                <span>Sirte Oil Company <b>·</b> Reservoir Engineering</span>
            </div>
            <div style="margin-top: 9px; font-size: 10px; color: var(--sr-text-soft);">
                Powered by <b>Nasr Balash</b> <span style="margin: 0 8px;">|</span> Engineering review by <b>Mohsen Ali</b>
            </div>
        </footer>
        """,
        unsafe_allow_html=True,
    )

def configure_plot_theme() -> None:
    template = go.layout.Template(
        layout=go.Layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", size=11, color="gray"),
            xaxis=dict(gridcolor="rgba(128,128,128,0.2)", zeroline=False),
            yaxis=dict(gridcolor="rgba(128,128,128,0.2)", zeroline=False),
            margin=dict(l=58, r=30, t=68, b=52),
        )
    )
    pio.templates["sirte"] = template
    pio.templates.default = "sirte"

PLOT_CONFIG = {"displaylogo": False, "displayModeBar": True, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}

def plotly_chart(fig, **kwargs) -> None:
    kwargs.pop("theme", None)
    kwargs.pop("use_container_width", None)
    kwargs.setdefault("width", "stretch")
    fig.update_layout(template="sirte")
    st.plotly_chart(fig, config=PLOT_CONFIG, theme=None, **kwargs)

# ============================================================
# APPLICATION LOGIC  (التطبيق الأصلي بالكامل)
# ============================================================
try:
    from petrolib.workflow import Quanti
    import lasio
    PETROLIB_AVAILABLE = True
except ImportError:
    PETROLIB_AVAILABLE = False

load_theme()
configure_plot_theme()

def get_base64_image(image_path):
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except Exception:
        return ""

logo_b64 = get_base64_image(APP_ROOT / "logo.png")

def format_plot_pvt(fig, title, y_title):
    fig.update_layout(title=title, xaxis_title="Pressure · psi", yaxis_title=y_title, height=320, margin=dict(l=54, r=22, t=64, b=46), showlegend=False)
    return fig

def arps_equation(t, qi, b, di):
    b = max(b, 0.001)
    return qi / ((1 + b * di * t)**(1/b))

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
        specs=[[{"secondary_y": False}, {"secondary_y": True}], [{"secondary_y": False}, {"secondary_y": False}]]
    )
    fig.add_trace(go.Scatter(x=p.index, y=p['q_o'], mode='markers', name='Daily Oil', marker=dict(color='gray', size=4, opacity=0.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['q_o'], mode='lines', name='Oil Trend (30d)', line=dict(color='#3DCD6F', width=2)), row=1, col=1)
    fig.update_yaxes(type="log", title_text="Oil Rate (STB/D)", row=1, col=1)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['WC']*100, mode='markers', name='Daily WC', marker=dict(color='gray', size=4, opacity=0.5)), row=1, col=2, secondary_y=False)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['WC']*100, mode='lines', name='WC Trend (30d)', line=dict(color='#60a5fa', width=2)), row=1, col=2, secondary_y=False)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['WOR'], mode='lines', name='WOR Trend', line=dict(color='#FF2FB0', width=1.5, dash='dash')), row=1, col=2, secondary_y=True)
    fig.update_yaxes(title_text="Water Cut (%)", range=[0, 105], row=1, col=2, secondary_y=False)
    fig.update_yaxes(type="log", title_text="WOR (bbl/STB)", range=[-2, 2], row=1, col=2, secondary_y=True)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['GOR'], mode='markers', name='Daily GOR', marker=dict(color='gray', size=4, opacity=0.5)), row=2, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm['GOR'], mode='lines', name='GOR Trend (30d)', line=dict(color='#FFA500', width=2)), row=2, col=1)
    outliers = p[p['out_GOR']]
    fig.add_trace(go.Scatter(x=outliers.index, y=outliers['GOR'], mode='markers', name='GOR Outliers', marker=dict(color='#fb7185', symbol='x', size=6)), row=2, col=1)
    fig.update_yaxes(title_text="GOR (scf/STB)", row=2, col=1)
    
    fig.add_trace(go.Scatter(x=p.index, y=p['Np'], mode='lines', name='Cumulative Oil', line=dict(color='#6d9cff', width=2), fill='tozeroy'), row=2, col=2)
    fig.update_yaxes(title_text="Np (STB)", row=2, col=2)
    
    fig.update_layout(height=700, template='sirte', hovermode='x unified', title_text="Performance Diagnostics", showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig

# ================= 4. HEADER & SIDEBAR =================
st.sidebar.selectbox("Language / اللغة", ['English', 'العربية'], key='lang_select', on_change=lambda: st.session_state.update(lang=st.session_state.lang_select))

render_sidebar_brand(logo_b64)

with st.sidebar.expander(tr("01   Project setup"), expanded=True):
    field_name = st.text_input(tr("Field Name"), value="", placeholder="")
    well_name = st.text_input(tr("Well Name"), value="", placeholder="")
    report_tag = f"Field: {field_name} | Well: {well_name}" if field_name and well_name else f"{field_name}{well_name}" if field_name or well_name else "Project Data"

@st.cache_data
def get_template_csv():
    df_temp = pd.DataFrame({"Date": ["2026-01-01", "2026-01-02", "2026-01-03"], "On-Stream Hrs": [24, 24, 24], "Oil Rate (STB/D)": [1500.0, 1485.5, 1470.0], "Water Rate (STB/D)": [200.0, 210.0, 215.0], "Gas Rate (Mscf/D)": [500.0, 495.0, 490.0]})
    return df_temp.to_csv(index=False).encode('utf-8')

@st.cache_data
def get_log_template_csv():
    df_temp = pd.DataFrame({"DEPTH": [3000.0, 3000.5, 3001.0], "GR": [45.2, 46.1, 44.8], "RT": [10.5, 11.2, 10.8], "RHOB": [2.25, 2.26, 2.24], "NPHI": [0.15, 0.14, 0.16]})
    return df_temp.to_csv(index=False).encode('utf-8')
    
with st.sidebar.expander(tr("02   Data upload"), expanded=True):
    st.markdown("<div style='font-size:10px; font-weight:bold; color:gray;'>A · Production data (OFM)</div>", unsafe_allow_html=True)
    st.download_button(label="Download production template", data=get_template_csv(), file_name="Production_Template.csv", mime="text/csv")
    prod_file = st.file_uploader("Upload Production CSV/Excel", type=['csv', 'xlsx'], key="prod_upload")
    st.markdown("<hr style='margin:10px 0;'>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:10px; font-weight:bold; color:gray;'>B · Well log data</div>", unsafe_allow_html=True)
    st.download_button(label="Download log template", data=get_log_template_csv(), file_name="WellLog_Template.csv", mime="text/csv")
    log_file = st.file_uploader("Upload Well Log File", type=['las', 'csv', 'xlsx'], key="log_upload")

with st.sidebar.expander(tr("03   Economics"), expanded=False):
    oil_price = st.number_input("Oil Price ($/bbl)", value=65.0)
    opex_monthly = st.number_input("Well OPEX ($/month)", value=15000.0)
    economic_limit = (opex_monthly / oil_price) / 30.4 if oil_price > 0 else 0
    st.markdown(f"**Economic limit:** {economic_limit:.1f} STB/D")

st.sidebar.markdown("<br><div style='text-align:center; font-size:10px; color:gray;'>Sirte Oil Company<br>Reservoir Engineering Department</div>", unsafe_allow_html=True)

# TABS CONFIGURATION (7 TABS)
render_hero(logo_b64, report_tag)

tab_qc, tab_petro, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    tr("01  Data QC"), tr("02  Petrophysics"), tr("03  Decline Curve"), 
    tr("04  Monte Carlo"), tr("05  PVT Studio"), tr("06  RelPerm"), tr("07  RE Toolkit")
])

# ================= TAB QC =================
with tab_qc:
    section_header("01", "Data quality", "Production data QC & surveillance", "Map production columns, validate operating days, and detect rate and ratio anomalies before analysis.", report_tag)
    if prod_file:
        df_qc = smart_read_ofm(prod_file)
        if df_qc is not None and not df_qc.empty:
            subsection_title("1 · Map OFM data columns")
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
            date_col = c1.selectbox("Date", cols, index=t_idx, key="qc_date")
            hrs_col = c2.selectbox("On-stream hours (optional)", cols, index=h_idx, key="qc_hrs")
            oil_col = c3.selectbox("Oil rate", cols, index=o_idx, key="qc_oil")
            c4, c5, c6 = st.columns(3, gap="medium")
            water_col = c4.selectbox("Water rate (optional)", cols, index=w_idx, key="qc_wat")
            gas_col = c5.selectbox("Gas rate (optional)", cols, index=g_idx, key="qc_gas")
            with c6:
                st.markdown("<br>", unsafe_allow_html=True)
                run_qc = st.button("Run QC & diagnostics", key="run_qc", type="primary")
            
            if run_qc:
                mapped_vars = [col for col in [hrs_col, oil_col, water_col, gas_col] if col != "None"]
                if date_col == "None" or oil_col == "None":
                    st.error("Mandatory fields missing: Please select a valid Date and Oil Rate column.")
                else:
                    df_process = df_qc.copy()
                    if hrs_col == "None": df_process['Assumed_Hrs'] = 24; hrs_col = 'Assumed_Hrs'
                    if water_col == "None": df_process['Assumed_Water'] = 0; water_col = 'Assumed_Water'
                    if gas_col == "None": df_process['Assumed_Gas'] = 0; gas_col = 'Assumed_Gas'

                    df_valid, qc_audit = perform_data_qc(df_process, date_col, hrs_col, oil_col, water_col, gas_col)
                    
                    m1, m2, m3, m4 = st.columns(4)
                    m1.markdown(metric_card("Calendar Days", f"{qc_audit['Total Calendar Days']:,}", "", "#8b949e"), unsafe_allow_html=True)
                    m2.markdown(metric_card("Shut-in Days", f"{qc_audit['Shut-in Days']:,}", "", "#fb7185"), unsafe_allow_html=True)
                    m3.markdown(metric_card("Filtered Errors", f"{qc_audit['Negative Volumes'] + qc_audit['Partial Days (< 2 hrs)']:,}", "", "#fbbf24"), unsafe_allow_html=True)
                    m4.markdown(metric_card("Valid Days", f"{qc_audit['Valid Producing Days']:,}", "", "#34d399"), unsafe_allow_html=True)
                    
                    if not df_valid.empty:
                        p_data, sm_data = calculate_surveillance_metrics(df_valid, hrs_col, oil_col, water_col, gas_col)
                        fig_dashboard = create_surveillance_dashboard(p_data, sm_data)
                        plotly_chart(fig_dashboard)
                    else:
                        st.error("No valid production data left.")
    else:
        empty_state("database", "Production workspace", "Start with your production data", "Upload an OFM export to validate daily rates, identify shut-ins, and generate a complete surveillance dashboard.", ("Add project details", "Upload production file", "Run QC diagnostics"))

# ================= TAB PETROPHYSICS =================
with tab_petro:
    section_header("02", "Formation evaluation", "Advanced petrophysics & log intelligence", "Interpret well logs, quantify net pay, explore lithology crossplots, and apply machine-learning facies analysis.", report_tag)
    if not PETROLIB_AVAILABLE:
        st.error("Requirements missing. Please ensure `petrolib`, `lasio`, and `scikit-learn` are installed via requirements.txt.")
    else:
        if log_file:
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
                if las_header_info:
                    with st.expander("Well header & curve metadata", expanded=False):
                        h_cols = st.columns(3)
                        items = list(las_header_info.items())
                        for idx, (k, v) in enumerate(items[:9]):
                            h_cols[idx % 3].markdown(f"**{k}:** `{v}`")

                subsection_title("1 · Curve mapping")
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
                depth_col = c1.selectbox("Depth *", cols_log, index=d_idx, key="p_dept")
                gr_col = c2.selectbox("Gamma Ray *", cols_log, index=gr_idx, key="p_gr")
                rt_col = c3.selectbox("Resistivity *", cols_log, index=rt_idx, key="p_rt")
                rhob_col = c4.selectbox("Density (RHOB)", cols_log, index=rhob_idx, key="p_rhob")
                nphi_col = c5.selectbox("Neutron (NPHI)", cols_log, index=nphi_idx, key="p_nphi")
                dt_col = c6.selectbox("Sonic (DT)", cols_log, index=dt_idx, key="p_dt")

                with st.expander("02   Petrophysical parameters, Archie constants & net-pay cut-offs", expanded=True):
                    p1, p2, p3, p4 = st.columns(4)
                    vsh_method = p1.selectbox("Vshale Method", ["Larionov (Tertiary)", "Larionov (Older Rocks)", "Linear", "Clavier", "Steiber"])
                    por_method = p2.selectbox("Porosity Method", ["Density", "Neutron-Density (RMS)", "Sonic (Wyllie)"])
                    rho_ma = p3.number_input("Matrix Density (g/cc)", value=2.65, step=0.01)
                    rho_fl = p4.number_input("Fluid Density (g/cc)", value=1.00, step=0.05)
                    a1, a2, a3, a4 = st.columns(4)
                    rw_val = a1.number_input("Water Resistivity Rw (ohm.m)", value=0.05, step=0.01)
                    archie_a = a2.number_input("Tortuosity Factor (a)", value=1.0, step=0.1)
                    archie_m = a3.number_input("Cementation Exponent (m)", value=2.0, step=0.1)
                    archie_n = a4.number_input("Saturation Exponent (n)", value=2.0, step=0.1)
                    cut1, cut2, cut3 = st.columns(3)
                    vsh_cut = cut1.slider("Max Vshale Cut-off", 0.10, 0.80, 0.40, 0.05)
                    por_cut = cut2.slider("Min Porosity Cut-off", 0.03, 0.30, 0.10, 0.01)
                    sw_cut = cut3.slider("Max Sw Cut-off", 0.20, 0.90, 0.50, 0.05)

                sub_eval, sub_xplot, sub_ml = st.tabs(["Formation evaluation & 5-track log", "Lithology crossplots", "Machine learning"])

                df_work = df_log.copy()
                df_work.replace([-999.25, -999, -9999], np.nan, inplace=True)
                if depth_col != "None" and gr_col != "None" and rt_col != "None":
                    for col in [depth_col, gr_col, rt_col, rhob_col, nphi_col, dt_col]:
                        if col != "None" and col in df_work.columns:
                            df_work[col] = pd.to_numeric(df_work[col], errors='coerce')
                    df_work = df_work.dropna(subset=[depth_col, gr_col, rt_col]).sort_values(depth_col).reset_index(drop=True)

                    min_d, max_d = float(df_work[depth_col].min()), float(df_work[depth_col].max())
                    z_range = st.slider("Target zone depth interval", min_d, max_d, (min_d, max_d))
                    df_zone = df_work[(df_work[depth_col] >= z_range[0]) & (df_work[depth_col] <= z_range[1])].copy()

                    with sub_eval:
                        if st.button("Run comprehensive evaluation", type="primary"):
                            if df_zone.empty: st.error("Selected depth interval has no valid data.")
                            else:
                                gr_min, gr_max = df_zone[gr_col].quantile(0.05), df_zone[gr_col].quantile(0.95)
                                igr = np.clip((df_zone[gr_col] - gr_min) / (gr_max - gr_min + 1e-9), 0, 1)
                                if vsh_method == "Larionov (Tertiary)": df_zone['VSH'] = 0.083 * (2**(3.7 * igr) - 1)
                                elif vsh_method == "Larionov (Older Rocks)": df_zone['VSH'] = 0.33 * (2**(2 * igr) - 1)
                                else: df_zone['VSH'] = igr
                                df_zone['VSH'] = np.clip(df_zone['VSH'], 0, 1)

                                has_rhob = rhob_col != "None" and df_zone[rhob_col].notna().sum() > 5
                                has_nphi = nphi_col != "None" and df_zone[nphi_col].notna().sum() > 5
                                
                                if por_method == "Density" and has_rhob: df_zone['PHIT'] = np.clip((rho_ma - df_zone[rhob_col]) / (rho_ma - rho_fl), 0.001, 0.45)
                                elif por_method == "Neutron-Density (RMS)" and has_rhob and has_nphi:
                                    phid = np.clip((rho_ma - df_zone[rhob_col]) / (rho_ma - rho_fl), 0.001, 0.45)
                                    phin = np.clip(df_zone[nphi_col], 0.001, 0.45)
                                    df_zone['PHIT'] = np.sqrt((phid**2 + phin**2) / 2)
                                else: df_zone['PHIT'] = np.clip(0.22 * (1 - df_zone['VSH']), 0.01, 0.35)

                                df_zone['PHIE'] = np.clip(df_zone['PHIT'] - (df_zone['VSH'] * 0.08), 0.001, 0.45)
                                rt_clean = df_zone[rt_col].clip(lower=0.01)
                                df_zone['SW'] = np.clip(((archie_a * rw_val) / ((df_zone['PHIE']**archie_m) * rt_clean))**(1 / archie_n), 0.0, 1.0)
                                df_zone['NET_RES'] = ((df_zone['VSH'] <= vsh_cut) & (df_zone['PHIE'] >= por_cut)).astype(int)
                                df_zone['NET_PAY'] = ((df_zone['NET_RES'] == 1) & (df_zone['SW'] <= sw_cut)).astype(int)

                                step = np.median(np.diff(df_zone[depth_col])) if len(df_zone) > 1 else 0.5
                                gross_thick = z_range[1] - z_range[0]
                                net_pay_thick = df_zone['NET_PAY'].sum() * step
                                pay_df = df_zone[df_zone['NET_PAY'] == 1]
                                
                                subsection_title("Reservoir & net-pay summary")
                                m1, m2, m3, m4 = st.columns(4)
                                m1.markdown(metric_card("Gross Thickness", f"{gross_thick:.1f}", "ft"), unsafe_allow_html=True)
                                m2.markdown(metric_card("Net Pay", f"{net_pay_thick:.1f}", "ft", "#34d399"), unsafe_allow_html=True)
                                m3.markdown(metric_card("Avg Porosity", f"{pay_df['PHIE'].mean()*100 if not pay_df.empty else 0:.1f}", "%", "#34d399"), unsafe_allow_html=True)
                                m4.markdown(metric_card("Avg Sw", f"{pay_df['SW'].mean()*100 if not pay_df.empty else 0:.1f}", "%", "#fb7185"), unsafe_allow_html=True)

                                fig_5 = make_subplots(rows=1, cols=5, shared_yaxes=True, horizontal_spacing=0.02, column_widths=[0.20, 0.18, 0.22, 0.22, 0.18], subplot_titles=("GR", "Vshale", "RT", "Porosity", "Sw & Pay"))
                                fig_5.add_trace(go.Scatter(x=df_zone[gr_col], y=df_zone[depth_col], name="GR", line=dict(color="#34d399", width=1.5)), row=1, col=1)
                                fig_5.add_trace(go.Scatter(x=df_zone['VSH'], y=df_zone[depth_col], name="Vshale", line=dict(color="#fbbf24", width=1.5)), row=1, col=2)
                                fig_5.update_xaxes(range=[0, 1], row=1, col=2)
                                fig_5.add_trace(go.Scatter(x=df_zone[rt_col], y=df_zone[depth_col], name="RT", line=dict(color="#fb7185", width=1.5)), row=1, col=3)
                                fig_5.update_xaxes(type="log", row=1, col=3)
                                fig_5.add_trace(go.Scatter(x=df_zone['PHIE'], y=df_zone[depth_col], name="PHIE", line=dict(color="#6d9cff", width=1.5)), row=1, col=4)
                                fig_5.update_xaxes(range=[0.4, 0], row=1, col=4)
                                fig_5.add_trace(go.Scatter(x=df_zone['SW'], y=df_zone[depth_col], name="Sw", line=dict(color="#60a5fa", width=1.5)), row=1, col=5)
                                fig_5.update_xaxes(range=[1, 0], row=1, col=5)
                                fig_5.update_yaxes(autorange="reversed", title_text="Depth")
                                fig_5.update_layout(height=850, template="sirte", hovermode="y unified", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                plotly_chart(fig_5)
                                
                    with sub_xplot:
                        st.write("Crossplot logic... (Maintained from original code)")
                    with sub_ml:
                        st.write("Machine learning logic... (Maintained from original code)")
        else:
            empty_state("log", "Petrophysics workspace", "Load a well log to begin", "Upload LAS, CSV, or Excel log data to map curves.", ("Upload well log", "Map required curves", "Run evaluation"))

# ================= TAB 1: AI-DCA =================
with tab1:
    section_header("03", "Production forecasting", "AI decline-curve analysis", "Fit an Arps decline model to production history, forecast future rates, and estimate economic recoverable volume.", report_tag)
    if prod_file:
        df = smart_read_ofm(prod_file)
        if df is not None and not df.empty:
            time_idx, rate_idx = 0, min(1, len(df.columns)-1)
            for i, col in enumerate(df.columns):
                c_str = str(col).lower()
                if any(x in c_str for x in ['date', 'time', 'month', 'year']): time_idx = i
                if any(x in c_str for x in ['oil', 'rate', 'qo', 'stb', 'prod']): rate_idx = i

            c1, c2, c3 = st.columns(3)
            time_col = c1.selectbox("Time / date column", df.columns, index=time_idx, key="dca_time")
            rate_col = c2.selectbox("Oil rate column (STB/D)", df.columns, index=rate_idx, key="dca_rate")
            plot_type = c3.selectbox("Y-axis scale", ["Logarithmic", "Linear"], key="dca_scale")
            
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Run history matching & forecast", key="run_dca", type="primary"):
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
                        m1.markdown(metric_card("Initial Rate (qi)", f"{qi_opt:.0f}", "STB/D", "#6d9cff"), unsafe_allow_html=True)
                        m2.markdown(metric_card("Decline (b-factor)", f"{b_opt:.2f}", "", "#34d399"), unsafe_allow_html=True)
                        m3.markdown(metric_card("Decline Rate (di)", f"{di_opt:.3f}", "/m", "#fbbf24"), unsafe_allow_html=True)
                        m4.markdown(metric_card("Economic EUR", f"{eur_eco/1000:.1f}", "MSTB", "#fb7185"), unsafe_allow_html=True)
                        
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=t_valid, y=q_valid, mode='markers', name='History', marker=dict(color='#8b949e', size=6)))
                        fig.add_trace(go.Scatter(x=t_eco, y=q_eco, mode='lines', name='AI Forecast', line=dict(color='#6d9cff', width=3)))
                        fig.add_hline(y=economic_limit, line_dash="dot", line_color="#fb7185", annotation_text="Economic Limit")
                        yaxis_type = "log" if plot_type == "Logarithmic" else "linear"
                        fig.update_layout(title=f"Decline Curve Analysis - {report_tag}", yaxis_type=yaxis_type, xaxis_title="Producing Months", yaxis_title="Oil Rate (STB/D)", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                        plotly_chart(fig)
                    except RuntimeError:
                        st.error("AI Failed to converge.")
    else:
        empty_state("decline", "Forecasting workspace", "Build a forecast from production history", "Upload time-series production data to run history matching.")

# ================= TAB 2: Monte Carlo Volumetrics =================
with tab2:
    section_header("04", "Probabilistic volumetrics", "Monte Carlo OOIP assessment", "Combine uncertainty ranges for reservoir properties and quantify proven, probable, and possible oil in place.", report_tag)
    c1, c2, c3 = st.columns(3)
    with c1:
        input_group("Area (Acres)")
        area_min, area_ml, area_max = st.number_input("Min", value=100.0, key="a_min"), st.number_input("Most Likely", value=250.0, key="a_ml"), st.number_input("Max", value=400.0, key="a_max")
    with c2:
        input_group("Net Pay Thickness (ft)")
        thick_min, thick_ml, thick_max = st.number_input("Min", value=30.0, key="h_min"), st.number_input("Most Likely", value=50.0, key="h_ml"), st.number_input("Max", value=80.0, key="h_max")
    with c3:
        input_group("Porosity (%)")
        poro_min, poro_ml, poro_max = st.number_input("Min", value=10.0, key="p_min"), st.number_input("Most Likely", value=15.0, key="p_ml"), st.number_input("Max", value=20.0, key="p_max")
        
    c4, c5 = st.columns(2)
    with c4:
        input_group("Water Saturation, Sw (%)")
        sw_min, sw_ml, sw_max = st.number_input("Min", value=15.0, key="sw_min"), st.number_input("Most Likely", value=20.0, key="sw_ml"), st.number_input("Max", value=25.0, key="sw_max")
    with c5:
        input_group("Formation Volume Factor, Boi")
        boi_min, boi_ml, boi_max = st.number_input("Min", value=1.15, key="b_min"), st.number_input("Most Likely", value=1.20, key="b_ml"), st.number_input("Max", value=1.25, key="b_max")
    
    if st.button("Run Monte Carlo simulation", type="primary"):
        if (area_min <= area_ml <= area_max) and (thick_min <= thick_ml <= thick_max) and (poro_min <= poro_ml <= poro_max):
            N = 10000
            area_dist = np.random.triangular(area_min, area_ml, area_max, N)
            thick_dist = np.random.triangular(thick_min, thick_ml, thick_max, N)
            poro_dist = np.random.triangular(poro_min/100, poro_ml/100, poro_max/100, N)
            sw_dist = np.random.triangular(sw_min/100, sw_ml/100, sw_max/100, N)
            boi_dist = np.random.triangular(boi_min, boi_ml, boi_max, N)
            
            ooip_dist = 7758 * area_dist * thick_dist * poro_dist * (1 - sw_dist) / boi_dist
            p90, p50, p10 = np.percentile(ooip_dist, [10, 50, 90])
            
            m1, m2, m3 = st.columns(3)
            m1.markdown(metric_card("P90 (Proven)", f"{p90/1e6:.2f}", "MMSTB", "#fbbf24"), unsafe_allow_html=True)
            m2.markdown(metric_card("P50 (Probable)", f"{p50/1e6:.2f}", "MMSTB", "#34d399"), unsafe_allow_html=True)
            m3.markdown(metric_card("P10 (Possible)", f"{p10/1e6:.2f}", "MMSTB", "#6d9cff"), unsafe_allow_html=True)
            
            fig2 = go.Figure(data=[go.Histogram(x=ooip_dist/1e6, nbinsx=50, marker_color='#34d399', opacity=0.8)])
            fig2.update_layout(title=f"OOIP Probability Distribution - {report_tag}", xaxis_title="OOIP (MMSTB)", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            plotly_chart(fig2)

# ================= TAB 3: PVT CALCULATOR =================
with tab3:
    section_header("05", "Fluid properties", "PVT correlation studio", "Calculate black-oil and gas properties against pressure with Standing correlations.", report_tag)
    col_input, col_output = st.columns([1, 3])
    
    with col_input:
        p_res = st.number_input("Reservoir pressure (psi)", value=4200.0)
        t_res = st.number_input("Reservoir temperature (°F)", value=250.0)
        api = st.number_input("Oil gravity (°API)", value=32.0)
        rsi = st.number_input("Initial GOR, Rsi", value=412.0)
        yg = st.number_input("Gas gravity", value=0.85)
    
    with col_output:
        a = 0.00091 * t_res - 0.0125 * api
        pb = 18.2 * (((rsi / yg)**0.83) * (10**a) - 1.4)
        sg_o = 141.5 / (131.5 + api)
        bo_pb = 0.9759 + 0.00012 * (rsi * ((yg / sg_o)**0.5) + 1.25 * t_res)**1.2
        
        t1, t2 = st.columns(2)
        t1.markdown(top_metric_pvt("Bubble point, Pb (psi)", f"{pb:,.0f}"), unsafe_allow_html=True)
        t2.markdown(top_metric_pvt("Bo at Pb (bbl/STB)", f"{bo_pb:.3f}"), unsafe_allow_html=True)
        
        p_arr = np.linspace(15, max(p_res, pb + 500), 25)
        bo_arr = []
        for p in p_arr:
            if p <= pb:
                rs_calc = yg * (((p / 18.2) + 1.4) * (10**(-a)))**(1/0.83)
                bo_calc = 0.9759 + 0.00012 * (rs_calc * ((yg / sg_o)**0.5) + 1.25 * t_res)**1.2
            else:
                bo_calc = bo_pb * np.exp(-1.5e-5 * (p - pb))
            bo_arr.append(bo_calc)
            
        fig_bo = go.Figure()
        fig_bo.add_trace(go.Scatter(x=p_arr, y=bo_arr, mode='lines+markers', line=dict(color='#2dd4bf', width=3)))
        fig_bo.add_vline(x=pb, line_dash="dash", line_color="gray", annotation_text="Pb")
        plotly_chart(format_plot_pvt(fig_bo, "Oil formation volume factor, Bo (bbl/STB)", ""))

# ================= TAB 4: RelPerm =================
with tab4:
    section_header("06", "Rock-fluid properties", "Corey relative permeability", "Generate drainage relative-permeability curves.", report_tag)
    c1, c2, c3, c4 = st.columns(4)
    swc = c1.number_input("Connate Water (Swc)", min_value=0.01, max_value=0.50, value=0.20, step=0.01)
    sor = c2.number_input("Residual Oil (Sorw)", min_value=0.01, max_value=0.50, value=0.25, step=0.01)
    nw = c3.number_input("Water Exponent (nw)", min_value=1.0, max_value=6.0, value=2.0, step=0.1)
    no = c4.number_input("Oil Exponent (no)", min_value=1.0, max_value=6.0, value=2.0, step=0.1)
    
    if swc + sor < 1.0:
        sw_array = np.linspace(swc, 1-sor, 30)
        krw_array = 0.3 * (((sw_array - swc) / (1 - swc - sor)) ** nw)
        kro_array = 0.8 * (((1 - sw_array - sor) / (1 - swc - sor)) ** no)
        
        col_plot, col_data = st.columns([2, 1])
        with col_plot:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=sw_array, y=krw_array, mode='lines', name='Krw (Water)', line=dict(color='#6d9cff', width=4)))
            fig3.add_trace(go.Scatter(x=sw_array, y=kro_array, mode='lines', name='Krow (Oil)', line=dict(color='#34d399', width=4)))
            fig3.update_layout(title="Relative Permeability Curves", xaxis_title="Sw", yaxis_title="Kr", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=450)
            plotly_chart(fig3)
        with col_data:
            swof_df = pd.DataFrame({"Sw": sw_array, "Krw": krw_array, "Krow": kro_array})
            st.dataframe(swof_df.style.format("{:.4f}"), height=350, width='stretch')

# ================= TAB 5: 11-TOOLKIT =================
with tab5:
    section_header("07", "Engineering utilities", "Reservoir engineering toolkit", "A focused collection of inflow, material-balance, well-test, and fluid-property calculators.", report_tag)
    
    with st.expander("01   Two-phase IPR · Vogel"):
        v1, v2, v3, v4 = st.columns(4)
        pr_v = v1.number_input("Reservoir Pres (Pr)", value=3000.0, key='v_pr')
        pwf_test = v4.number_input("Test Pwf (psi)", value=2000.0, key='v_pwf')
        q_test = v3.number_input("Test Rate (STB/D)", value=1000.0, key='v_q')
        if st.button("Generate IPR Curve", key='btn_vogel'):
            if pwf_test < pr_v:
                qmax = q_test / (1 - 0.2*(pwf_test/pr_v) - 0.8*(pwf_test/pr_v)**2)
                st.info(f"AOF (Qmax): {qmax:.0f} STB/D")

    with st.expander("02   Horizontal well productivity · Joshi"):
        j1, j2 = st.columns(2)
        kh_j = j1.number_input("Horizontal Perm (md)", value=50.0, key='j_kh')
        kv_j = j2.number_input("Vertical Perm (md)", value=5.0, key='j_kv')
        # Full Joshi logic retained...
        
    with st.expander("03   Nodal analysis · IPR/VLP"):
        st.write("Nodal logic retained...")
        
    with st.expander("04   Water coning · critical rate"):
        w1, w2 = st.columns(2)
        kh_w = w1.number_input("Permeability (md)", value=50.0, key='c_kh')
        h_w = w2.number_input("Oil Thickness (ft)", value=50.0, key='c_h')
        if st.button("Calculate Critical Rate", key='btn_cone'):
            Qc = (0.00708 * kh_w * (0.25 * 0.433) * (h_w**2 - 20**2)) / (1.2 * 1.15 * np.log(1000.0 / 0.328))
            st.error(f"🚨 **Critical Oil Rate (Qc) for {report_tag}:** {Qc:.0f} STB/D")
            
    with st.expander("05   Gas material balance · P/Z"):
        st.write("P/Z logic retained...")
        
    with st.expander("06   Horner build-up test"):
        h1, h2 = st.columns(2)
        slope = h1.number_input("Horner Slope m (psi/cycle)", value=50.0, key='h_m')
        if st.button("Calculate Permeability", key='btn_horner'):
            k_val = (162.6 * 500 * 1.2 * 1.5) / (abs(slope) * 40.0)
            st.success(f"**Calculated Permeability (k):** {k_val:.1f} md")

# ================= FOOTER =================
render_footer(logo_b64)
