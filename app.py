import base64
import io
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from scipy.optimize import curve_fit
import streamlit as st

try:
    import lasio
    LASIO_AVAILABLE = True
except ImportError:
    LASIO_AVAILABLE = False

try:
    from sklearn.cluster import KMeans
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import r2_score
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

APP_ROOT = Path(__file__).resolve().parent
st.set_page_config(
    page_title="Sirte Reservoir Atlas | أطلس سرت للمكامن",
    page_icon=str(APP_ROOT / "logo.png") if (APP_ROOT / "logo.png").exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Session, language and theme
# -----------------------------------------------------------------------------
st.session_state.setdefault("language", "English")
st.session_state.setdefault("theme", "Dark")
st.session_state.setdefault("production_df", None)
st.session_state.setdefault("production_name", "")
st.session_state.setdefault("log_df", None)
st.session_state.setdefault("log_name", "")

with st.sidebar:
    st.markdown('<div class="settings-label">INTERFACE / الواجهة</div>', unsafe_allow_html=True)
    selected_language = st.selectbox("Language / اللغة", ["English", "العربية"], key="language")
    selected_theme = st.radio("Theme / المظهر", ["Dark", "Light"], horizontal=True, key="theme")

LANG = "ar" if selected_language == "العربية" else "en"
DARK = selected_theme == "Dark"


def L(english: str, arabic: str) -> str:
    return arabic if LANG == "ar" else english


def run_module(key: str, label: str) -> bool:
    """Persist the first run so results remain visible on later input changes."""
    state_key = f"ran_{key}"
    st.session_state.setdefault(state_key, False)
    if st.button(label, key=f"run_{key}", type="primary", width="stretch"):
        st.session_state[state_key] = True
    return bool(st.session_state[state_key])


# -----------------------------------------------------------------------------
# Visual system — dark/light and RTL/LTR
# -----------------------------------------------------------------------------
COLORS = {
    "bg": "#070d17" if DARK else "#f1f5fa",
    "surface": "rgba(14,25,42,.90)" if DARK else "rgba(255,255,255,.92)",
    "surface2": "#101e31" if DARK else "#f7f9fc",
    "text": "#edf3fb" if DARK else "#14243a",
    "soft": "#b7c5d6" if DARK else "#42556e",
    "muted": "#8092a9" if DARK else "#73849a",
    "border": "rgba(148,163,184,.15)" if DARK else "rgba(30,55,85,.12)",
    "input": "#0a1423" if DARK else "#f8fbff",
    "grid": "rgba(148,163,184,.10)" if DARK else "rgba(70,95,125,.12)",
    "blue": "#6d9cff" if DARK else "#4b7bec",
    "green": "#34d399" if DARK else "#159a72",
    "teal": "#2dd4bf" if DARK else "#0ea894",
    "amber": "#fbbf24" if DARK else "#c68a12",
    "rose": "#fb7185" if DARK else "#d9526c",
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');
:root {{ --bg:{COLORS['bg']};--surface:{COLORS['surface']};--surface2:{COLORS['surface2']};--text:{COLORS['text']};--soft:{COLORS['soft']};--muted:{COLORS['muted']};--border:{COLORS['border']};--input:{COLORS['input']};--blue:{COLORS['blue']}; }}
html,body,[class*="css"] {{ font-family:'Inter','Segoe UI',Tahoma,Arial,sans-serif; }}
html {{ direction:{'rtl' if LANG == 'ar' else 'ltr'};scroll-behavior:smooth; }}
[data-testid="stAppViewContainer"] {{ color:var(--text);background:radial-gradient(ellipse 70% 38% at 5% -5%,rgba(75,123,236,.13),transparent 70%),radial-gradient(ellipse 45% 30% at 100% 0%,rgba(45,212,191,.06),transparent 70%),var(--bg); }}
[data-testid="stHeader"] {{ background:{'rgba(7,13,23,.78)' if DARK else 'rgba(250,252,255,.82)'};backdrop-filter:blur(18px); }}
[data-testid="stDecoration"] {{ height:2px;background:linear-gradient(90deg,#2dd4bf,#5b8cff,#a78bfa); }}
[data-testid="stMainBlockContainer"] {{ max-width:1640px;padding:1.5rem 2.1rem 4rem;direction:{'rtl' if LANG == 'ar' else 'ltr'}; }}
[data-testid="stSidebar"] {{ background:{'#080f1b' if DARK else '#f8fbff'};border-inline-end:1px solid var(--border); }}
[data-testid="stSidebar"]>div:first-child {{ padding:1rem .85rem 2rem;direction:{'rtl' if LANG == 'ar' else 'ltr'}; }}
h1,h2,h3,h4,h5,h6,p,label,.stMarkdown {{ color:var(--text); }}
h1,h2,h3,h4 {{ letter-spacing:-.025em; }}
.sr-brand {{ display:flex;align-items:center;gap:12px;padding:5px 5px 18px;border-bottom:1px solid var(--border);margin-bottom:14px; }}
.sr-brand-logo,.sr-hero-logo {{ display:grid;place-items:center;background:linear-gradient(145deg,#fff,#eaf0fa);border:1px solid rgba(255,255,255,.55);box-shadow:0 12px 28px rgba(0,0,0,.18); }}
.sr-brand-logo {{ width:48px;height:48px;border-radius:12px;flex:0 0 auto; }}
.sr-brand-logo img {{ width:38px;height:38px;object-fit:contain; }}
.sr-brand strong {{ display:block;font-size:13px;letter-spacing:.13em; }}
.sr-brand span {{ display:block;color:var(--muted);font-size:9px;margin-top:4px; }}
.settings-label {{ color:var(--muted);font-size:8px;font-weight:700;letter-spacing:.13em;margin:5px 0 9px; }}
.sr-hero {{ position:relative;isolation:isolate;overflow:hidden;padding:26px 28px 0;margin-bottom:18px;background:linear-gradient(118deg,rgba(20,40,67,.98),rgba(9,23,41,.99));border:1px solid rgba(148,173,211,.22);border-radius:21px;box-shadow:0 20px 55px rgba(0,0,0,.16); }}
.sr-hero:before {{ position:absolute;z-index:-1;inset:0;content:'';opacity:.18;background-image:linear-gradient(rgba(139,174,238,.14) 1px,transparent 1px),linear-gradient(90deg,rgba(139,174,238,.14) 1px,transparent 1px);background-size:34px 34px;mask-image:linear-gradient(100deg,transparent,#000); }}
.sr-hero-main {{ display:flex;align-items:center;gap:18px; }}
.sr-hero-logo {{ width:78px;height:78px;border-radius:20px;flex:0 0 auto; }}
.sr-hero-logo img {{ width:63px;height:63px;object-fit:contain; }}
.sr-eyebrow {{ display:flex;align-items:center;gap:8px;color:#91b5f5;font-size:9px;font-weight:700;letter-spacing:.1em;text-transform:uppercase; }}
.sr-eyebrow i {{ width:6px;height:6px;background:#34d399;border-radius:50%;box-shadow:0 0 0 4px rgba(52,211,153,.12); }}
.sr-hero h1 {{ color:#f4f8fd;font-size:clamp(27px,2.7vw,40px);margin:7px 0 0;line-height:1.2; }}
.sr-hero h1 span {{ color:#8fb5ff;font-weight:500; }}
.sr-hero p {{ color:#93a7bf;font-size:11px;line-height:1.75;margin:8px 0 0; }}
.sr-hero-footer {{ display:flex;align-items:center;justify-content:space-between;margin-top:23px;padding:14px 0;border-top:1px solid rgba(148,163,184,.13); }}
.sr-stats {{ display:flex;align-items:center; }}
.sr-stat {{ display:flex;align-items:center;gap:9px;padding:0 22px;border-inline-end:1px solid rgba(148,163,184,.13); }}
.sr-stat:first-child {{ padding-inline-start:0; }}
.sr-stat:last-child {{ border:0; }}
.sr-stat strong {{ color:#e6eef9;font-family:'JetBrains Mono',monospace;font-size:15px; }}
.sr-stat span,.sr-project {{ color:#8295ac;font-size:9px; }}
.sr-project {{ max-width:340px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap; }}
.section-head {{ display:flex;align-items:flex-end;justify-content:space-between;gap:20px;margin:1.35rem 0 1.1rem;padding-bottom:16px;border-bottom:1px solid var(--border); }}
.section-kicker {{ color:var(--blue);font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.1em;text-transform:uppercase;margin-bottom:6px; }}
.section-head h2 {{ font-size:24px;margin:0;line-height:1.35; }}
.section-head p {{ color:var(--muted);font-size:11px;line-height:1.75;margin:7px 0 0;max-width:850px; }}
.live-badge {{ display:inline-flex;align-items:center;gap:7px;padding:7px 10px;color:{COLORS['green']};background:rgba(52,211,153,.07);border:1px solid rgba(52,211,153,.18);border-radius:99px;font-size:9px;white-space:nowrap; }}
.live-badge i {{ width:5px;height:5px;background:{COLORS['green']};border-radius:50%; }}
.metric-card {{ --accent:{COLORS['blue']};position:relative;min-height:104px;padding:15px 16px;margin-bottom:12px;overflow:hidden;background:var(--surface);border:1px solid var(--border);border-radius:13px;box-shadow:0 10px 26px rgba(0,0,0,.08); }}
.metric-card:before {{ position:absolute;top:0;right:0;left:0;height:2px;content:'';background:linear-gradient(90deg,var(--accent),transparent 82%); }}
.metric-label {{ display:flex;align-items:center;justify-content:space-between;gap:7px;color:var(--muted);font-size:8px;font-weight:650;letter-spacing:.07em;text-transform:uppercase;white-space:nowrap;overflow:hidden;text-overflow:ellipsis; }}
.metric-label i {{ flex:0 0 auto;width:6px;height:6px;background:var(--accent);border-radius:50%;box-shadow:0 0 0 4px color-mix(in srgb,var(--accent) 10%,transparent); }}
.metric-value {{ margin-top:16px;color:var(--text);font-family:'JetBrains Mono',monospace;font-size:clamp(19px,1.8vw,25px);font-weight:600;letter-spacing:-.05em; }}
.metric-value small {{ color:var(--muted);font-family:'Inter',sans-serif;font-size:8px;letter-spacing:0;margin-inline-start:5px; }}
.panel {{ padding:15px 16px;margin:8px 0 15px;background:var(--surface);border:1px solid var(--border);border-radius:13px; }}
.panel-title {{ color:var(--soft);font-size:11px;font-weight:650;margin-bottom:10px; }}
.subsection {{ display:flex;align-items:center;gap:8px;margin:18px 0 10px;font-size:12px;font-weight:650; }}
.subsection:before {{ width:3px;height:14px;content:'';background:var(--blue);border-radius:5px; }}
.empty {{ padding:38px 24px;margin:18px 0;text-align:center;background:radial-gradient(ellipse 55% 70% at 50% 0%,rgba(91,140,255,.08),transparent),var(--surface);border:1px dashed var(--border);border-radius:15px; }}
.empty h3 {{ font-size:18px;margin:8px 0; }}
.empty p {{ color:var(--muted);font-size:11px;line-height:1.8;max-width:600px;margin:0 auto; }}
.upload-help {{ color:var(--muted);font-size:9px;line-height:1.7; }}
.run-hint {{ color:var(--muted);font-size:9px;margin:7px 0 12px; }}
[data-testid="stPlotlyChart"] {{ padding:6px;background:var(--surface);border:1px solid var(--border);border-radius:14px;overflow:hidden; }}
[data-testid="stDataFrame"],[data-testid="stTable"] {{ border:1px solid var(--border);border-radius:11px;overflow:hidden; }}
[data-testid="stFileUploaderDropzone"] {{ background:var(--input);border:1px dashed var(--border);border-radius:11px;padding:17px 12px; }}
[data-testid="stExpander"] {{ background:var(--surface);border:1px solid var(--border);border-radius:12px;margin-bottom:9px; }}
[data-testid="stExpander"] details {{ border:0; }}
[data-testid="stExpander"] summary {{ color:var(--soft);font-size:11px;font-weight:600; }}
.stTextInput input,.stNumberInput input,[data-testid="stSelectbox"] [data-baseweb="select"]>div {{ min-height:39px;color:var(--text);background:var(--input);border:1px solid var(--border);border-radius:9px;font-size:11px; }}
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button {{ min-height:39px;color:#f7faff;background:linear-gradient(180deg,#6d9cff,#4b7bec);border:1px solid rgba(151,181,255,.3);border-radius:9px;font-size:10px;font-weight:650;box-shadow:0 6px 17px rgba(40,88,183,.16); }}
.stButton>button:hover,.stDownloadButton>button:hover {{ transform:translateY(-1px);border-color:#9db9ff; }}
.stTabs [role="tablist"] {{ position:sticky;z-index:40;top:2.8rem;gap:4px;padding:5px;background:{'rgba(8,15,27,.92)' if DARK else 'rgba(250,252,255,.93)'};border:1px solid var(--border);border-radius:12px;backdrop-filter:blur(16px);overflow-x:auto; }}
.stTabs [role="tab"] {{ height:auto;padding:10px 13px;color:var(--muted);border:0;border-radius:8px;font-size:10px;font-weight:600;white-space:nowrap; }}
.stTabs [role="tab"][aria-selected="true"] {{ color:var(--text);background:rgba(91,140,255,.15);box-shadow:inset 0 0 0 1px rgba(121,165,255,.2); }}
.stTabs [role="tablist"] [data-baseweb="tab-highlight"],.stTabs [role="tablist"] [data-baseweb="tab-border"] {{ display:none; }}
.sr-footer {{ display:flex;align-items:center;justify-content:center;gap:9px;margin-top:35px;padding:24px 8px;color:var(--muted);border-top:1px solid var(--border);font-size:9px;text-align:center; }}
.sr-footer img {{ width:22px;height:22px;object-fit:contain; }}
[data-testid="stAlert"] {{ background:var(--surface);border:1px solid var(--border);border-radius:10px; }}
::-webkit-scrollbar {{ width:8px;height:8px; }}
::-webkit-scrollbar-thumb {{ background:var(--border);border-radius:10px; }}
@media(max-width:760px) {{ [data-testid="stMainBlockContainer"]{{padding:.8rem .7rem 3rem;}}.sr-hero{{padding:19px 17px 0;}}.sr-hero-logo{{width:55px;height:55px;}}.sr-hero-logo img{{width:44px;height:44px;}}.sr-hero h1{{font-size:24px;}}.sr-project{{display:none;}}.sr-stat{{padding:0 10px;}}.section-head h2{{font-size:20px;}} }}
@media(prefers-reduced-motion:reduce) {{ *{{animation-duration:.01ms!important;transition-duration:.01ms!important;}}html{{scroll-behavior:auto;}} }}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Shared components and Plotly theme
# -----------------------------------------------------------------------------

def logo_b64() -> str:
    try:
        return base64.b64encode((APP_ROOT / "logo.png").read_bytes()).decode()
    except OSError:
        return ""


LOGO_B64 = logo_b64()


def logo_img(size: int) -> str:
    if LOGO_B64:
        return f'<img src="data:image/png;base64,{LOGO_B64}" width="{size}" height="{size}" alt="Sirte Oil Company">'
    return '<strong style="color:#2458b8;font-size:11px">SIRTE</strong>'


def metric_card(title: str, value: str | float, unit: str = "", accent: str = "#6d9cff") -> str:
    return f'<div class="metric-card" style="--accent:{accent}"><div class="metric-label">{escape(str(title))}<i></i></div><div class="metric-value">{escape(str(value))}<small>{escape(unit)}</small></div></div>'


def show_metrics(items: list[tuple[str, str, str, str]]) -> None:
    columns = st.columns(len(items))
    for column, (title, value, unit, accent) in zip(columns, items):
        column.markdown(metric_card(title, value, unit, accent), unsafe_allow_html=True)


def section_header(number: str, title: str, description: str, badge: str | None = None) -> None:
    badge_html = f'<span class="live-badge"><i></i>{escape(badge)}</span>' if badge else ""
    st.markdown(f'<div class="section-head"><div><div class="section-kicker">{escape(number)} · Sirte Reservoir Atlas</div><h2>{escape(title)}</h2><p>{escape(description)}</p></div>{badge_html}</div>', unsafe_allow_html=True)


def subsection(title: str) -> None:
    st.markdown(f'<div class="subsection">{escape(title)}</div>', unsafe_allow_html=True)


def empty_state(title: str, description: str) -> None:
    st.markdown(f'<div class="empty"><h3>{escape(title)}</h3><p>{escape(description)}</p></div>', unsafe_allow_html=True)


def configure_plotly() -> None:
    template = go.layout.Template(layout=go.Layout(
        font=dict(family="Inter, Segoe UI, sans-serif", size=11, color=COLORS["muted"]),
        colorway=[COLORS["blue"], COLORS["green"], COLORS["amber"], COLORS["rose"], "#a78bfa", "#22d3ee"],
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=58, r=32, t=65, b=50),
        hoverlabel=dict(bgcolor=COLORS["surface2"], font=dict(color=COLORS["text"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=9)),
        xaxis=dict(gridcolor=COLORS["grid"], zeroline=False, tickfont=dict(size=9)),
        yaxis=dict(gridcolor=COLORS["grid"], zeroline=False, tickfont=dict(size=9)),
    ))
    pio.templates["sirte_custom"] = template


configure_plotly()
PLOT_CONFIG = {"displaylogo": False, "responsive": True, "toImageButtonOptions": {"filename": "sirte_reservoir_plot", "scale": 2}}


def plotly_chart(fig: go.Figure, height: int | None = None) -> None:
    fig.update_layout(template="sirte_custom")
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, config=PLOT_CONFIG, width="stretch", theme=None)


def download_csv(label: str, frame: pd.DataFrame, filename: str, key: str) -> None:
    st.download_button(label, data=frame.to_csv(index=False).encode("utf-8-sig"), file_name=filename, mime="text/csv", key=key)


# -----------------------------------------------------------------------------
# Data readers and demonstration data
# -----------------------------------------------------------------------------

def smart_read_ofm(uploaded_file) -> pd.DataFrame | None:
    try:
        uploaded_file.seek(0)
        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        df.dropna(how="all", inplace=True)
        df.dropna(how="all", axis=1, inplace=True)
        df.reset_index(drop=True, inplace=True)
        header_idx = -1
        for i in range(min(15, len(df))):
            row_values = [str(value).lower() for value in df.iloc[i].values]
            if any(key in value for value in row_values for key in ["date", "oil", "rate", "qo", "time", "stb"]):
                header_idx = i
                break
        if header_idx != -1:
            df.columns = df.iloc[header_idx]
            df = df.iloc[header_idx + 1:]
            df.reset_index(drop=True, inplace=True)
        return df.loc[:, df.columns.notna()]
    except Exception as exc:
        st.error(f"{L('Could not read production data', 'تعذر قراءة بيانات الإنتاج')}: {exc}")
        return None


def read_log_data(uploaded_file) -> pd.DataFrame | None:
    try:
        uploaded_file.seek(0)
        name = uploaded_file.name.lower()
        if name.endswith(".las"):
            if not LASIO_AVAILABLE:
                st.error(L("Install lasio to read LAS files.", "ثبّت مكتبة lasio لقراءة ملفات LAS."))
                return None
            text = uploaded_file.read().decode("utf-8", errors="replace")
            return lasio.read(text).df().reset_index()
        if name.endswith(".csv"):
            return pd.read_csv(uploaded_file)
        if name.endswith((".xls", ".xlsx")):
            return pd.read_excel(uploaded_file)
        return None
    except Exception as exc:
        st.error(f"{L('Could not read well log', 'تعذر قراءة المجس البئري')}: {exc}")
        return None


def demo_production() -> pd.DataFrame:
    rows = []
    for index in range(540):
        date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=index)
        oil = max(40, 1520 * np.exp(-0.0019 * index) * (1 + .025 * np.sin(index / 23)) + 16 * np.sin(index / 9))
        water = 155 + .31 * index + 12 * np.sin(index / 17)
        gas = oil * (.43 + index / 4500)
        rows.append([date, 0 if index % 97 == 0 else 1.5 if index % 61 == 0 else 24, oil, water, gas])
    return pd.DataFrame(rows, columns=["Date", "On-Stream Hrs", "Oil Rate (STB/D)", "Water Rate (STB/D)", "Gas Rate (Mscf/D)"])


def demo_log() -> pd.DataFrame:
    rows = []
    for index in range(400):
        depth = 3000 + index * .5
        gr = max(12, 35 + 27 * np.sin(index / 29) + 12 * np.sin(index / 7))
        clean = np.clip((95 - gr) / 80, 0, 1)
        rows.append([depth, gr, max(.4, 2.2 + clean * 34 + 8 * np.sin(index / 18)), 2.68 - clean * .38 + .025 * np.sin(index / 11), .055 + clean * .19 + .012 * np.cos(index / 15), 60 + clean * 34])
    return pd.DataFrame(rows, columns=["DEPTH", "GR", "RT", "RHOB", "NPHI", "DT"])


def production_upload(key: str) -> None:
    left, right = st.columns([2, 1])
    with left:
        file = st.file_uploader(L("Upload production file (OFM)", "تحميل ملف بيانات الإنتاج (OFM)"), type=["csv", "xlsx", "xls"], key=key)
        if file is not None:
            data = smart_read_ofm(file)
            if data is not None and not data.empty:
                st.session_state.production_df = data
                st.session_state.production_name = file.name
    with right:
        template = pd.DataFrame({"Date": ["2026-01-01", "2026-01-02"], "On-Stream Hrs": [24, 24], "Oil Rate (STB/D)": [1500, 1485.5], "Water Rate (STB/D)": [200, 210], "Gas Rate (Mscf/D)": [500, 495]})
        download_csv(L("Download production template", "تنزيل قالب الإنتاج"), template, "Production_Template.csv", f"template_{key}")
        if st.button(L("Load demonstration production", "تحميل بيانات إنتاج توضيحية"), key=f"demo_{key}", width="stretch"):
            st.session_state.production_df = demo_production()
            st.session_state.production_name = "Sirte_Demo_Production.csv"
        st.caption(L("CSV, XLSX, XLS · data remains in your Streamlit session", "CSV وXLSX وXLS · تبقى البيانات في جلسة Streamlit"))


def log_upload(key: str) -> None:
    left, right = st.columns([2, 1])
    with left:
        file = st.file_uploader(L("Upload well log (LAS, CSV, Excel)", "تحميل المجس البئري (LAS أو CSV أو Excel)"), type=["las", "csv", "xlsx", "xls"], key=key)
        if file is not None:
            data = read_log_data(file)
            if data is not None and not data.empty:
                st.session_state.log_df = data
                st.session_state.log_name = file.name
    with right:
        template = pd.DataFrame({"DEPTH": [3000, 3000.5], "GR": [45.2, 46.1], "RT": [10.5, 11.2], "RHOB": [2.25, 2.26], "NPHI": [.15, .14], "DT": [72, 71.5]})
        download_csv(L("Download log template", "تنزيل قالب المجس"), template, "WellLog_Template.csv", f"template_{key}")
        if st.button(L("Load demonstration well log", "تحميل مجس بئري توضيحي"), key=f"demo_{key}", width="stretch"):
            st.session_state.log_df = demo_log()
            st.session_state.log_name = "Sirte_Demo_WellLog.las"
        st.caption(L("Standard curves are mapped automatically", "يتم ربط المنحنيات القياسية تلقائيًا"))


def auto_index(columns: list[str], patterns: list[str]) -> int:
    for index, column in enumerate(columns):
        if any(pattern in str(column).lower() for pattern in patterns):
            return index + 1
    return 0


# -----------------------------------------------------------------------------
# Production QC and surveillance — original equations retained
# -----------------------------------------------------------------------------

def hampel_filter(series: pd.Series, window: int = 15, k: float = 4.0) -> pd.Series:
    med = series.rolling(window, center=True, min_periods=5).median()
    mad = (series - med).abs().rolling(window, center=True, min_periods=5).median()
    sigma = 1.4826 * mad.clip(lower=series.abs().median() * .01)
    return (series - med).abs() > k * sigma


def perform_data_qc(df: pd.DataFrame, date_col: str, hrs_col: str, oil_col: str, water_col: str, gas_col: str, min_hrs: float = 2, max_hrs: float = 24):
    df = df.copy()
    for col in [hrs_col, oil_col, water_col, gas_col]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).set_index(date_col, drop=False)
    total_days = len(df)
    df["shut_in"] = df[hrs_col] == 0
    df["partial_lt_min"] = (df[hrs_col] > 0) & (df[hrs_col] < min_hrs)
    df["hrs_gt_24"] = df[hrs_col] > max_hrs
    df["neg_volume"] = (df[[oil_col, water_col, gas_col]] < 0).any(axis=1)
    valid_mask = (df[hrs_col] > min_hrs) & (df[oil_col] > 0) & ~df["neg_volume"]
    valid = df[valid_mask].copy()
    audit = {"total": total_days, "shut": int(df["shut_in"].sum()), "partial": int(df["partial_lt_min"].sum()), "negative": int(df["neg_volume"].sum()), "over24": int(df["hrs_gt_24"].sum()), "valid": len(valid)}
    return valid, audit


def calculate_surveillance_metrics(df: pd.DataFrame, hrs_col: str, oil_col: str, water_col: str, gas_col: str):
    p = df.copy()
    h = p[hrs_col].clip(upper=24)
    p["q_o"] = p[oil_col] / h * 24
    p["q_w"] = p[water_col] / h * 24
    p["q_g"] = p[gas_col] / h * 24
    p["WC"] = p["q_w"] / (p["q_o"] + p["q_w"].replace(0, 1e-9))
    p["WOR"] = p["q_w"] / p["q_o"].replace(0, 1e-9)
    p["GOR"] = p["q_g"] / p["q_o"].replace(0, 1e-9)
    p["Np"] = p[oil_col].cumsum()
    p["out_GOR"] = hampel_filter(p["GOR"])
    p["out_WC"] = hampel_filter(p["WC"])
    sm = p[["q_o", "q_w", "WC", "WOR", "GOR"]].rolling("30D", center=True, min_periods=5).median()
    return p, sm


def surveillance_dashboard(p: pd.DataFrame, sm: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=2, cols=2, subplot_titles=(L("Normalized oil rate", "معدل الزيت بعد التوحيد اليومي"), L("Water cut & water–oil ratio", "القطع المائي ونسبة الماء إلى الزيت"), L("Gas–oil ratio", "نسبة الغاز إلى الزيت"), L("Cumulative oil, Np", "الإنتاج التراكمي للزيت Np")), vertical_spacing=.16, horizontal_spacing=.11, specs=[[{"secondary_y": False}, {"secondary_y": True}], [{"secondary_y": False}, {"secondary_y": False}]])
    fig.add_trace(go.Scatter(x=p.index, y=p["q_o"], mode="markers", name=L("Daily oil", "الزيت اليومي"), marker=dict(color="#8494aa", size=4, opacity=.45)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm["q_o"], mode="lines", name=L("Oil 30-day median", "وسيط الزيت 30 يومًا"), line=dict(color=COLORS["green"], width=2.5)), row=1, col=1)
    fig.update_yaxes(type="log", title_text="STB/D", row=1, col=1)

    # WC and WOR both have explicit traces, explicit percent units and valid positive WOR filtering.
    fig.add_trace(go.Scatter(x=p.index, y=p["WC"] * 100, mode="markers", name=L("Daily WC (%)", "القطع المائي اليومي (%)"), marker=dict(color="#8494aa", size=4, opacity=.42)), row=1, col=2, secondary_y=False)
    fig.add_trace(go.Scatter(x=sm.index, y=sm["WC"] * 100, mode="lines", name=L("WC 30-day median (%)", "وسيط القطع المائي 30 يومًا (%)"), line=dict(color=COLORS["blue"], width=2.6)), row=1, col=2, secondary_y=False)
    positive_wor = p["WOR"] > 0
    fig.add_trace(go.Scatter(x=p.index[positive_wor], y=p.loc[positive_wor, "WOR"], mode="markers", name=L("Daily WOR", "نسبة الماء إلى الزيت اليومية"), marker=dict(color=COLORS["rose"], size=3, opacity=.25)), row=1, col=2, secondary_y=True)
    positive_trend = sm["WOR"] > 0
    fig.add_trace(go.Scatter(x=sm.index[positive_trend], y=sm.loc[positive_trend, "WOR"], mode="lines", name=L("WOR 30-day median", "وسيط نسبة الماء إلى الزيت 30 يومًا"), line=dict(color=COLORS["rose"], width=2, dash="dash")), row=1, col=2, secondary_y=True)
    fig.update_yaxes(title_text=L("Water cut (%)", "القطع المائي (%)"), range=[0, 105], row=1, col=2, secondary_y=False)
    fig.update_yaxes(type="log", title_text="WOR (bbl/STB)", row=1, col=2, secondary_y=True)

    fig.add_trace(go.Scatter(x=p.index, y=p["GOR"], mode="markers", name="GOR", marker=dict(color="#8494aa", size=4, opacity=.45)), row=2, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm["GOR"], mode="lines", name=L("GOR 30-day median", "وسيط GOR لـ30 يومًا"), line=dict(color=COLORS["amber"], width=2.5)), row=2, col=1)
    outliers = p[p["out_GOR"]]
    fig.add_trace(go.Scatter(x=outliers.index, y=outliers["GOR"], mode="markers", name=L("GOR outliers", "قيم GOR الشاذة"), marker=dict(color=COLORS["rose"], symbol="x", size=6)), row=2, col=1)
    fig.add_trace(go.Scatter(x=p.index, y=p["Np"], mode="lines", name="Np", line=dict(color=COLORS["blue"], width=2.2), fill="tozeroy"), row=2, col=2)
    fig.update_layout(height=730, hovermode="x unified", showlegend=True)
    return fig


# -----------------------------------------------------------------------------
# Arps decline — original equation and bounds
# -----------------------------------------------------------------------------

def arps_equation(t, qi, b, di):
    b = np.maximum(b, .001)
    return qi / ((1 + b * di * t) ** (1 / b))


# -----------------------------------------------------------------------------
# Sidebar project data
# -----------------------------------------------------------------------------
st.sidebar.markdown(f'<div class="sr-brand"><div class="sr-brand-logo">{logo_img(38)}</div><div><strong>SIRTE</strong><span>{L("Reservoir Atlas · V2.0", "أطلس سرت للمكامن · V2.0")}</span></div></div>', unsafe_allow_html=True)
with st.sidebar.expander(L("01  Project setup", "01  إعداد المشروع"), expanded=True):
    field_name = st.text_input(L("Field name", "اسم الحقل"), placeholder=L("e.g. Nasser Field", "مثال: حقل الناصر"))
    well_name = st.text_input(L("Well name", "اسم البئر"), placeholder=L("e.g. N-01", "مثال: ن-01"))
with st.sidebar.expander(L("02  Economics", "02  الاقتصاديات"), expanded=True):
    oil_price = st.number_input(L("Oil price ($/bbl)", "سعر الزيت ($/برميل)"), value=65.0, min_value=.01)
    opex_monthly = st.number_input(L("Well OPEX ($/month)", "تكلفة تشغيل البئر ($/شهر)"), value=15000.0, min_value=0.0)
    economic_limit = (opex_monthly / oil_price) / 30.4 if oil_price > 0 else 0
    st.info(f"{L('Economic limit', 'الحد الاقتصادي للإنتاج')}: **{economic_limit:.2f} STB/D**")
report_tag = " | ".join(filter(None, [f"{L('Field', 'حقل')}: {field_name}" if field_name else "", f"{L('Well', 'بئر')}: {well_name}" if well_name else ""])) or L("Project Data", "بيانات المشروع")

st.markdown(f'''<section class="sr-hero"><div class="sr-hero-main"><div class="sr-hero-logo">{logo_img(63)}</div><div><div class="sr-eyebrow"><i></i>{L("Sirte Oil Company · Integrated reservoir engineering", "شركة سرت لإنتاج وتصنيع النفط والغاز · هندسة المكامن المتكاملة")}</div><h1>{L("Sirte Reservoir <span>Atlas</span>", "أطلس سرت <span>للمكامن</span>")}</h1><p>{L("Formation evaluation, production surveillance, forecasting, and reservoir-fluid analysis in one interactive workspace.", "تقييم التكوينات، ومراقبة أداء الآبار، وتوقّع الإنتاج، وتحليل موائع المكامن في بيئة عمل تفاعلية واحدة.")}</p></div></div><div class="sr-hero-footer"><div class="sr-stats"><div class="sr-stat"><strong>07</strong><span>{L("Workspaces", "مساحات عمل")}</span></div><div class="sr-stat"><strong>11</strong><span>{L("RE tools", "أداة مكمنية")}</span></div><div class="sr-stat"><strong>02</strong><span>{L("Languages", "لغتان")}</span></div><div class="sr-stat"><strong>AI</strong><span>{L("Assisted analysis", "تحليل مساند")}</span></div></div><div class="sr-project">{escape(report_tag)}</div></div></section>''', unsafe_allow_html=True)

TABS = st.tabs([
    L("01  Data QC", "01  جودة بيانات الإنتاج"),
    L("02  Petrophysics", "02  البتروفيزياء"),
    L("03  Decline Curve", "03  منحنى التناقص"),
    L("04  Monte Carlo", "04  مونت كارلو"),
    L("05  PVT Studio", "05  استوديو PVT"),
    L("06  RelPerm", "06  النفاذية النسبية"),
    L("07  RE Toolkit", "07  عدة هندسة المكامن"),
])

# =============================================================================
# 01 — Production QC
# =============================================================================
with TABS[0]:
    section_header("01", L("Production surveillance & data QC", "مراقبة أداء الإنتاج وضبط جودته"), L("Map OFM columns, validate producing hours, and monitor normalized oil, water cut, WOR, GOR and cumulative production.", "ربط أعمدة بيانات التشغيل والإنتاج، والتحقق من ساعات الضخ، ومراقبة الزيت والقطع المائي ونسبة الماء إلى الزيت وGOR والإنتاج التراكمي."), L("Run-to-calculate diagnostics", "تشخيص عند التشغيل"))
    production_upload("qc_upload")
    df_qc = st.session_state.production_df
    if df_qc is None or df_qc.empty:
        empty_state(L("Start with production data", "ابدأ بتحميل بيانات الإنتاج"), L("Upload an OFM export above or load demonstration data.", "حمّل ملف التشغيل والإنتاج أعلاه أو استخدم البيانات التوضيحية."))
    else:
        st.caption(f"{L('Active file', 'الملف النشط')}: {st.session_state.production_name} · {len(df_qc):,} {L('rows', 'صف')}")
        raw_columns = [str(column) for column in df_qc.columns]
        options = ["None"] + raw_columns
        c1, c2, c3 = st.columns(3)
        date_col = c1.selectbox(L("Production date", "تاريخ الإنتاج"), options, index=auto_index(raw_columns, ["date", "time", "month", "year"]), key="qc_date")
        hrs_col = c2.selectbox(L("On-stream hours (optional)", "ساعات التشغيل (اختياري)"), options, index=auto_index(raw_columns, ["hour", "hrs", "on_stream", "uptime", "days"]), key="qc_hours")
        oil_col = c3.selectbox(L("Oil rate", "معدل الزيت"), options, index=auto_index(raw_columns, ["oil", "qo", "stb"]), key="qc_oil")
        c4, c5 = st.columns(2)
        water_col = c4.selectbox(L("Water rate (optional)", "معدل الماء (اختياري)"), options, index=auto_index(raw_columns, ["water", "qw", "wat"]), key="qc_water")
        gas_col = c5.selectbox(L("Gas rate (optional)", "معدل الغاز (اختياري)"), options, index=auto_index(raw_columns, ["gas", "qg", "mcf"]), key="qc_gas")
        if run_module("qc", L("Run QC & diagnostics", "تشغيل فحص الجودة والتشخيص")):
            if date_col == "None" or oil_col == "None":
                st.error(L("Map production date and oil rate.", "اربط تاريخ الإنتاج ومعدل الزيت."))
            else:
                work = df_qc.copy()
                work.columns = raw_columns
                hrs_col = "__hours" if hrs_col == "None" else hrs_col
                water_col = "__water" if water_col == "None" else water_col
                gas_col = "__gas" if gas_col == "None" else gas_col
                if hrs_col == "__hours": work[hrs_col] = 24
                if water_col == "__water": work[water_col] = 0
                if gas_col == "__gas": work[gas_col] = 0
                valid, audit = perform_data_qc(work, date_col, hrs_col, oil_col, water_col, gas_col)
                show_metrics([
                    (L("Calendar records", "السجلات اليومية"), f"{audit['total']:,}", "", "#a78bfa"),
                    (L("Shut-in days", "أيام الإغلاق"), f"{audit['shut']:,}", "", COLORS["rose"]),
                    (L("Screened records", "السجلات المستبعدة"), f"{audit['partial'] + audit['negative']:,}", "", COLORS["amber"]),
                    (L("Valid producing days", "أيام الإنتاج الصالحة"), f"{audit['valid']:,}", "", COLORS["green"]),
                    (L("Hours above 24", "ساعات تتجاوز 24"), f"{audit['over24']:,}", "", "#22d3ee"),
                ])
                if valid.empty:
                    st.error(L("No valid producing records remain after QC.", "لا توجد سجلات إنتاج صالحة بعد فحص الجودة."))
                else:
                    p, sm = calculate_surveillance_metrics(valid, hrs_col, oil_col, water_col, gas_col)
                    plotly_chart(surveillance_dashboard(p, sm))
                    export = p.reset_index(drop=True)[["q_o", "q_w", "q_g", "WC", "WOR", "GOR", "Np", "out_GOR", "out_WC"]]
                    export.insert(0, "Date", p.index)
                    download_csv(L("Export surveillance data", "تصدير بيانات المراقبة"), export, "Production_Surveillance.csv", "qc_export")

# =============================================================================
# 02 — Petrophysics
# =============================================================================
with TABS[1]:
    section_header("02", L("Advanced petrophysics & log intelligence", "التقييم البتروفيزيائي المتقدم وتفسير المجسات"), L("Calculate shale volume, porosity, Archie water saturation and net pay; explore crossplots, synthetic logs and electrofacies.", "حساب حجم الطفل الصفحي والمسامية والتشبع المائي بأرتشي وصافي الطبقة المنتجة، مع المخططات التوافقية والمنحنيات الاصطناعية والسحنات الكهربائية."), L("Live after first evaluation", "مباشر بعد أول تقييم"))
    log_upload("petro_upload")
    df_log = st.session_state.log_df
    if df_log is None or df_log.empty:
        empty_state(L("Load a well log to begin", "حمّل مجسًا بئريًا للبدء"), L("Upload LAS, CSV or Excel above, or use the demonstration log.", "حمّل ملف LAS أو CSV أو Excel أعلاه، أو استخدم المجس التوضيحي."))
    else:
        st.caption(f"{L('Active file', 'الملف النشط')}: {st.session_state.log_name} · {len(df_log):,} {L('samples', 'عينة')}")
        log_columns = [str(column) for column in df_log.columns]
        options = ["None"] + log_columns
        subsection(L("Curve mapping", "ربط منحنيات البئر"))
        c = st.columns(6)
        depth_col = c[0].selectbox(L("Measured depth", "العمق المقاس"), options, index=auto_index(log_columns, ["dept", "depth", "md", "tvd"]), key="p_depth")
        gr_col = c[1].selectbox(L("Gamma ray", "أشعة غاما"), options, index=auto_index(log_columns, ["gr", "gamma", "sgr", "cgr"]), key="p_gr")
        rt_col = c[2].selectbox(L("Deep resistivity", "المقاومية العميقة"), options, index=auto_index(log_columns, ["rt", "res", "lld", "ild", "deep"]), key="p_rt")
        rhob_col = c[3].selectbox(L("Bulk density", "الكثافة الحجمية"), options, index=auto_index(log_columns, ["rhob", "rhoz", "den", "zden"]), key="p_rhob")
        nphi_col = c[4].selectbox(L("Neutron porosity", "مسامية النيوترون"), options, index=auto_index(log_columns, ["nphi", "tnph", "neu", "cnc", "cnl"]), key="p_nphi")
        dt_col = c[5].selectbox(L("Sonic transit time", "زمن العبور الصوتي"), options, index=auto_index(log_columns, ["dt", "sonic", "dtc"]), key="p_dt")
        with st.expander(L("Petrophysical model, Archie constants & net-pay cut-offs", "النموذج البتروفيزيائي وثوابت أرتشي وحدود صافي الطبقة المنتجة"), expanded=True):
            p1, p2, p3, p4 = st.columns(4)
            vsh_method = p1.selectbox(L("Shale-volume method", "طريقة حجم الطفل الصفحي"), ["Larionov (Tertiary)", "Larionov (Older Rocks)", "Linear", "Clavier", "Steiber"])
            por_method = p2.selectbox(L("Porosity method", "طريقة حساب المسامية"), ["Density", "Neutron-Density (RMS)", "Sonic (Wyllie)"])
            rho_ma = p3.number_input(L("Matrix density (g/cc)", "كثافة الصخر الأم (g/cc)"), value=2.65, step=.01)
            rho_fl = p4.number_input(L("Fluid density (g/cc)", "كثافة المائع (g/cc)"), value=1.0, step=.05)
            a1, a2, a3, a4 = st.columns(4)
            rw_val = a1.number_input(L("Formation-water resistivity Rw", "مقاومية ماء التكوين Rw"), value=.05, step=.01, format="%.3f")
            archie_a = a2.number_input(L("Tortuosity factor a", "معامل الالتواء a"), value=1.0, step=.1)
            archie_m = a3.number_input(L("Cementation exponent m", "أس التلاحم m"), value=2.0, step=.1)
            archie_n = a4.number_input(L("Saturation exponent n", "أس التشبع n"), value=2.0, step=.1)
            cut1, cut2, cut3 = st.columns(3)
            vsh_cut = cut1.slider(L("Maximum shale volume", "أقصى حجم للطفل الصفحي"), .10, .80, .40, .05)
            por_cut = cut2.slider(L("Minimum effective porosity", "أدنى مسامية فعالة"), .03, .30, .10, .01)
            sw_cut = cut3.slider(L("Maximum water saturation", "أقصى تشبع مائي"), .20, .90, .50, .05)
        if "None" not in [depth_col, gr_col, rt_col]:
            work = df_log.copy()
            work.columns = log_columns
            work.replace([-999.25, -999, -9999], np.nan, inplace=True)
            for col in [depth_col, gr_col, rt_col, rhob_col, nphi_col, dt_col]:
                if col != "None": work[col] = pd.to_numeric(work[col], errors="coerce")
            work = work.dropna(subset=[depth_col, gr_col, rt_col]).sort_values(depth_col).reset_index(drop=True)
            if not work.empty:
                min_d, max_d = float(work[depth_col].min()), float(work[depth_col].max())
                z1, z2 = st.columns(2)
                top = z1.number_input(L("Target-zone top", "قمة المكمن المستهدف"), value=min_d, step=.5)
                base = z2.number_input(L("Target-zone base", "قاعدة المكمن المستهدف"), value=max_d, step=.5)
                zone = work[(work[depth_col] >= top) & (work[depth_col] <= base)].copy()
                eval_tab, xplot_tab, ml_tab = st.tabs([L("Formation evaluation & 5-track log", "تقييم التكوين والمسارات الخمسة"), L("Lithology crossplots", "المخططات التوافقية للصخور"), L("Machine learning", "التعلّم الآلي")])
                with eval_tab:
                    if run_module("petro_eval", L("Run comprehensive evaluation", "تشغيل التقييم البتروفيزيائي الشامل")):
                        if zone.empty:
                            st.error(L("Selected depth interval contains no data.", "الفترة العمقية المختارة لا تحتوي على بيانات."))
                        else:
                            gr_min, gr_max = zone[gr_col].quantile(.05), zone[gr_col].quantile(.95)
                            igr = np.clip((zone[gr_col] - gr_min) / (gr_max - gr_min + 1e-9), 0, 1)
                            if vsh_method == "Larionov (Tertiary)": zone["VSH"] = .083 * (2 ** (3.7 * igr) - 1)
                            elif vsh_method == "Larionov (Older Rocks)": zone["VSH"] = .33 * (2 ** (2 * igr) - 1)
                            elif vsh_method == "Clavier": zone["VSH"] = 1.7 - np.sqrt(3.38 - (igr + .7) ** 2)
                            elif vsh_method == "Steiber": zone["VSH"] = igr / (3 - 2 * igr)
                            else: zone["VSH"] = igr
                            zone["VSH"] = np.clip(zone["VSH"], 0, 1)
                            has_rhob = rhob_col != "None" and zone[rhob_col].notna().sum() > 5
                            has_nphi = nphi_col != "None" and zone[nphi_col].notna().sum() > 5
                            has_dt = dt_col != "None" and zone[dt_col].notna().sum() > 5
                            if por_method == "Density" and has_rhob:
                                zone["PHIT"] = np.clip((rho_ma - zone[rhob_col]) / (rho_ma - rho_fl), .001, .45)
                            elif por_method == "Neutron-Density (RMS)" and has_rhob and has_nphi:
                                phid = np.clip((rho_ma - zone[rhob_col]) / (rho_ma - rho_fl), .001, .45)
                                phin = np.clip(zone[nphi_col], .001, .45)
                                zone["PHIT"] = np.sqrt((phid ** 2 + phin ** 2) / 2)
                            elif por_method == "Sonic (Wyllie)" and has_dt:
                                zone["PHIT"] = np.clip((zone[dt_col] - 55.5) / (189.0 - 55.5), .001, .45)
                            elif has_rhob:
                                zone["PHIT"] = np.clip((rho_ma - zone[rhob_col]) / (rho_ma - rho_fl), .001, .45)
                            else:
                                zone["PHIT"] = np.clip(.22 * (1 - zone["VSH"]), .01, .35)
                                st.info(L("No porosity log available; PHIT uses the original clean-sand baseline estimate.", "لا يوجد منحنى مسامية؛ استُخدم تقدير خط الأساس للرمل النظيف كما في الكود الأصلي."))
                            zone["PHIE"] = np.clip(zone["PHIT"] - zone["VSH"] * .08, .001, .45)
                            rt_clean = zone[rt_col].clip(lower=.01)
                            zone["SW"] = np.clip(((archie_a * rw_val) / ((zone["PHIE"] ** archie_m) * rt_clean)) ** (1 / archie_n), 0, 1)
                            zone["NET_RES"] = ((zone["VSH"] <= vsh_cut) & (zone["PHIE"] >= por_cut)).astype(int)
                            zone["NET_PAY"] = ((zone["NET_RES"] == 1) & (zone["SW"] <= sw_cut)).astype(int)
                            step = np.median(np.diff(zone[depth_col])) if len(zone) > 1 else .5
                            gross = base - top
                            net_res = zone["NET_RES"].sum() * step
                            net_pay = zone["NET_PAY"].sum() * step
                            pay = zone[zone["NET_PAY"] == 1]
                            show_metrics([
                                (L("Gross thickness", "السماكة الإجمالية"), f"{gross:.1f}", "ft", "#a78bfa"),
                                (L("Net reservoir", "صافي سماكة المكمن"), f"{net_res:.1f}", "ft", COLORS["blue"]),
                                (L("Net pay", "صافي السماكة المنتجة"), f"{net_pay:.1f}", "ft", COLORS["green"]),
                                (L("Net-to-gross", "نسبة الصافي إلى الإجمالي"), f"{net_pay / gross * 100 if gross > 0 else 0:.1f}", "%", COLORS["amber"]),
                                (L("Pay-average porosity", "متوسط مسامية الطبقة المنتجة"), f"{pay['PHIE'].mean() * 100 if not pay.empty else 0:.1f}", "%", COLORS["teal"]),
                                (L("Pay-average Sw", "متوسط التشبع المائي"), f"{pay['SW'].mean() * 100 if not pay.empty else 0:.1f}", "%", COLORS["rose"]),
                            ])
                            export_columns = [depth_col, gr_col, rt_col, "VSH", "PHIT", "PHIE", "SW", "NET_RES", "NET_PAY"]
                            download_csv(L("Export interpreted log", "تصدير المنحنى المفسَّر"), zone[export_columns], f"Petrophysics_{well_name or 'Well'}.csv", "petro_export")
                            fig = make_subplots(rows=1, cols=5, shared_yaxes=True, horizontal_spacing=.02, subplot_titles=("GR", "Vshale", "RT", "Porosity", "Sw / Net Pay"))
                            fig.add_trace(go.Scatter(x=zone[gr_col], y=zone[depth_col], name="GR", line=dict(color=COLORS["green"], width=1.3)), row=1, col=1)
                            fig.add_trace(go.Scatter(x=zone["VSH"], y=zone[depth_col], name="VSH", fill="tozerox", line=dict(color=COLORS["amber"], width=1.3)), row=1, col=2)
                            fig.add_trace(go.Scatter(x=zone[rt_col], y=zone[depth_col], name="RT", line=dict(color=COLORS["rose"], width=1.3)), row=1, col=3)
                            fig.add_trace(go.Scatter(x=zone["PHIT"], y=zone[depth_col], name="PHIT", line=dict(color="#8494aa", width=1, dash="dot")), row=1, col=4)
                            fig.add_trace(go.Scatter(x=zone["PHIE"], y=zone[depth_col], name="PHIE", fill="tozerox", line=dict(color=COLORS["blue"], width=1.3)), row=1, col=4)
                            fig.add_trace(go.Scatter(x=zone["SW"], y=zone[depth_col], name="SW", fill="tozerox", line=dict(color="#22d3ee", width=1.3)), row=1, col=5)
                            fig.add_trace(go.Scatter(x=zone["NET_PAY"], y=zone[depth_col], name="NET PAY", fill="tozerox", line=dict(color=COLORS["green"], width=.7)), row=1, col=5)
                            fig.update_xaxes(type="log", row=1, col=3)
                            fig.update_xaxes(range=[.45, 0], row=1, col=4)
                            fig.update_xaxes(range=[0, 1], row=1, col=2)
                            fig.update_xaxes(range=[1, 0], row=1, col=5)
                            fig.update_yaxes(autorange="reversed", title_text=L("Depth", "العمق"))
                            plotly_chart(fig, 820)
                with xplot_tab:
                    x1, x2 = st.columns(2)
                    with x1:
                        if rhob_col != "None" and nphi_col != "None":
                            fig_nd = go.Figure(go.Scatter(x=zone[nphi_col], y=zone[rhob_col], mode="markers", marker=dict(size=6, color=zone[gr_col], colorscale="Viridis", showscale=True, colorbar=dict(title="GR")), text=zone[depth_col], hovertemplate="NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<br>Depth: %{text}"))
                            fig_nd.update_yaxes(autorange="reversed", title_text="RHOB (g/cc)")
                            fig_nd.update_xaxes(title_text="NPHI (v/v)")
                            fig_nd.update_layout(title=L("Neutron–density crossplot", "المخطط التوافقي للنيوترون والكثافة"))
                            plotly_chart(fig_nd, 450)
                        else:
                            st.info(L("Map RHOB and NPHI for this crossplot.", "اربط RHOB وNPHI لعرض هذا المخطط."))
                    with x2:
                        fig_gr = go.Figure(go.Scatter(x=zone[gr_col], y=zone[rt_col], mode="markers", marker=dict(size=6, color=zone[depth_col], colorscale="Plasma", showscale=True, colorbar=dict(title=L("Depth", "العمق")))))
                        fig_gr.update_yaxes(type="log", title_text="RT (ohm.m)")
                        fig_gr.update_xaxes(title_text="GR (API)")
                        fig_gr.update_layout(title=L("Gamma ray–resistivity diagnostic", "مخطط أشعة غاما والمقاومية التشخيصي"))
                        plotly_chart(fig_gr, 450)
                with ml_tab:
                    if not SKLEARN_AVAILABLE:
                        st.error(L("Install scikit-learn for machine-learning tools.", "ثبّت مكتبة scikit-learn لاستخدام أدوات التعلّم الآلي."))
                    else:
                        available = list(dict.fromkeys([curve for curve in [gr_col, rt_col, rhob_col, nphi_col, dt_col] if curve != "None"]))
                        m1, m2 = st.columns(2)
                        with m1:
                            subsection(L("Random Forest synthetic-log prediction", "توقع المنحنى الاصطناعي بالغابات العشوائية"))
                            if len(available) >= 2:
                                target = st.selectbox(L("Target curve", "المنحنى المستهدف"), available, index=len(available) - 1)
                                if st.button(L("Train model & predict", "تدريب النموذج والتوقع"), key="train_rf", type="primary"):
                                    features = [curve for curve in available if curve != target]
                                    training = work[[depth_col] + available].dropna(subset=available)
                                    if len(training) > 20:
                                        forest = RandomForestRegressor(n_estimators=100, random_state=42)
                                        forest.fit(training[features], training[target])
                                        prediction = forest.predict(training[features])
                                        st.success(f"R² = {r2_score(training[target], prediction):.3f}")
                                        fig_ml = go.Figure()
                                        fig_ml.add_trace(go.Scatter(x=training[target], y=training[depth_col], name=L("Measured", "المقاس"), line=dict(color=COLORS["blue"])))
                                        fig_ml.add_trace(go.Scatter(x=prediction, y=training[depth_col], name=L("Predicted", "المتوقع"), line=dict(color=COLORS["rose"], dash="dash")))
                                        fig_ml.update_yaxes(autorange="reversed", title_text=L("Depth", "العمق"))
                                        plotly_chart(fig_ml, 500)
                                    else:
                                        st.warning(L("Insufficient overlapping samples.", "العينات الصالحة المتداخلة غير كافية."))
                        with m2:
                            subsection(L("K-Means electrofacies", "السحنات الكهربائية بطريقة K-Means"))
                            n_facies = st.slider(L("Number of electrofacies", "عدد السحنات الكهربائية"), 2, 6, 4)
                            if st.button(L("Classify electrofacies", "تصنيف السحنات الكهربائية"), key="run_facies", type="primary") and len(available) >= 2:
                                cluster_data = zone[[depth_col] + available].dropna().copy()
                                if len(cluster_data) > 10:
                                    scaled = StandardScaler().fit_transform(cluster_data[available])
                                    cluster_data["Facies"] = KMeans(n_clusters=n_facies, random_state=42, n_init=10).fit_predict(scaled) + 1
                                    fig_facies = go.Figure(go.Scatter(x=cluster_data["Facies"], y=cluster_data[depth_col], mode="markers", marker=dict(size=8, color=cluster_data["Facies"], colorscale="Turbo", cmin=1, cmax=n_facies), text=cluster_data["Facies"], hovertemplate="Facies: %{x}<br>Depth: %{y}"))
                                    fig_facies.update_yaxes(autorange="reversed", title_text=L("Depth", "العمق"))
                                    fig_facies.update_xaxes(title_text=L("Electrofacies", "السحنات الكهربائية"), dtick=1)
                                    plotly_chart(fig_facies, 500)
                                else:
                                    st.warning(L("Insufficient samples for clustering.", "العينات غير كافية للتصنيف."))
        else:
            st.warning(L("Map measured depth, gamma ray and deep resistivity.", "اربط العمق المقاس وأشعة غاما والمقاومية العميقة."))

# =============================================================================
# 03 — Decline curve analysis
# =============================================================================
with TABS[2]:
    section_header("03", L("AI decline-curve analysis", "تحليل منحنى التناقص بمعادلة أربس"), L("Fit the original Arps equation with bounded curve fitting, forecast 120 months, and calculate economic EUR.", "مطابقة تاريخ الإنتاج بمعادلة أربس الأصلية ضمن حدود للمعاملات، والتوقع لمدة 120 شهرًا، وحساب الاحتياطي الاقتصادي EUR."), L("Live economics after first run", "اقتصاديات مباشرة بعد أول تشغيل"))
    production_upload("dca_upload")
    df_dca = st.session_state.production_df
    if df_dca is None or df_dca.empty:
        empty_state(L("Build a forecast from production history", "أنشئ توقعًا من تاريخ الإنتاج"), L("Upload time-series production data above.", "حمّل بيانات الإنتاج الزمنية أعلاه."))
    else:
        dca_columns = [str(column) for column in df_dca.columns]
        work_dca = df_dca.copy()
        work_dca.columns = dca_columns
        c1, c2, c3 = st.columns(3)
        time_col = c1.selectbox(L("Time / date reference", "مرجع الزمن / التاريخ"), dca_columns, index=max(0, auto_index(dca_columns, ["date", "time", "month", "year"]) - 1), key="dca_time")
        rate_col = c2.selectbox(L("Oil-rate column", "عمود معدل الزيت"), dca_columns, index=max(0, auto_index(dca_columns, ["oil", "rate", "qo", "stb", "prod"]) - 1), key="dca_rate")
        scale = c3.selectbox(L("Rate-axis scale", "مقياس محور المعدل"), [L("Logarithmic", "لوغاريتمي"), L("Linear", "خطي")])
        if run_module("dca", L("Run history matching & forecast", "تشغيل مطابقة تاريخ الإنتاج والتوقع")):
            q_raw = pd.to_numeric(work_dca[rate_col], errors="coerce").fillna(0).values
            t_raw = np.arange(1, len(q_raw) + 1)
            mask = q_raw > 0
            q_valid, t_valid = q_raw[mask], t_raw[mask]
            if len(q_valid) < 4:
                st.warning(L("At least four positive rates are required.", "يلزم توفر أربعة معدلات موجبة على الأقل."))
            else:
                try:
                    qi_guess = float(np.max(q_valid))
                    popt, _ = curve_fit(arps_equation, t_valid, q_valid, p0=[qi_guess, .5, .05], bounds=([qi_guess * .1, 0, .0001], [qi_guess * 2.0, 2.0, 1.0]), maxfev=20000)
                    qi_opt, b_opt, di_opt = popt
                    t_forecast = np.arange(1, max(t_valid) + 120)
                    q_forecast = arps_equation(t_forecast, qi_opt, b_opt, di_opt)
                    eco_mask = q_forecast >= economic_limit
                    t_eco, q_eco = t_forecast[eco_mask], q_forecast[eco_mask]
                    integrate = getattr(np, "trapezoid", np.trapz)
                    eur = integrate(q_eco, t_eco) * 30.4 if len(t_eco) > 1 else 0
                    show_metrics([
                        (L("Initial rate qi", "معدل الإنتاج الابتدائي qi"), f"{qi_opt:.0f}", "STB/D", COLORS["blue"]),
                        (L("Arps exponent b", "أس أربس b"), f"{b_opt:.3f}", "", COLORS["green"]),
                        (L("Initial decline di", "التناقص الابتدائي di"), f"{di_opt:.4f}", "/month", COLORS["amber"]),
                        (L("Economic EUR", "الاحتياطي الاقتصادي EUR"), f"{eur / 1000:.1f}", "MSTB", COLORS["rose"]),
                        (L("Economic life", "العمر الاقتصادي"), f"{max(t_eco) if len(t_eco) else 0:.0f}", L("months", "شهر"), "#a78bfa"),
                    ])
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=t_valid, y=q_valid, mode="markers", name=L("Production history", "تاريخ الإنتاج"), marker=dict(color="#8494aa", size=6)))
                    fig.add_trace(go.Scatter(x=t_eco, y=q_eco, mode="lines", name=L("Arps forecast", "توقع أربس"), line=dict(color=COLORS["blue"], width=3)))
                    fig.add_hline(y=economic_limit, line_dash="dot", line_color=COLORS["rose"], annotation_text=L("Economic limit", "الحد الاقتصادي"))
                    fig.update_xaxes(title_text=L("Producing months", "أشهر الإنتاج"))
                    fig.update_yaxes(type="log" if scale == L("Logarithmic", "لوغاريتمي") else "linear", title_text="Oil Rate (STB/D)")
                    plotly_chart(fig, 450)
                    download_csv(L("Export decline forecast", "تصدير توقع التناقص"), pd.DataFrame({"Month": t_forecast, "Forecast Rate (STB/D)": q_forecast, "Economic Rate (STB/D)": np.where(eco_mask, q_forecast, np.nan)}), "Arps_Decline_Forecast.csv", "dca_export")
                except (RuntimeError, ValueError) as exc:
                    st.error(f"{L('Decline fit did not converge', 'لم تتقارب مطابقة التناقص')}: {exc}")

# =============================================================================
# 04 — Monte Carlo OOIP
# =============================================================================
with TABS[3]:
    section_header("04", L("Monte Carlo OOIP assessment", "تقدير الزيت الأصلي في المكمن بمونت كارلو"), L("Triangular uncertainty distributions combined through 10,000 reproducible iterations using OOIP = 7758 × A × h × φ × (1−Sw) ÷ Boi.", "دمج التوزيعات المثلثية لعدم التيقن عبر 10,000 دورة قابلة للتكرار باستخدام OOIP = 7758 × A × h × φ × (1−Sw) ÷ Boi."), L("10,000 iterations", "10,000 دورة"))
    groups = [
        ("area", L("Drainage area (acres)", "مساحة التصريف (فدان)"), [100.0, 250.0, 400.0]),
        ("thick", L("Net-pay thickness (ft)", "صافي السماكة المنتجة (قدم)"), [30.0, 50.0, 80.0]),
        ("poro", L("Effective porosity (%)", "المسامية الفعالة (%)"), [10.0, 15.0, 20.0]),
        ("sw", L("Water saturation (%)", "التشبع المائي (%)"), [15.0, 20.0, 25.0]),
        ("boi", L("Initial oil FVF, Boi", "معامل الحجم التكويني الابتدائي Boi"), [1.15, 1.20, 1.25]),
    ]
    distributions = {}
    for row_start in range(0, 5, 3):
        columns = st.columns(3)
        for column, (key, label, defaults) in zip(columns, groups[row_start:row_start + 3]):
            with column:
                st.markdown(f'<div class="panel"><div class="panel-title">{escape(label)}</div>', unsafe_allow_html=True)
                minimum = st.number_input(L("Min", "الأدنى"), value=defaults[0], key=f"mc_{key}_min", step=.01 if key == "boi" else 1.0)
                mode = st.number_input(L("Most likely", "الأرجح"), value=defaults[1], key=f"mc_{key}_mode", step=.01 if key == "boi" else 1.0)
                maximum = st.number_input(L("Max", "الأعلى"), value=defaults[2], key=f"mc_{key}_max", step=.01 if key == "boi" else 1.0)
                distributions[key] = (minimum, mode, maximum)
                st.markdown('</div>', unsafe_allow_html=True)
    if run_module("monte", L("Run Monte Carlo simulation", "تشغيل محاكاة مونت كارلو")):
        if all(low <= mode <= high for low, mode, high in distributions.values()):
            rng = np.random.default_rng(42)
            n = 10000
            area = rng.triangular(*distributions["area"], n)
            thick = rng.triangular(*distributions["thick"], n)
            poro = rng.triangular(distributions["poro"][0] / 100, distributions["poro"][1] / 100, distributions["poro"][2] / 100, n)
            sw = rng.triangular(distributions["sw"][0] / 100, distributions["sw"][1] / 100, distributions["sw"][2] / 100, n)
            boi = rng.triangular(*distributions["boi"], n)
            ooip = 7758 * area * thick * poro * (1 - sw) / boi
            p90, p50, p10 = np.percentile(ooip, [10, 50, 90])
            show_metrics([
                (L("P90 · Proven", "P90 · احتياطي مؤكد"), f"{p90 / 1e6:.2f}", "MMSTB", COLORS["amber"]),
                (L("P50 · Probable", "P50 · احتياطي محتمل"), f"{p50 / 1e6:.2f}", "MMSTB", COLORS["green"]),
                (L("P10 · Possible", "P10 · احتياطي ممكن"), f"{p10 / 1e6:.2f}", "MMSTB", COLORS["blue"]),
                (L("Arithmetic mean", "المتوسط الحسابي"), f"{np.mean(ooip) / 1e6:.2f}", "MMSTB", "#a78bfa"),
            ])
            fig = go.Figure(go.Histogram(x=ooip / 1e6, nbinsx=50, marker_color=COLORS["teal"], opacity=.82, name="OOIP"))
            for value, name, color in [(p90, "P90", COLORS["amber"]), (p50, "P50", COLORS["green"]), (p10, "P10", COLORS["blue"])]:
                fig.add_vline(x=value / 1e6, line_dash="dash", line_color=color, annotation_text=name)
            fig.update_xaxes(title_text="OOIP (MMSTB)")
            fig.update_yaxes(title_text=L("Frequency", "التكرار"))
            plotly_chart(fig, 430)
        else:
            st.error(L("Each input must satisfy Min ≤ Most Likely ≤ Max.", "يجب أن تحقق كل قيمة: الأدنى ≤ الأرجح ≤ الأعلى."))

# =============================================================================
# 05 — PVT Studio, original correlations
# =============================================================================
with TABS[4]:
    section_header("05", L("PVT correlation studio", "استوديو PVT لتحليل خواص الموائع"), L("Standing black-oil and gas correlations. Every input updates the pressure-dependent curves and results table immediately.", "معادلات ستاندنج للزيت الأسود والغاز، مع تحديث فوري لمنحنيات خواص الموائع وجدول النتائج عند تغيير أي مدخل."), L("Live calculation", "حساب مباشر"))
    input_col, output_col = st.columns([1, 3])
    with input_col:
        subsection(L("Reservoir conditions", "ظروف المكمن"))
        p_res = st.number_input(L("Reservoir pressure (psi)", "ضغط المكمن (psi)"), value=4200.0, step=100.0)
        t_res = st.number_input(L("Reservoir temperature (°F)", "درجة حرارة المكمن (°F)"), value=250.0, step=10.0)
        subsection(L("Oil properties", "خواص الزيت"))
        api = st.number_input(L("Oil gravity (°API)", "كثافة الزيت (°API)"), value=32.0, step=1.0)
        rsi = st.number_input(L("Initial solution GOR, Rsi (scf/STB)", "نسبة الغاز الذائب الابتدائية Rsi"), value=412.0, step=10.0)
        subsection(L("Gas composition & water", "مكونات الغاز والماء"))
        yg = st.number_input(L("Gas specific gravity", "الكثافة النوعية للغاز"), value=.85, step=.01)
        co2 = st.number_input(L("Carbon dioxide CO₂ (%)", "ثاني أكسيد الكربون CO₂ (%)"), value=2.0, step=.1)
        n2 = st.number_input(L("Nitrogen N₂ (%)", "النيتروجين N₂ (%)"), value=1.0, step=.1)
        h2s = st.number_input(L("Hydrogen sulfide H₂S (ppm)", "كبريتيد الهيدروجين H₂S (ppm)"), value=8.0, step=1.0)
        water_cut = st.number_input(L("Water cut (%)", "القطع المائي (%)"), value=0.0, step=1.0)
    with output_col:
        a = .00091 * t_res - .0125 * api
        pb = 18.2 * (((rsi / yg) ** .83) * (10 ** a) - 1.4)
        sg_o = 141.5 / (131.5 + api)
        bo_pb = .9759 + .00012 * (rsi * ((yg / sg_o) ** .5) + 1.25 * t_res) ** 1.2
        x_vis = (t_res ** -1.163) * np.exp(6.9824 - .04658 * api)
        mu_od = (10 ** x_vis) - 1
        A_vis = 10.715 * (rsi + 100) ** -.515
        B_vis = 5.44 * (rsi + 150) ** -.338
        mu_ob = A_vis * (mu_od ** B_vis)
        p_pr = p_res / (709.6 - 58.7 * yg)
        t_pr = (t_res + 460) / (170.5 + 307.3 * yg)
        z_res = 1 - (3.53 * p_pr) / (10 ** (.9813 * t_pr)) + (.274 * p_pr ** 2) / (10 ** (.8157 * t_pr))
        show_metrics([
            (L("Bubble-point pressure", "ضغط نقطة الفقاعة"), f"{pb:,.0f}", "psi", COLORS["amber"]),
            (L("Bo at bubble point", "Bo عند نقطة الفقاعة"), f"{bo_pb:.3f}", "bbl/STB", COLORS["teal"]),
            (L("Oil viscosity at Pb", "لزوجة الزيت عند Pb"), f"{mu_ob:.4f}", "cP", COLORS["rose"]),
            (L("z at reservoir pressure", "z عند ضغط المكمن"), f"{abs(z_res):.4f}", "", COLORS["blue"]),
        ])
        p_arr = np.linspace(15, max(p_res, pb + 500), 25)
        rs_arr, bo_arr, mu_arr, z_arr, bg_arr = [], [], [], [], []
        co = 1.5e-5
        for pressure in p_arr:
            if pressure <= pb:
                rs_calc = yg * (((pressure / 18.2) + 1.4) * (10 ** (-a))) ** (1 / .83)
                bo_calc = .9759 + .00012 * (rs_calc * ((yg / sg_o) ** .5) + 1.25 * t_res) ** 1.2
                mu_calc = A_vis * (mu_od ** B_vis)
            else:
                rs_calc = rsi
                bo_calc = bo_pb * np.exp(-co * (pressure - pb))
                mu_calc = mu_ob * (pressure / pb) ** (1.118 * (rs_calc) ** .028)
            p_pr = pressure / (709.6 - 58.7 * yg)
            z_calc = abs(1 - (3.53 * p_pr) / (10 ** (.9813 * t_pr)) + (.274 * p_pr ** 2) / (10 ** (.8157 * t_pr)))
            bg_calc = .02827 * z_calc * (t_res + 460) / pressure
            rs_arr.append(rs_calc); bo_arr.append(bo_calc); mu_arr.append(mu_calc); z_arr.append(z_calc); bg_arr.append(bg_calc)
        chart_specs = [
            (L("Solution gas–oil ratio, Rs", "نسبة الغاز الذائب إلى الزيت Rs"), rs_arr, COLORS["amber"], "Rs (scf/STB)"),
            (L("Oil formation volume factor, Bo", "معامل الحجم التكويني للزيت Bo"), bo_arr, COLORS["teal"], "Bo (bbl/STB)"),
            (L("Gas compressibility factor, z", "معامل انضغاطية الغاز z"), z_arr, COLORS["blue"], "z"),
            (L("Gas formation volume factor, Bg", "معامل الحجم التكويني للغاز Bg"), bg_arr, COLORS["rose"], "Bg (rcf/scf)"),
        ]
        for start in [0, 2]:
            columns = st.columns(2)
            for column, (title, values, color, y_title) in zip(columns, chart_specs[start:start + 2]):
                with column:
                    fig = go.Figure(go.Scatter(x=p_arr, y=values, mode="lines+markers", line=dict(color=color, width=2.7), marker=dict(size=4)))
                    fig.add_vline(x=pb, line_dash="dash", line_color="#8494aa", annotation_text="Pb")
                    fig.update_xaxes(title_text=L("Pressure (psi)", "الضغط (psi)"))
                    fig.update_yaxes(title_text=y_title)
                    fig.update_layout(title=title, showlegend=False)
                    plotly_chart(fig, 320)
        pvt_table = pd.DataFrame({"Pressure (psi)": np.round(p_arr, 1), "z-factor": np.round(z_arr, 4), "Bg (rcf/scf)": np.round(bg_arr, 5), "Rs (scf/STB)": np.round(rs_arr, 0), "Bo (bbl/STB)": np.round(bo_arr, 3), "Oil visc. (cP)": np.round(mu_arr, 4)}).sort_values("Pressure (psi)", ascending=False)
        download_csv(L("Download PVT table", "تنزيل جدول PVT"), pvt_table, f"PVT_{field_name or 'Field'}_{well_name or 'Well'}.csv", "pvt_export")
        st.dataframe(pvt_table, width="stretch", height=300, hide_index=True)

# =============================================================================
# 06 — Relative permeability, original Corey equations
# =============================================================================
with TABS[5]:
    section_header("06", L("Corey relative permeability", "النفاذية النسبية بمعادلة كوري"), L("Drainage relative-permeability curves and ECLIPSE SWOF export. Curves update immediately with saturation and Corey exponents.", "منحنيات النفاذية النسبية لعملية الإحلال وجدول SWOF لمحاكي ECLIPSE، مع تحديث مباشر عند تغيير التشبع وأسس كوري."), L("Live calculation", "حساب مباشر"))
    c1, c2, c3, c4 = st.columns(4)
    swc = c1.number_input(L("Connate-water saturation, Swc", "التشبع المائي الأولي Swc"), min_value=.01, max_value=.50, value=.20, step=.01)
    sor = c2.number_input(L("Residual-oil saturation, Sorw", "التشبع بالزيت المتبقي Sorw"), min_value=.01, max_value=.50, value=.25, step=.01)
    nw = c3.number_input(L("Water Corey exponent, nw", "أس كوري للماء nw"), min_value=1.0, max_value=6.0, value=2.0, step=.1)
    no = c4.number_input(L("Oil Corey exponent, no", "أس كوري للزيت no"), min_value=1.0, max_value=6.0, value=2.0, step=.1)
    if swc + sor < 1.0:
        sw_array = np.linspace(swc, 1 - sor, 30)
        krw_array = .3 * (((sw_array - swc) / (1 - swc - sor)) ** nw)
        kro_array = .8 * (((1 - sw_array - sor) / (1 - swc - sor)) ** no)
        pc_array = np.zeros_like(sw_array)
        show_metrics([
            (L("Mobile-oil saturation window", "نطاق التشبع بالزيت المتحرك"), f"{(1 - swc - sor) * 100:.1f}", "%", COLORS["blue"]),
            (L("Krw at Sorw", "Krw عند Sorw"), f"{krw_array[-1]:.3f}", "", COLORS["green"]),
            (L("Kro at Swc", "Kro عند Swc"), f"{kro_array[0]:.3f}", "", COLORS["amber"]),
        ])
        left, right = st.columns([2, 1])
        with left:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=sw_array, y=krw_array, mode="lines", name="Krw", line=dict(color=COLORS["blue"], width=3)))
            fig.add_trace(go.Scatter(x=sw_array, y=kro_array, mode="lines", name="Krow", line=dict(color=COLORS["green"], width=3)))
            fig.update_xaxes(title_text="Sw", range=[0, 1]); fig.update_yaxes(title_text="Kr", range=[0, 1])
            plotly_chart(fig, 450)
        with right:
            swof = pd.DataFrame({"Sw": sw_array, "Krw": krw_array, "Krow": kro_array, "Pcow": pc_array})
            download_csv(L("Download SWOF table", "تنزيل جدول SWOF"), swof, "SWOF_RelPerm.csv", "swof_export")
            st.dataframe(swof.style.format("{:.4f}"), width="stretch", height=400, hide_index=True)
    else:
        st.error(L("Swc + Sorw must be less than 1.0.", "يجب أن يكون مجموع Swc وSorw أقل من 1.0."))

# =============================================================================
# 07 — Eleven engineering tools. Results are hidden until each tool is run.
# =============================================================================
with TABS[6]:
    section_header("07", L("Reservoir engineering toolkit", "عدة حسابات هندسة المكامن"), L("Eleven engineering calculators. Input panels remain visible, while result cards and curves appear only after pressing each tool's Run calculation button.", "إحدى عشرة حاسبة هندسية. تبقى المدخلات ظاهرة، ولا تظهر بطاقات النتائج والمخططات إلا بعد الضغط على زر تشغيل الحساب الخاص بكل أداة."), L("Run-to-calculate tools", "النتائج عند التشغيل"))
    run_label = L("Run calculation", "تشغيل الحساب")

    with st.expander(L("01  Two-phase IPR · Vogel", "01  الأداء الداخلي الثنائي الطور · فوجل"), expanded=True):
        c = st.columns(4)
        pr_v = c[0].number_input(L("Reservoir pressure Pr", "ضغط المكمن Pr"), value=3000.0, key="v_pr")
        pb_v = c[1].number_input(L("Bubble-point pressure Pb", "ضغط نقطة الفقاعة Pb"), value=3000.0, key="v_pb")
        q_test = c[2].number_input(L("Test rate", "معدل الاختبار"), value=1000.0, key="v_q")
        pwf_test = c[3].number_input(L("Flowing bottom-hole pressure Pwf", "ضغط القاع المتدفق Pwf"), value=2000.0, key="v_pwf")
        if run_module("tool_vogel", run_label):
            if pwf_test < pr_v and pr_v > 0:
                qmax = q_test / (1 - .2 * (pwf_test / pr_v) - .8 * (pwf_test / pr_v) ** 2)
                pwf_arr = np.linspace(0, pr_v, 30)
                q_arr = qmax * (1 - .2 * (pwf_arr / pr_v) - .8 * (pwf_arr / pr_v) ** 2)
                show_metrics([(L("Absolute open flow, AOF", "أقصى معدل تدفق AOF"), f"{qmax:.0f}", "STB/D", COLORS["green"]), (L("Test point", "نقطة الاختبار"), f"{q_test:.0f}", "STB/D", COLORS["blue"])])
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=q_arr, y=pwf_arr, mode="lines", name="Vogel IPR", line=dict(color=COLORS["green"], width=3)))
                fig.add_trace(go.Scatter(x=[q_test], y=[pwf_test], mode="markers", name=L("Test point", "نقطة الاختبار"), marker=dict(color=COLORS["rose"], size=11)))
                fig.update_xaxes(title_text="Rate (STB/D)"); fig.update_yaxes(title_text="Pwf (psi)")
                plotly_chart(fig, 360)
            else:
                st.error(L("Pwf must be lower than reservoir pressure.", "يجب أن يكون Pwf أقل من ضغط المكمن."))

    with st.expander(L("02  Horizontal-well productivity · Joshi", "02  إنتاجية البئر الأفقي · جوشي")):
        c = st.columns(4)
        kh_j = c[0].number_input(L("Horizontal permeability (md)", "النفاذية الأفقية (md)"), value=50.0, key="j_kh")
        kv_j = c[1].number_input(L("Vertical permeability (md)", "النفاذية الرأسية (md)"), value=5.0, key="j_kv")
        h_j = c[2].number_input(L("Reservoir height (ft)", "سماكة المكمن (قدم)"), value=40.0, key="j_h")
        L_j = c[3].number_input(L("Horizontal-section length (ft)", "طول القطاع الأفقي (قدم)"), value=2000.0, key="j_l")
        c = st.columns(4)
        re_j = c[0].number_input(L("Drainage radius (ft)", "نصف قطر التصريف (قدم)"), value=1500.0, key="j_re")
        rw_j = c[1].number_input(L("Wellbore radius (ft)", "نصف قطر البئر (قدم)"), value=.328, key="j_rw")
        mu_j = c[2].number_input(L("Oil viscosity (cP)", "لزوجة الزيت (cP)"), value=1.2, key="j_mu")
        dP_j = c[3].number_input(L("Drawdown (psi)", "هبوط الضغط (psi)"), value=500.0, key="j_dp")
        if run_module("tool_joshi", run_label):
            beta = np.sqrt(kh_j / kv_j)
            a_j = (L_j / 2) * (.5 + np.sqrt(.25 + (2 * re_j / L_j) ** 2))
            denom_h = np.log((a_j + np.sqrt(a_j ** 2 - (L_j / 2) ** 2)) / (L_j / 2)) + (beta * h_j / L_j) * np.log(beta * h_j / (2 * rw_j))
            Qh = (7.08e-3 * kh_j * h_j * dP_j) / (mu_j * 1.15 * denom_h)
            Qv = (7.08e-3 * kh_j * h_j * dP_j) / (mu_j * 1.15 * np.log(re_j / rw_j))
            show_metrics([(L("Horizontal-well rate", "معدل البئر الأفقي"), f"{Qh:.0f}", "STB/D", COLORS["blue"]), (L("Equivalent vertical-well rate", "معدل بئر رأسي مكافئ"), f"{Qv:.0f}", "STB/D", "#a78bfa"), (L("Productivity multiplier", "معامل تحسين الإنتاجية"), f"{Qh / Qv:.1f}×", "", COLORS["green"])])

    with st.expander(L("03  Nodal analysis · IPR / VLP", "03  التحليل العقدي · IPR / VLP")):
        c = st.columns(4)
        pr_n = c[0].number_input(L("Reservoir pressure", "ضغط المكمن"), value=2500.0, key="n_pr")
        pi_n = c[1].number_input(L("Productivity index, PI", "دليل الإنتاجية PI"), value=2.5, key="n_pi")
        pwh_n = c[2].number_input(L("Tubing-head pressure, THP", "ضغط رأس البئر THP"), value=200.0, key="n_pwh")
        tvd_n = c[3].number_input(L("True vertical depth, TVD", "العمق الرأسي الحقيقي TVD"), value=5000.0, key="n_tvd")
        if run_module("tool_nodal", run_label):
            q_arr_n = np.linspace(0, pr_n * pi_n * 1.2, 50)
            ipr_p = np.where(pr_n - (q_arr_n / pi_n) < 0, 0, pr_n - (q_arr_n / pi_n))
            vlp_p = pwh_n + (.433 * .85 * tvd_n) + .0001 * (q_arr_n ** 1.8)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=q_arr_n, y=ipr_p, mode="lines", name="IPR", line=dict(color=COLORS["green"], width=3)))
            fig.add_trace(go.Scatter(x=q_arr_n, y=vlp_p, mode="lines", name="VLP", line=dict(color=COLORS["amber"], width=3)))
            fig.update_xaxes(title_text="Rate (STB/D)"); fig.update_yaxes(title_text="Pressure (psi)", range=[0, pr_n + 500])
            plotly_chart(fig, 400)

    with st.expander(L("04  Water coning · critical rate", "04  التكوّن المخروطي للماء · معدل الإنتاج الحرج")):
        c = st.columns(4)
        kh_w = c[0].number_input(L("Horizontal permeability (md)", "النفاذية الأفقية (md)"), value=50.0, key="c_kh")
        h_w = c[1].number_input(L("Oil-column thickness (ft)", "سماكة عمود الزيت (قدم)"), value=50.0, key="c_h")
        hp_w = c[2].number_input(L("Perforated interval (ft)", "طول الفترة المثقوبة (قدم)"), value=20.0, key="c_hp")
        sg_w = c[3].number_input(L("Density contrast (g/cc)", "فرق الكثافة (g/cc)"), value=.25, key="c_sg")
        if run_module("tool_coning", run_label):
            Qc = (.00708 * kh_w * (sg_w * .433) * (h_w ** 2 - hp_w ** 2)) / (1.2 * 1.15 * np.log(1000.0 / .328))
            show_metrics([(L("Critical oil rate before water coning", "معدل الزيت الحرج قبل التكوّن المخروطي للماء"), f"{Qc:.0f}", "STB/D", COLORS["amber"])])

    with st.expander(L("05  Gas material balance · P/Z", "05  الموازنة الحجمية للغاز · P/Z")):
        pz_df = pd.DataFrame({"Pressure (psi)": [4000.0, 3500.0, 3000.0], "Z-factor": [.85, .82, .80], "Gp (BSCF)": [0.0, 15.0, 32.0]})
        edited_pz = st.data_editor(pz_df, num_rows="dynamic", key="pz_data", width="stretch")
        if run_module("tool_pz", run_label):
            try:
                pz = edited_pz.apply(pd.to_numeric, errors="coerce").dropna()
                p_arr, z_arr, gp_arr = pz["Pressure (psi)"].values, pz["Z-factor"].values, pz["Gp (BSCF)"].values
                slope, intercept = np.polyfit(gp_arr, p_arr / z_arr, 1)
                ogip = -intercept / slope
                show_metrics([(L("Original gas in place, OGIP", "الغاز الأصلي في المكمن OGIP"), f"{ogip:.2f}", "BSCF", COLORS["green"])])
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=gp_arr, y=p_arr / z_arr, mode="markers", name="P/Z", marker=dict(size=10, color=COLORS["rose"])))
                x_line = np.linspace(0, ogip, 30)
                fig.add_trace(go.Scatter(x=x_line, y=slope * x_line + intercept, mode="lines", name=L("Material-balance trend", "خط الموازنة الحجمية"), line=dict(dash="dash", color=COLORS["blue"])))
                fig.update_xaxes(title_text="Gp (BSCF)"); fig.update_yaxes(title_text="P/Z (psi)")
                plotly_chart(fig, 400)
            except (ValueError, TypeError, np.linalg.LinAlgError):
                st.error(L("Enter at least two valid, distinct pressure points.", "أدخل نقطتي ضغط صالحتين ومختلفتين على الأقل."))

    with st.expander(L("06  Horner pressure build-up test", "06  اختبار تراكم الضغط بطريقة هورنر")):
        c = st.columns(4)
        q_h = c[0].number_input(L("Rate before shut-in", "معدل الإنتاج قبل الإغلاق"), value=500.0, key="h_q")
        bo_h = c[1].number_input("Bo", value=1.2, key="h_bo")
        mu_h = c[2].number_input(L("Viscosity (cP)", "اللزوجة (cP)"), value=1.5, key="h_mu")
        h_h = c[3].number_input(L("Net pay (ft)", "صافي السماكة المنتجة (قدم)"), value=40.0, key="h_h")
        c = st.columns(2)
        slope_h = c[0].number_input(L("Horner slope m (psi/cycle)", "ميل هورنر m (psi/cycle)"), value=50.0, key="h_m")
        p1hr = c[1].number_input(L("Pressure at 1 hour (psi)", "الضغط عند ساعة واحدة (psi)"), value=2500.0, key="h_p1")
        if run_module("tool_horner", run_label):
            k_val = (162.6 * q_h * bo_h * mu_h) / (abs(slope_h) * h_h)
            show_metrics([(L("Permeability from Horner analysis", "النفاذية المحسوبة من تحليل هورنر"), f"{k_val:.2f}", "md", COLORS["green"])])

    with st.expander(L("07  Fractional flow · waterflood", "07  الجريان الكسري · الغمر المائي")):
        c = st.columns(2)
        mu_oil = c[0].number_input(L("Oil viscosity (cP)", "لزوجة الزيت (cP)"), value=2.5, key="f_muo")
        mu_wat = c[1].number_input(L("Water viscosity (cP)", "لزوجة الماء (cP)"), value=.8, key="f_muw")
        if run_module("tool_fw", run_label):
            sw_f = np.linspace(.2, .8, 50)
            krw_f = .3 * ((sw_f - .2) / .6) ** 2
            kro_f = .8 * ((.8 - sw_f) / .6) ** 2
            fw = 1 / (1 + (kro_f * mu_wat) / (krw_f * mu_oil + 1e-9))
            fig = go.Figure(go.Scatter(x=sw_f, y=fw, mode="lines", name="fw", line=dict(color=COLORS["blue"], width=3)))
            fig.update_xaxes(title_text="Sw"); fig.update_yaxes(title_text=L("Water fractional flow, fw", "الكسر الجاري للماء fw"), range=[0, 1])
            plotly_chart(fig, 380)

    with st.expander(L("08  Radial flow · Darcy", "08  الجريان الشعاعي · دارسي")):
        c = st.columns(4)
        k_d = c[0].number_input(L("Permeability (md)", "النفاذية (md)"), value=50.0, key="d_k")
        h_d = c[1].number_input(L("Net pay (ft)", "صافي السماكة المنتجة (قدم)"), value=30.0, key="d_h")
        pr_d = c[2].number_input(L("Reservoir pressure (psi)", "ضغط المكمن (psi)"), value=2500.0, key="d_pr")
        pwf_d = c[3].number_input(L("Flowing bottom-hole pressure (psi)", "ضغط القاع المتدفق (psi)"), value=1500.0, key="d_pwf")
        c = st.columns(4)
        mu_d = c[0].number_input(L("Viscosity (cP)", "اللزوجة (cP)"), value=1.2, key="d_mu")
        bo_d = c[1].number_input("Bo (rb/STB)", value=1.15, key="d_bo")
        re_d = c[2].number_input(L("Drainage radius (ft)", "نصف قطر التصريف (قدم)"), value=1490.0, key="d_re")
        skin_d = c[3].number_input(L("Skin factor", "معامل القشرة"), value=2.0, key="d_skin")
        if run_module("tool_darcy", run_label):
            q_darcy = (7.08e-3 * k_d * h_d * (pr_d - pwf_d)) / (mu_d * bo_d * (np.log(re_d / .328) - .75 + skin_d))
            show_metrics([(L("Theoretical radial-flow rate", "معدل الجريان الشعاعي النظري"), f"{q_darcy:.2f}", "STB/D", COLORS["blue"])])

    with st.expander(L("09  Productivity index & AOF", "09  دليل الإنتاجية والتدفق عند الفتح المطلق")):
        c = st.columns(3)
        q_pi = c[0].number_input(L("Test rate (STB/D)", "معدل الاختبار (STB/D)"), value=1200.0, key="pi_q")
        pr_pi = c[1].number_input(L("Reservoir pressure (psi)", "ضغط المكمن (psi)"), value=2800.0, key="pi_pr")
        pwf_pi = c[2].number_input(L("Flowing bottom-hole pressure (psi)", "ضغط القاع المتدفق (psi)"), value=1800.0, key="pi_pwf")
        if run_module("tool_pi", run_label):
            if pr_pi > pwf_pi:
                j_pi = q_pi / (pr_pi - pwf_pi)
                show_metrics([(L("Productivity index, PI", "دليل الإنتاجية PI"), f"{j_pi:.2f}", "STB/D/psi", COLORS["blue"]), (L("Absolute open flow, AOF", "التدفق عند الفتح المطلق AOF"), f"{j_pi * pr_pi:.0f}", "STB/D", COLORS["green"])])
            else:
                st.error(L("Reservoir pressure must exceed Pwf.", "يجب أن يكون ضغط المكمن أكبر من Pwf."))

    with st.expander(L("10  Gas initially in place", "10  الغاز الأصلي في المكمن")):
        c = st.columns(5)
        a_g = c[0].number_input(L("Area (acres)", "المساحة (فدان)"), value=640.0, key="g_a")
        h_g = c[1].number_input(L("Thickness (ft)", "السماكة (قدم)"), value=50.0, key="g_h")
        p_g = c[2].number_input(L("Porosity (%)", "المسامية (%)"), value=15.0, key="g_p")
        sw_g = c[3].number_input(L("Water saturation (%)", "التشبع المائي (%)"), value=20.0, key="g_sw")
        bgi_g = c[4].number_input("Bgi (rcf/scf)", value=.005, key="g_bgi", format="%.4f")
        if run_module("tool_giip", run_label):
            giip = 43560 * a_g * h_g * (p_g / 100) * (1 - sw_g / 100) / bgi_g
            show_metrics([(L("Gas initially in place, GIIP", "الغاز الأصلي في المكمن GIIP"), f"{giip / 1e9:.2f}", "BSCF", "#a78bfa")])

    with st.expander(L("11  API ↔ specific gravity", "11  التحويل بين كثافة API والكثافة النوعية")):
        api_conv = st.number_input(L("Oil API gravity", "كثافة الزيت API"), value=35.0, key="api_val")
        if run_module("tool_api", run_label):
            sg_conv = 141.5 / (131.5 + api_conv)
            show_metrics([(L("Specific gravity", "الكثافة النوعية"), f"{sg_conv:.3f}", "", COLORS["blue"]), (L("Oil density", "كثافة الزيت"), f"{sg_conv * 62.4:.1f}", "lb/ft³", COLORS["amber"])])

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown(f'<footer class="sr-footer">{logo_img(22)}<span>{L("Sirte Oil Company · Reservoir Engineering Department", "شركة سرت لإنتاج وتصنيع النفط والغاز · إدارة هندسة المكامن")}<br>{L("Powered by Nasr Balash · Engineering review by Mohsen Ali · Reservoir Atlas V2.0", "تطوير نصر بلاش · المراجعة الهندسية محسن علي · أطلس المكامن V2.0")}</span></footer>', unsafe_allow_html=True)
