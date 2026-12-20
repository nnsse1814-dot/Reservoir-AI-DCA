import base64
import importlib
import io
import os
import tempfile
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
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import petrolib
    PETROLIB_AVAILABLE = True
    PETROLIB_VER = getattr(petrolib, "__version__", "2.x")
except Exception:
    petrolib = None
    PETROLIB_AVAILABLE = False
    PETROLIB_VER = ""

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
st.session_state.setdefault("log_loader_used", "")

with st.sidebar:
    st.markdown('<div class="settings-label">INTERFACE / الواجهة</div>', unsafe_allow_html=True)
    selected_language = st.selectbox("Language / اللغة", ["English", "العربية"], key="language")
    selected_theme = st.radio("Theme / المظهر", ["Dark", "Light"], horizontal=True, key="theme")

LANG = "ar" if selected_language == "العربية" else "en"
DARK = selected_theme == "Dark"


def L(english: str, arabic: str) -> str:
    return arabic if LANG == "ar" else english


# Language-independent internal option codes (prevents state resets on language switch)
PROD_MODE_CODES = ["monthly_vol", "daily", "monthly_rate"]
OUTLIER_CODES = ["flag", "replace", "remove"]
SCALE_CODES = ["log", "linear"]


def fmt_prod_mode(code: str) -> str:
    return {
        "monthly_vol": L("Monthly volume (STB/Month)", "حجم شهري (STB/Month)"),
        "daily": L("Daily volume (STB/day produced)", "حجم يومي منتَج (STB/day)"),
        "monthly_rate": L("Monthly avg daily rate (STB/D)", "معدل يومي بصفوف شهرية (STB/D)"),
    }.get(code, code)


def fmt_outlier_action(code: str) -> str:
    return {
        "flag": L("Flag only (keep values)", "تمييز فقط دون تعديل"),
        "replace": L("Auto-fix (replace with rolling median)", "تصحيح تلقائي بالوسيط المتحرك"),
        "remove": L("Remove outlier rows", "حذف الصفوف الشاذة"),
    }.get(code, code)


def fmt_scale(code: str) -> str:
    return {
        "log": L("Logarithmic", "لوغاريتمي"),
        "linear": L("Linear", "خطي"),
    }.get(code, code)


def run_module(key: str, label: str) -> bool:
    """Keep results hidden until user clicks the calculate button."""
    state_key = f"ran_{key}"
    st.session_state.setdefault(state_key, False)
    if st.button(label, key=f"run_{key}", type="primary", width="stretch"):
        st.session_state[state_key] = True
    return bool(st.session_state[state_key])


def check_required(fields: dict[str, object]) -> bool:
    """Verify that all required user inputs have been filled."""
    missing = [name for name, val in fields.items() if val is None]
    if missing:
        st.warning(
            L(
                f"Please enter all required values before calculating: {', '.join(missing)}",
                f"يرجى إدخال جميع القيم المطلوبة قبل الحساب: {'، '.join(missing)}",
            )
        )
        return False
    return True


def sync_choice(key: str, options: list[str], default_idx: int = 0) -> None:
    """Ensure session_state value is valid in current options."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[default_idx]


def deduplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure unique, stripped string column names to avoid DataFrame/Series collisions."""
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for c in df.columns:
        name = str(c).strip() or "Column"
        if name in seen:
            seen[name] += 1
            new_cols.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            new_cols.append(name)
    out = df.copy()
    out.columns = new_cols
    return out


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
.panel-title {{ color:var(--soft);font-size:11px;font-weight:650;margin-bottom:8px; }}
.subsection {{ display:flex;align-items:center;gap:8px;margin:18px 0 10px;font-size:12px;font-weight:650; }}
.subsection:before {{ width:3px;height:14px;content:'';background:var(--blue);border-radius:5px; }}
.empty {{ padding:38px 24px;margin:18px 0;text-align:center;background:radial-gradient(ellipse 55% 70% at 50% 0%,rgba(91,140,255,.08),transparent),var(--surface);border:1px dashed var(--border);border-radius:15px; }}
.empty h3 {{ font-size:18px;margin:8px 0; }}
.empty p {{ color:var(--muted);font-size:11px;line-height:1.8;max-width:600px;margin:0 auto; }}
[data-testid="stPlotlyChart"] {{ padding:6px;background:var(--surface);border:1px solid var(--border);border-radius:14px;overflow:hidden; }}
[data-testid="stDataFrame"],[data-testid="stTable"] {{ border:1px solid var(--border);border-radius:11px;overflow:hidden; }}
[data-testid="stFileUploaderDropzone"] {{ background:var(--input);border:1px dashed var(--border);border-radius:11px;padding:17px 12px; }}
[data-testid="stExpander"] {{ background:var(--surface);border:1px solid var(--border);border-radius:12px;margin-bottom:9px; }}
[data-testid="stExpander"] details {{ border:0; }}
[data-testid="stExpander"] summary {{ color:var(--soft);font-size:11px;font-weight:600; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ background:var(--surface);border-color:var(--border) !important;border-radius:13px; }}
.stTextInput input,.stNumberInput input,[data-testid="stSelectbox"] [data-baseweb="select"]>div {{ min-height:39px;color:var(--text);background:var(--input);border:1px solid var(--border);border-radius:9px;font-size:11px; }}
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button {{ min-height:39px;color:#f7faff;background:linear-gradient(180deg,#6d9cff,#4b7bec);border:1px solid rgba(151,181,255,.3);border-radius:9px;font-size:10px;font-weight:650;box-shadow:0 6px 17px rgba(40,88,183,.16); }}
.stButton>button:hover,.stDownloadButton>button:hover {{ transform:translateY(-1px);border-color:#9db9ff; }}
.stTabs [role="tablist"] {{ position:sticky;z-index:40;top:2.8rem;gap:4px;padding:5px;background:{'rgba(8,15,27,.92)' if DARK else 'rgba(250,252,255,.93)'};border:1px solid var(--border);border-radius:12px;backdrop-filter:blur(16px);overflow-x:auto; }}
.stTabs [role="tab"] {{ height:auto;padding:10px 13px;color:var(--muted);border:0;border-radius:8px;font-size:10px;font-weight:600;white-space:nowrap; }}
.stTabs [role="tab"][aria-selected="true"] {{ color:var(--text);background:rgba(91,140,255,.15);box-shadow:inset 0 0 0 1px rgba(121,165,255,.2); }}
.stTabs [role="tablist"] [data-baseweb="tab-highlight"],.stTabs [role="tablist"] [data-baseweb="tab-border"] {{ display:none; }}
.sr-footer {{ display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;margin-top:40px;padding:28px 12px 18px;border-top:1px solid var(--border);text-align:center; }}
.sr-footer-author {{ font-size:15px;font-weight:700;color:var(--text);letter-spacing:.02em; }}
.sr-footer-author span {{ color:var(--blue);font-weight:800;font-size:15px; }}
.sr-footer-review {{ font-size:15px;font-weight:600;color:var(--soft); }}
.sr-footer-org {{ display:flex;align-items:center;justify-content:center;gap:10px;font-size:15px;color:var(--soft);font-weight:600;margin-top:6px; }}
.sr-footer-org img {{ width:30px;height:30px;object-fit:contain; }}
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
        return f'<img src="data:image/png;base64,{LOGO_B64}" width="{size}" height="{size}" style="width:{size}px;height:{size}px;object-fit:contain;" alt="Sirte Oil Company">'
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
# Engineering helper functions (Verified & Corrected)
# -----------------------------------------------------------------------------

def dranchuk_abou_kassem_z(p_pr: float, t_pr: float) -> float:
    """Gas Z-factor via Dranchuk & Abou-Kassem (1975) EOS using Newton-Raphson."""
    if p_pr <= 0 or t_pr <= 0:
        return 1.0
    a1, a2, a3, a4, a5 = 0.3265, -1.0700, -0.5339, 0.01569, -0.05165
    a6, a7, a8, a9 = 0.5475, -0.7361, 0.1844, 0.1056
    a10, a11 = 0.6134, 0.7210

    c1 = a1 + a2 / t_pr + a3 / (t_pr ** 3) + a4 / (t_pr ** 4) + a5 / (t_pr ** 5)
    c2 = a6 + a7 / t_pr + a8 / (t_pr ** 2)
    c3 = a9 * (a7 / t_pr + a8 / (t_pr ** 2))
    c4 = a10 / (t_pr ** 3)
    rhs = 0.27 * p_pr / t_pr

    rho = max(rhs, 1e-6)
    for _ in range(50):
        u = a11 * (rho ** 2)
        exp_u = np.exp(-min(u, 50.0))
        f_val = 1.0 + c1 * rho + c2 * (rho ** 2) - c3 * (rho ** 5) + c4 * (rho ** 2) * (1.0 + u) * exp_u - rhs / rho
        df_val = c1 + 2.0 * c2 * rho - 5.0 * c3 * (rho ** 4) + 2.0 * c4 * rho * (1.0 + u - u ** 2) * exp_u + rhs / (rho ** 2)
        if abs(df_val) < 1e-12:
            break
        step = f_val / df_val
        rho_new = max(rho - step, 1e-7)
        if abs(rho_new - rho) < 1e-8:
            rho = rho_new
            break
        rho = rho_new
    z = rhs / rho
    return float(np.clip(z, 0.05, 5.0))


def gas_pseudocritical_sutton(yg: float) -> tuple[float, float]:
    """Sutton (1985) gas pseudocritical pressure (psia) and temperature (°R)."""
    p_pc = 756.8 - 131.0 * yg - 3.6 * (yg ** 2)
    t_pc = 169.2 + 349.5 * yg - 74.0 * (yg ** 2)
    return float(p_pc), float(t_pc)


def arps_equation(t, qi, b, di):
    """Exact Arps decline handling exponential (b -> 0) and hyperbolic/harmonic (b > 0)."""
    t_arr = np.asarray(t, dtype=float)
    if b < 1e-4:
        return qi * np.exp(-di * t_arr)
    return qi / ((1.0 + b * di * t_arr) ** (1.0 / b))


def fix_two_digit_years(date_series: pd.Series) -> pd.Series:
    """Fix 2-digit historical years (e.g. 1961–1975) parsed by pandas as 2061–2075."""
    cutoff_year = pd.Timestamp.now().year + 10
    future_mask = date_series.dt.year > cutoff_year
    if future_mask.any():
        date_series = date_series.copy()
        date_series.loc[future_mask] = date_series.loc[future_mask] - pd.DateOffset(years=100)
    return date_series


# -----------------------------------------------------------------------------
# PetroLib open-source safe bridge (LAS reader + petrophysics fallback)
# -----------------------------------------------------------------------------

def load_las_via_petrolib(raw_bytes: bytes) -> tuple[pd.DataFrame | None, str]:
    """Try reading a LAS file via open-source petrolib first, then fall back to lasio."""
    if PETROLIB_AVAILABLE:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".las", delete=False) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name

            file_reader = getattr(petrolib, "file_reader", None)
            if file_reader is None:
                try:
                    file_reader = importlib.import_module("petrolib.file_reader")
                except Exception:
                    file_reader = None

            loader = (
                getattr(file_reader, "load_las", None)
                if file_reader is not None
                else getattr(petrolib, "load_las", None)
            )
            if callable(loader):
                res = loader(tmp_path)
                if isinstance(res, pd.DataFrame) and not res.empty:
                    df = res.reset_index() if res.index.name else res.copy()
                    return deduplicate_columns(df), f"PetroLib v{PETROLIB_VER}"
                if isinstance(res, tuple):
                    for item in res:
                        if isinstance(item, pd.DataFrame) and not item.empty:
                            df = item.reset_index() if item.index.name else item.copy()
                            return deduplicate_columns(df), f"PetroLib v{PETROLIB_VER}"
                        if hasattr(item, "df") and callable(item.df):
                            df = item.df().reset_index()
                            return deduplicate_columns(df), f"PetroLib v{PETROLIB_VER}"
                if hasattr(res, "df") and callable(res.df):
                    df = res.df().reset_index()
                    return deduplicate_columns(df), f"PetroLib v{PETROLIB_VER}"
        except Exception:
            pass
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    if LASIO_AVAILABLE:
        text = raw_bytes.decode("utf-8", errors="replace")
        df = lasio.read(io.StringIO(text)).df().reset_index()
        return deduplicate_columns(df), "lasio"

    return None, ""


# -----------------------------------------------------------------------------
# Smart curve & column matching + Auto-fill on LAS/Production upload
# -----------------------------------------------------------------------------

def match_column(columns: list[str], exact_list: list[str], partial_list: list[str], fallback_first: bool = False) -> str:
    lower_map = {str(c).strip().lower(): str(c) for c in columns}
    for pat in exact_list:
        if pat in lower_map:
            return lower_map[pat]
    for c in columns:
        low = str(c).strip().lower()
        if any(pat in low for pat in partial_list):
            return str(c)
    return str(columns[0]) if (fallback_first and columns) else "None"


def auto_populate_prod_state(df: pd.DataFrame) -> None:
    cols = [str(c) for c in df.columns]
    date_c = match_column(cols, ["date", "time", "prod_date", "month"], ["date", "time", "month", "year"])
    hrs_c = match_column(cols, ["on-stream hrs", "hours", "hrs", "uptime", "on_stream"], ["hour", "hrs", "on_stream", "uptime"])
    oil_c = match_column(cols, ["oil_rate_stbd", "oil", "qo", "oil rate", "oil_rate", "oil rate (stb/d)"], ["oil", "qo", "stb", "prod"])
    wat_c = match_column(cols, ["water_rate_stbd", "water", "qw", "water rate", "water_rate"], ["water", "qw", "wat"])
    gas_c = match_column(cols, ["gas_rate_mscfd", "gas", "qg", "gas rate", "gas_rate"], ["gas", "qg", "mcf", "mscf"])
    prs_c = match_column(cols, ["pressure", "pres", "bhp", "whp", "thp", "pr"], ["press", "bhp", "whp", "thp"])

    st.session_state["qc_date"] = date_c
    st.session_state["qc_hours"] = hrs_c
    st.session_state["qc_oil"] = oil_c
    st.session_state["qc_water"] = wat_c
    st.session_state["qc_gas"] = gas_c
    st.session_state["dca_time"] = date_c if date_c != "None" else (cols[0] if cols else "")
    st.session_state["dca_rate"] = oil_c if oil_c != "None" else (cols[-1] if cols else "")
    st.session_state["dca_water"] = wat_c
    st.session_state["dca_press"] = prs_c
    st.session_state.pop("dca_fit_start", None)
    st.session_state.pop("dca_fit_end", None)
    st.session_state["ran_qc"] = False
    st.session_state["ran_dca"] = False


def auto_populate_petro_state(df: pd.DataFrame) -> None:
    """Auto-detect LAS/log curves, depth interval, porosity method & baseline parameters."""
    cols = [str(c) for c in df.columns]
    depth_c = match_column(cols, ["dept", "depth", "md", "tvd", "tvdss", "index"], ["dept", "depth", "md"], fallback_first=True)
    gr_c = match_column(cols, ["gr", "sgr", "cgr", "gapi", "grc", "gr_edtc", "gamma"], ["gr", "gamma"])
    rt_c = match_column(cols, ["rt", "ild", "lld", "rd", "rdep", "at90", "af90", "m2rx", "resd", "hdrs", "res"], ["rt", "lld", "ild", "rdep", "res", "deep"])
    rhob_c = match_column(cols, ["rhob", "rhoz", "zden", "den", "bd", "denb"], ["rhob", "rhoz", "zden", "den"])
    nphi_c = match_column(cols, ["nphi", "tnph", "npor", "cnl", "cnc", "neu", "phin"], ["nphi", "tnph", "npor", "neu", "cnl"])
    dt_c = match_column(cols, ["dt", "dtc", "dtco", "ac", "sonic", "dt4p"], ["dt", "sonic", "ac"])

    st.session_state["p_depth"] = depth_c
    st.session_state["p_gr"] = gr_c
    st.session_state["p_rt"] = rt_c
    st.session_state["p_rhob"] = rhob_c
    st.session_state["p_nphi"] = nphi_c
    st.session_state["p_dt"] = dt_c

    tmp = df.copy()
    tmp.columns = cols
    tmp.replace([-999.25, -999, -9999], np.nan, inplace=True)
    d_vals = pd.to_numeric(tmp[depth_c], errors="coerce").dropna() if depth_c != "None" else pd.Series(dtype=float)

    has_rhob = rhob_c != "None" and pd.to_numeric(tmp[rhob_c], errors="coerce").notna().sum() > 5
    has_nphi = nphi_c != "None" and pd.to_numeric(tmp[nphi_c], errors="coerce").notna().sum() > 5
    has_dt = dt_c != "None" and pd.to_numeric(tmp[dt_c], errors="coerce").notna().sum() > 5

    if has_rhob and has_nphi:
        st.session_state["p_por_m"] = "Neutron-Density (RMS)"
    elif has_rhob:
        st.session_state["p_por_m"] = "Density"
    elif has_dt:
        st.session_state["p_por_m"] = "Sonic (Wyllie)"
    else:
        st.session_state["p_por_m"] = "Density"

    rho_ma_est = 2.65
    dt_ma_est = 55.5
    if has_rhob:
        rhob_s = pd.to_numeric(tmp[rhob_c], errors="coerce")
        if gr_c != "None":
            gr_s = pd.to_numeric(tmp[gr_c], errors="coerce")
            clean_mask = gr_s <= gr_s.quantile(0.35)
            med_rho = float(rhob_s[clean_mask].median()) if clean_mask.any() else float(rhob_s.median())
        else:
            med_rho = float(rhob_s.median())
        if 2.67 <= med_rho <= 2.82:
            rho_ma_est = 2.71
            dt_ma_est = 47.5

    st.session_state["p_vsh_m"] = "Larionov (Tertiary)"
    st.session_state["p_rhoma"] = rho_ma_est
    st.session_state["p_rhofl"] = 1.00
    st.session_state["p_dtma"] = dt_ma_est
    st.session_state["p_rw"] = 0.050
    st.session_state["p_a"] = 1.0
    st.session_state["p_m"] = 2.0
    st.session_state["p_n"] = 2.0
    st.session_state["p_vsh_cut"] = 0.40
    st.session_state["p_por_cut"] = 0.10
    st.session_state["p_sw_cut"] = 0.50

    if not d_vals.empty:
        st.session_state["p_top"] = round(float(d_vals.min()), 2)
        st.session_state["p_base"] = round(float(d_vals.max()), 2)
    else:
        st.session_state["p_top"] = 0.0
        st.session_state["p_base"] = 100.0

    st.session_state.pop("evaluated_zone", None)
    st.session_state.pop("evaluated_archie", None)
    st.session_state["ran_petro_eval"] = False
    st.session_state["ran_petro_xplot"] = False


# Process any deferred state initializations safely BEFORE widgets are created
if st.session_state.pop("pending_prod_init", False) and st.session_state.production_df is not None:
    auto_populate_prod_state(st.session_state.production_df)

if st.session_state.pop("pending_clean_to_dca", False):
    clean_payload = st.session_state.pop("clean_payload_df", None)
    clean_mode = st.session_state.pop("clean_payload_mode", "daily")
    if clean_payload is not None:
        st.session_state.production_df = clean_payload.copy()
        base_name = st.session_state.production_name or "Production"
        if not base_name.startswith("CLEAN_"):
            st.session_state.production_name = f"CLEAN_{base_name}"
        auto_populate_prod_state(clean_payload)
        synced_mode = "monthly_rate" if clean_mode != "daily" else "daily"
        st.session_state["dca_mode_code"] = synced_mode
        st.session_state["qc_mode_code"] = synced_mode
        st.session_state["clean_sent_notice"] = True


# -----------------------------------------------------------------------------
# Data readers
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

        keywords = ["date", "oil", "rate", "qo", "time", "stb"]
        cols_lower = [str(c).strip().lower() for c in df.columns]
        has_valid_header = any(k in c for c in cols_lower for k in keywords) and not all(c.startswith("unnamed") for c in cols_lower)

        if not has_valid_header:
            header_idx = -1
            for i in range(min(15, len(df))):
                row_values = [str(value).strip().lower() for value in df.iloc[i].values]
                if any(key in value for value in row_values for key in keywords):
                    header_idx = i
                    break
            if header_idx != -1:
                df.columns = df.iloc[header_idx]
                df = df.iloc[header_idx + 1:].reset_index(drop=True)

        df = df.loc[:, df.columns.notna()].copy()
        return deduplicate_columns(df)
    except Exception as exc:
        st.error(f"{L('Could not read production data', 'تعذر قراءة بيانات الإنتاج')}: {exc}")
        return None


def read_log_data(uploaded_file) -> tuple[pd.DataFrame | None, str]:
    try:
        uploaded_file.seek(0)
        name = uploaded_file.name.lower()
        if name.endswith(".las"):
            if not PETROLIB_AVAILABLE and not LASIO_AVAILABLE:
                st.error(L("Install petrolib or lasio to read LAS files.", "ثبّت مكتبة petrolib أو lasio لقراءة ملفات LAS."))
                return None, ""
            raw_bytes = uploaded_file.read()
            return load_las_via_petrolib(raw_bytes)
        if name.endswith(".csv"):
            return deduplicate_columns(pd.read_csv(uploaded_file)), "CSV"
        if name.endswith((".xls", ".xlsx")):
            return deduplicate_columns(pd.read_excel(uploaded_file)), "Excel"
        return None, ""
    except Exception as exc:
        st.error(f"{L('Could not read well log', 'تعذر قراءة المجس البئري')}: {exc}")
        return None, ""


def production_upload(key: str) -> None:
    sig_key = f"file_sig_{key}"
    left, right = st.columns([2, 1])
    with left:
        file = st.file_uploader(L("Upload production file (OFM)", "تحميل ملف بيانات الإنتاج (OFM)"), type=["csv", "xlsx", "xls"], key=key)
        if file is not None:
            sig = f"{file.name}_{file.size}"
            if st.session_state.get(sig_key) != sig:
                data = smart_read_ofm(file)
                if data is not None and not data.empty:
                    st.session_state.production_df = data
                    st.session_state.production_name = file.name
                    st.session_state[sig_key] = sig
                    st.session_state["pending_prod_init"] = True
                    st.rerun()
        else:
            st.session_state[sig_key] = ""
    with right:
        template = pd.DataFrame({"Date": ["2026-01-01", "2026-01-02"], "On-Stream Hrs": [24, 24], "Oil Rate (STB/D)": [1500, 1485.5], "Water Rate (STB/D)": [200, 210], "Gas Rate (Mscf/D)": [500, 495]})
        download_csv(L("Download production template", "تنزيل قالب الإنتاج"), template, "Production_Template.csv", f"template_{key}")
        st.caption(L("CSV, XLSX, XLS · columns auto-detected on upload", "CSV وXLSX وXLS · يتم التعرف على الأعمدة تلقائياً"))


def log_upload(key: str) -> None:
    sig_key = f"file_sig_{key}"
    left, right = st.columns([2, 1])
    with left:
        file = st.file_uploader(L("Upload well log (LAS, CSV, Excel)", "تحميل المجس البئري (LAS أو CSV أو Excel)"), type=["las", "csv", "xlsx", "xls"], key=key)
        if file is not None:
            sig = f"{file.name}_{file.size}"
            if st.session_state.get(sig_key) != sig:
                data, loader_name = read_log_data(file)
                if data is not None and not data.empty:
                    st.session_state.log_df = data
                    st.session_state.log_name = file.name
                    st.session_state[sig_key] = sig
                    st.session_state.log_loader_used = loader_name
                    auto_populate_petro_state(data)
        else:
            st.session_state[sig_key] = ""
    with right:
        template = pd.DataFrame({"DEPTH": [3000, 3000.5], "GR": [45.2, 46.1], "RT": [10.5, 11.2], "RHOB": [2.25, 2.26], "NPHI": [.15, .14], "DT": [72, 71.5]})
        download_csv(L("Download log template", "تنزيل قالب المجس"), template, "WellLog_Template.csv", f"template_{key}")
        st.caption(L("Curves, depth zone & parameters auto-filled on upload", "تعبئة المنحنيات والعمق والمعاملات تلقائياً عند الرفع"))


# -----------------------------------------------------------------------------
# Production QC and surveillance (Monthly/Daily + Audit + Cleaner)
# -----------------------------------------------------------------------------

def hampel_filter(series: pd.Series, window: int = 15, k: float = 4.0) -> pd.Series:
    min_p = max(3, min(5, window // 2))
    med = series.rolling(window, center=True, min_periods=min_p).median()
    mad = (series - med).abs().rolling(window, center=True, min_periods=min_p).median()
    floor = max(float(series.abs().median()) * 0.01, 1e-6)
    sigma = 1.4826 * mad.clip(lower=floor)
    return (series - med).abs() > k * sigma


def perform_data_qc(
    df: pd.DataFrame,
    date_col: str,
    hrs_col: str,
    oil_col: str,
    water_col: str,
    gas_col: str,
    data_mode: str = "daily",
    min_hrs: float = 2.0,
    max_hrs: float = 24.0,
):
    work = df.copy()
    for col in [hrs_col, oil_col, water_col, gas_col]:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    bad_dates = int(work[date_col].isna().sum())
    work = work.dropna(subset=[date_col]).copy()
    work[date_col] = fix_two_digit_years(work[date_col])
    work = work.sort_values(date_col).reset_index(drop=True)

    for col in [hrs_col, oil_col, water_col, gas_col]:
        work[col] = work[col].fillna(0.0)

    total_rows = len(work)
    work["is_dup"] = work.duplicated(subset=[date_col], keep="last")
    work["shut_in"] = ((work[hrs_col] == 0) | (work[oil_col] == 0)) if data_mode == "daily" else (work[oil_col] == 0)
    work["partial_lt_min"] = (work[hrs_col] > 0) & (work[hrs_col] < min_hrs) if data_mode == "daily" else False
    work["hrs_gt_24"] = (work[hrs_col] > max_hrs) if data_mode == "daily" else False
    work["neg_volume"] = (work[[oil_col, water_col, gas_col]] < 0).any(axis=1)

    issues = []
    for _, row in work.iterrows():
        reasons = []
        if row["is_dup"]:
            reasons.append("Duplicate date")
        if row["neg_volume"]:
            reasons.append("Negative volume")
        if row["shut_in"]:
            reasons.append("Shut-in / zero oil")
        if row["partial_lt_min"]:
            reasons.append(f"Partial hrs < {min_hrs}")
        if row["hrs_gt_24"]:
            reasons.append("Hours > 24")
        if reasons:
            issues.append({
                "Date": row[date_col].strftime("%Y-%m-%d"),
                "Oil": row[oil_col],
                "Water": row[water_col],
                "Gas": row[gas_col],
                "Hours": row[hrs_col],
                "Issue": " | ".join(reasons),
            })

    valid_mask = (~work["is_dup"]) & (~work["neg_volume"]) & (work[oil_col] > 0)
    if data_mode == "daily":
        valid_mask = valid_mask & (work[hrs_col] >= min_hrs)

    valid = work[valid_mask].copy().set_index(date_col, drop=False)
    audit = {
        "total": total_rows,
        "bad_dates": bad_dates,
        "duplicates": int(work["is_dup"].sum()),
        "shut": int(work["shut_in"].sum()),
        "partial": int(work["partial_lt_min"].sum()),
        "negative": int(work["neg_volume"].sum()),
        "over24": int(work["hrs_gt_24"].sum()),
        "valid": len(valid),
    }
    issues_df = pd.DataFrame(issues)
    return valid, audit, issues_df


def calculate_surveillance_metrics(
    df: pd.DataFrame,
    date_col: str,
    hrs_col: str,
    oil_col: str,
    water_col: str,
    gas_col: str,
    data_mode: str = "daily",
    outlier_action: str = "flag",
):
    p = df.copy()
    if data_mode == "monthly_vol":
        days_m = p[date_col].dt.days_in_month.astype(float)
        p["q_o"] = p[oil_col] / days_m
        p["q_w"] = p[water_col] / days_m
        p["q_g"] = p[gas_col] / days_m
        p["Np"] = p[oil_col].cumsum()
        win_hampel, roll_win = 7, 6
    elif data_mode == "monthly_rate":
        days_m = p[date_col].dt.days_in_month.astype(float)
        p["q_o"] = p[oil_col]
        p["q_w"] = p[water_col]
        p["q_g"] = p[gas_col]
        p["Np"] = (p[oil_col] * days_m).cumsum()
        win_hampel, roll_win = 7, 6
    else:
        h = p[hrs_col].clip(lower=1e-6, upper=24.0)
        p["q_o"] = p[oil_col] / h * 24.0
        p["q_w"] = p[water_col] / h * 24.0
        p["q_g"] = p[gas_col] / h * 24.0
        p["Np"] = p[oil_col].cumsum()
        win_hampel, roll_win = 15, 30

    total_liq = (p["q_o"] + p["q_w"]).replace(0, np.nan)
    p["WC"] = (p["q_w"] / total_liq).fillna(0.0)
    p["WOR"] = (p["q_w"] / p["q_o"].replace(0, np.nan)).fillna(0.0)
    p["GOR"] = (p["q_g"] / p["q_o"].replace(0, np.nan)).fillna(0.0)
    p["out_GOR"] = hampel_filter(p["GOR"], window=win_hampel)
    p["out_WC"] = hampel_filter(p["WC"], window=win_hampel)

    sm = p[["q_o", "q_w", "WC", "WOR", "GOR"]].rolling(roll_win, center=True, min_periods=3).median()

    cleaned = p.copy()
    if outlier_action == "remove":
        cleaned = cleaned[~(cleaned["out_GOR"] | cleaned["out_WC"])].copy()
    elif outlier_action == "replace":
        gor_med_fill = sm["GOR"].fillna(p["GOR"].median())
        wc_med_fill = sm["WC"].fillna(p["WC"].median())
        cleaned.loc[cleaned["out_GOR"], "GOR"] = gor_med_fill.loc[cleaned["out_GOR"]]
        cleaned.loc[cleaned["out_GOR"], "q_g"] = cleaned.loc[cleaned["out_GOR"], "q_o"] * cleaned.loc[cleaned["out_GOR"], "GOR"]
        cleaned.loc[cleaned["out_WC"], "WC"] = wc_med_fill.loc[cleaned["out_WC"]]
        wc_safe = cleaned.loc[cleaned["out_WC"], "WC"].clip(0.0, 0.999)
        cleaned.loc[cleaned["out_WC"], "q_w"] = cleaned.loc[cleaned["out_WC"], "q_o"] * (wc_safe / (1.0 - wc_safe))
        cleaned["WOR"] = (cleaned["q_w"] / cleaned["q_o"].replace(0, np.nan)).fillna(0.0)

    sm_clean = cleaned[["q_o", "q_w", "WC", "WOR", "GOR"]].rolling(roll_win, center=True, min_periods=3).median()
    return p, sm, cleaned, sm_clean


def surveillance_dashboard(p: pd.DataFrame, sm: pd.DataFrame, trend_label: str, show_outliers: bool = True) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            L("Daily oil rate (STB/D)", "معدل الزيت اليومي (STB/D)"),
            L("Water cut (%)", "القطع المائي (%)"),
            L("Gas–oil ratio, GOR (Gas unit / STB)", "نسبة الغاز إلى الزيت GOR (وحدة الغاز / STB)"),
            L("Cumulative oil, Np (STB)", "الإنتاج التراكمي للزيت Np (STB)"),
        ),
        vertical_spacing=.16, horizontal_spacing=.11,
    )
    fig.add_trace(go.Scatter(x=p.index, y=p["q_o"], mode="markers", name=L("Oil rate", "معدل الزيت"), marker=dict(color="#8494aa", size=4, opacity=.45)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm["q_o"], mode="lines", name=trend_label, line=dict(color=COLORS["green"], width=2.5)), row=1, col=1)
    fig.update_yaxes(type="log", title_text="STB/D", row=1, col=1)

    fig.add_trace(go.Scatter(x=p.index, y=p["WC"] * 100, mode="markers", name=L("WC (%)", "القطع المائي (%)"), marker=dict(color="#8494aa", size=4, opacity=.42)), row=1, col=2)
    fig.add_trace(go.Scatter(x=sm.index, y=sm["WC"] * 100, mode="lines", name=f"WC {trend_label}", line=dict(color=COLORS["blue"], width=2.6)), row=1, col=2)
    fig.update_yaxes(title_text=L("Water cut (%)", "القطع المائي (%)"), range=[0, 105], row=1, col=2)

    fig.add_trace(go.Scatter(x=p.index, y=p["GOR"], mode="markers", name="GOR", marker=dict(color="#8494aa", size=4, opacity=.45)), row=2, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm["GOR"], mode="lines", name=f"GOR {trend_label}", line=dict(color=COLORS["amber"], width=2.5)), row=2, col=1)
    fig.update_yaxes(title_text=L("Gas unit / STB", "وحدة الغاز / STB"), row=2, col=1)
    if show_outliers:
        outliers = p[p["out_GOR"]]
        fig.add_trace(go.Scatter(x=outliers.index, y=outliers["GOR"], mode="markers", name=L("GOR outliers", "قيم GOR الشاذة"), marker=dict(color=COLORS["rose"], symbol="x", size=6)), row=2, col=1)

    fig.add_trace(go.Scatter(x=p.index, y=p["Np"], mode="lines", name="Np", line=dict(color=COLORS["blue"], width=2.2), fill="tozeroy"), row=2, col=2)
    fig.update_layout(height=700, hovermode="x unified", showlegend=True)
    return fig


# -----------------------------------------------------------------------------
# Sidebar project data
# -----------------------------------------------------------------------------
st.sidebar.markdown(f'<div class="sr-brand"><div class="sr-brand-logo">{logo_img(38)}</div><div><strong>SIRTE</strong><span>{L("Reservoir Atlas · V1.0", "أطلس سرت للمكامن · V1.0")}</span></div></div>', unsafe_allow_html=True)
with st.sidebar.expander(L("01  Project setup", "01  إعداد المشروع"), expanded=True):
    field_name = st.text_input(L("Field name", "اسم الحقل"), placeholder=L("e.g. El-Khair Field", "مثال: حقل الخير"))
    well_name = st.text_input(L("Well name", "اسم البئر"), placeholder=L("e.g. A7H-LP3D", "مثال: A7H-LP3D"))

report_tag = " | ".join(filter(None, [f"{L('Field', 'حقل')}: {field_name}" if field_name else "", f"{L('Well', 'بئر')}: {well_name}" if well_name else ""])) or L("Project Data", "بيانات المشروع")

st.markdown(f'''<section class="sr-hero"><div class="sr-hero-main"><div class="sr-hero-logo">{logo_img(63)}</div><div><div class="sr-eyebrow"><i></i>{L("Sirte Oil Company · Integrated reservoir engineering", "شركة سرت لإنتاج وتصنيع النفط والغاز · هندسة المكامن المتكاملة")}</div><h1>{L("Sirte Reservoir <span>Atlas</span>", "أطلس سرت <span>للمكامن</span>")}</h1><p>{L("Formation evaluation, production surveillance, forecasting, and reservoir-fluid analysis in one interactive workspace.", "تقييم التكوينات، ومراقبة أداء الآبار، وتوقّع الإنتاج، وتحليل موائع المكامن في بيئة عمل تفاعلية واحدة.")}</p></div></div><div class="sr-hero-footer"><div class="sr-stats"><div class="sr-stat"><strong>07</strong><span>{L("Workspaces", "مساحات عمل")}</span></div><div class="sr-stat"><strong>12</strong><span>{L("RE tools", "أداة مكمنية")}</span></div><div class="sr-stat"><strong>02</strong><span>{L("Languages", "لغتان")}</span></div><div class="sr-stat"><strong>AI</strong><span>{L("Assisted analysis", "تحليل مساند")}</span></div></div><div class="sr-project">{escape(report_tag)}</div></div></section>''', unsafe_allow_html=True)

if st.session_state.pop("clean_sent_notice", False):
    st.success(L("Clean dataset loaded into Tab 03 (Decline Curve). Switch to Tab 03 to forecast.", "تم إرسال البيانات النظيفة بنجاح إلى تبويب 03 (منحنى التناقص). انتقل إلى تبويب 03 لبدء التوقّع."))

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
# 01 — Production QC (Audit + Clean + Export + Send to DCA)
# =============================================================================
with TABS[0]:
    section_header(
        "01",
        L("Production surveillance & data QC", "مراقبة أداء الإنتاج وضبط جودته"),
        L("Audit OFM data, detect duplicates, shut-ins, negative values and outliers, fix them automatically, and export clean daily-normalized data ready for DCA.", "فحص بيانات الإنتاج، وكشف التكرار والإغلاقات والقيم السالبة والشاذة وتصحيحها، ثم تنزيل ملف نظيف أو إرساله مباشرة لتحليل منحنى التناقص."),
        L("Audit & Clean", "فحص وتنظيف"),
    )
    production_upload("qc_upload")
    df_qc = st.session_state.production_df
    if df_qc is None or df_qc.empty:
        empty_state(L("Start with production data", "ابدأ بتحميل بيانات الإنتاج"), L("Upload an OFM export above to audit errors and generate a clean dataset.", "حمّل ملف الإنتاج أعلاه لكشف الأخطاء وإنتاج بيانات نظيفة."))
    else:
        st.caption(f"{L('Active file', 'الملف النشط')}: **{st.session_state.production_name}** · {len(df_qc):,} {L('rows', 'صف')}")
        raw_columns = [str(column) for column in df_qc.columns]
        options = ["None"] + raw_columns
        for k in ["qc_date", "qc_hours", "qc_oil", "qc_water", "qc_gas"]:
            sync_choice(k, options)

        sync_choice("qc_mode_code", PROD_MODE_CODES, 0)
        sync_choice("qc_out_code", OUTLIER_CODES, 0)

        c1, c2, c3 = st.columns(3)
        date_col = c1.selectbox(L("Production date", "تاريخ الإنتاج"), options, key="qc_date")
        oil_col = c2.selectbox(L("Oil column", "عمود الزيت"), options, key="qc_oil")
        data_mode = c3.selectbox(L("Data format / unit", "صيغة ووحدة البيانات"), PROD_MODE_CODES, format_func=fmt_prod_mode, key="qc_mode_code")

        c4, c5, c6 = st.columns(3)
        water_col = c4.selectbox(L("Water column (optional)", "عمود الماء (اختياري)"), options, key="qc_water")
        gas_col = c5.selectbox(L("Gas column (optional)", "عمود الغاز (اختياري)"), options, key="qc_gas")
        hrs_col = c6.selectbox(L("On-stream hours (daily only)", "ساعات التشغيل (لليومي فقط)"), options, key="qc_hours")

        out_action = st.radio(L("Outlier cleaning action (GOR / WC)", "إجراء تنظيف القيم الشاذة (GOR / WC)"), OUTLIER_CODES, format_func=fmt_outlier_action, horizontal=True, key="qc_out_code")

        if run_module("qc", L("Run QC audit & clean data", "تشغيل فحص الجودة وتنظيف البيانات")):
            if date_col == "None" or oil_col == "None":
                st.error(L("Map production date and oil column.", "اربط عمود التاريخ وعمود الزيت."))
            else:
                work = df_qc.copy()
                work.columns = raw_columns
                hrs_use = "__hours" if hrs_col == "None" else hrs_col
                water_use = "__water" if water_col == "None" else water_col
                gas_use = "__gas" if gas_col == "None" else gas_col
                if hrs_use == "__hours":
                    work[hrs_use] = 24.0
                if water_use == "__water":
                    work[water_use] = 0.0
                if gas_use == "__gas":
                    work[gas_use] = 0.0

                valid, audit, issues_df = perform_data_qc(work, date_col, hrs_use, oil_col, water_use, gas_use, data_mode=data_mode)
                if valid.empty:
                    st.error(L("No valid producing records remain after QC.", "لا توجد سجلات إنتاج صالحة بعد فحص الجودة."))
                else:
                    p, sm, cleaned, sm_clean = calculate_surveillance_metrics(
                        valid, date_col, hrs_use, oil_col, water_use, gas_use, data_mode=data_mode, outlier_action=out_action
                    )
                    n_outliers = int((p["out_GOR"] | p["out_WC"]).sum())
                    show_metrics([
                        (L("Total records", "إجمالي السجلات"), f"{audit['total']:,}", "", "#a78bfa"),
                        (L("Duplicates / Negative", "مكرر / سالب"), f"{audit['duplicates'] + audit['negative']:,}", "", COLORS["rose"]),
                        (L("Shut-in / Screened", "إغلاق / مستبعد"), f"{audit['shut'] + audit['partial']:,}", "", COLORS["amber"]),
                        (L("GOR / WC outliers", "قيم شاذة"), f"{n_outliers:,}", "", "#22d3ee"),
                        (L("Clean valid records", "السجلات النظيفة الصالحة"), f"{len(cleaned):,}", "", COLORS["green"]),
                    ])

                    trend_lbl = L("6-month median", "وسيط 6 أشهر") if data_mode != "daily" else L("30-day median", "وسيط 30 يومًا")
                    plot_df = p if out_action == "flag" else cleaned
                    plot_sm = sm if out_action == "flag" else sm_clean
                    plotly_chart(surveillance_dashboard(plot_df, plot_sm, trend_lbl, show_outliers=(out_action == "flag")))

                    with st.expander(L(f"Detailed QC error report ({len(issues_df)} flagged rows)", f"تقرير الأخطاء المفصّل ({len(issues_df)} صف به مشكلة)"), expanded=False):
                        if issues_df.empty and n_outliers == 0:
                            st.success(L("No structural data errors detected.", "لم يتم العثور على أخطاء هيكلية في البيانات."))
                        else:
                            if not issues_df.empty:
                                st.dataframe(issues_df, width="stretch", height=240, hide_index=True)
                            if n_outliers > 0:
                                out_view = p[p["out_GOR"] | p["out_WC"]][["q_o", "q_w", "WC", "GOR", "out_GOR", "out_WC"]].copy()
                                out_view.insert(0, "Date", out_view.index.strftime("%Y-%m-%d"))
                                st.caption(L("Detected GOR / Water Cut statistical outliers:", "القيم الشاذة المكتشفة في GOR والقطع المائي:"))
                                st.dataframe(out_view, width="stretch", height=200, hide_index=True)

                    clean_export = pd.DataFrame({
                        "Date": cleaned.index.strftime("%Y-%m-%d"),
                        "Oil_Rate_STBD": np.round(cleaned["q_o"].values, 2),
                        "Water_Rate_STBD": np.round(cleaned["q_w"].values, 2),
                        "Gas_Rate_PerDay": np.round(cleaned["q_g"].values, 2),
                        "Water_Cut_pct": np.round(cleaned["WC"].values * 100.0, 2),
                        "WOR": np.round(cleaned["WOR"].values, 4),
                        "GOR_GasUnit_per_STB": np.round(cleaned["GOR"].values, 4),
                        "Cum_Oil_Np_STB": np.round(cleaned["Np"].values, 1),
                    })

                    b1, b2 = st.columns(2)
                    with b1:
                        download_csv(L("Download CLEAN data (CSV)", "تنزيل البيانات النظيفة (CSV)"), clean_export, f"Clean_Production_{field_name or 'Field'}.csv", "qc_export_clean")
                    with b2:
                        if st.button(L("Use this clean data in Decline Curve (DCA)", "اعتماد هذه البيانات النظيفة في تبويب DCA"), key="send_clean_dca", width="stretch"):
                            st.session_state["clean_payload_df"] = clean_export.copy()
                            st.session_state["clean_payload_mode"] = data_mode
                            st.session_state["pending_clean_to_dca"] = True
                            st.rerun()

# =============================================================================
# 02 — Petrophysics (Auto-detect & Auto-fill from LAS + Open-Source PetroLib)
# =============================================================================
with TABS[1]:
    petro_badge = (
        f"PetroLib v{PETROLIB_VER} Connected"
        if PETROLIB_AVAILABLE
        else L("Native Engine Active", "المحرك المدمج نشط")
    )
    section_header(
        "02",
        L("Advanced petrophysics & log intelligence", "التقييم البتروفيزيائي المتقدم وتفسير المجسات"),
        L("Upload a LAS/CSV/Excel log to auto-detect curves, depth zone, and baseline parameters. Press Run to compute 5-track logs, Pickett & Buckles plots, and ML electrofacies.", "حمّل ملف LAS أو CSV أو Excel للتعرّف التلقائي على المنحنيات وتعبئة العمق والمعاملات، ثم اضغط تشغيل لعرض المسارات الخمسة ومخططات بيكيت وباكلز والتعلّم الآلي."),
        petro_badge,
    )
    log_upload("petro_upload")
    df_log = st.session_state.log_df
    if df_log is None or df_log.empty:
        empty_state(L("Load a well log to begin", "حمّل مجسًا بئريًا للبدء"), L("Upload LAS, CSV or Excel above — curves, depth zone, and parameters will be auto-filled automatically.", "حمّل ملف LAS أو CSV أو Excel أعلاه — سيتم التعرف على المنحنيات وتعبئة الخانات تلقائياً."))
    else:
        loader_tag = f" · {L('Reader', 'القارئ')}: {st.session_state.log_loader_used}" if st.session_state.log_loader_used else ""
        st.caption(f"{L('Active file', 'الملف النشط')}: **{st.session_state.log_name}** · {len(df_log):,} {L('samples', 'عينة')}{loader_tag} · {L('Inputs auto-filled from log (editable)', 'تمت تعبئة الخانات تلقائياً من المجس ويمكن تعديلها')}")
        log_columns = [str(column) for column in df_log.columns]
        options = ["None"] + log_columns
        for k in ["p_depth", "p_gr", "p_rt", "p_rhob", "p_nphi", "p_dt"]:
            sync_choice(k, options)

        subsection(L("Curve mapping (auto-detected)", "ربط منحنيات البئر (تعرّف تلقائي)"))
        c = st.columns(6)
        depth_col = c[0].selectbox(L("Measured depth", "العمق المقاس"), options, key="p_depth")
        gr_col = c[1].selectbox(L("Gamma ray", "أشعة غاما"), options, key="p_gr")
        rt_col = c[2].selectbox(L("Deep resistivity", "المقاومية العميقة"), options, key="p_rt")
        rhob_col = c[3].selectbox(L("Bulk density", "الكثافة الحجمية"), options, key="p_rhob")
        nphi_col = c[4].selectbox(L("Neutron porosity", "مسامية النيوترون"), options, key="p_nphi")
        dt_col = c[5].selectbox(L("Sonic transit time", "زمن العبور الصوتي"), options, key="p_dt")

        for k, v in [
            ("p_vsh_m", "Larionov (Tertiary)"), ("p_por_m", "Density"),
            ("p_rhoma", 2.65), ("p_rhofl", 1.00), ("p_dtma", 55.5), ("p_rw", 0.050),
            ("p_a", 1.0), ("p_m", 2.0), ("p_n", 2.0),
            ("p_vsh_cut", 0.40), ("p_por_cut", 0.10), ("p_sw_cut", 0.50),
        ]:
            st.session_state.setdefault(k, v)

        with st.expander(L("Petrophysical model, Archie constants & net-pay cut-offs (auto-filled)", "النموذج البتروفيزيائي وثوابت أرتشي وحدود الصافي (تعبئة تلقائية)"), expanded=False):
            p1, p2, p3, p4, p5 = st.columns(5)
            vsh_method = p1.selectbox(L("Shale-volume method", "طريقة حجم الطفل الصفحي"), ["Larionov (Tertiary)", "Larionov (Older Rocks)", "Linear", "Clavier", "Steiber"], key="p_vsh_m")
            por_method = p2.selectbox(L("Porosity method", "طريقة حساب المسامية"), ["Density", "Neutron-Density (RMS)", "Sonic (Wyllie)"], key="p_por_m")
            rho_ma = p3.number_input(L("Matrix density (g/cc)", "كثافة الصخر الأم (g/cc)"), step=0.01, key="p_rhoma")
            rho_fl = p4.number_input(L("Fluid density (g/cc)", "كثافة المائع (g/cc)"), step=0.05, key="p_rhofl")
            dt_ma = p5.number_input(L("Matrix Δt (μs/ft)", "زمن عبور الصخر Δtma"), min_value=35.0, max_value=80.0, step=0.5, key="p_dtma")
            a1, a2, a3, a4 = st.columns(4)
            rw_val = a1.number_input(L("Formation-water resistivity Rw", "مقاومية ماء التكوين Rw"), min_value=0.0001, step=0.01, format="%.3f", key="p_rw")
            archie_a = a2.number_input(L("Tortuosity factor a", "معامل الالتواء a"), min_value=0.01, step=0.1, key="p_a")
            archie_m = a3.number_input(L("Cementation exponent m", "أس التلاحم m"), min_value=0.1, step=0.1, key="p_m")
            archie_n = a4.number_input(L("Saturation exponent n", "أس التشبع n"), min_value=0.1, step=0.1, key="p_n")
            cut1, cut2, cut3 = st.columns(3)
            vsh_cut = cut1.number_input(L("Max Vshale (v/v)", "أقصى Vshale (كسر)"), min_value=0.0, max_value=1.0, step=0.05, key="p_vsh_cut")
            por_cut = cut2.number_input(L("Min PHIE (v/v)", "أدنى مسامية فعالة (كسر)"), min_value=0.0, max_value=1.0, step=0.01, key="p_por_cut")
            sw_cut = cut3.number_input(L("Max Sw (v/v)", "أقصى تشبع مائي (كسر)"), min_value=0.0, max_value=1.0, step=0.05, key="p_sw_cut")

        if "None" not in [depth_col, gr_col, rt_col]:
            work = df_log.copy()
            work.columns = log_columns
            work.replace([-999.25, -999, -9999], np.nan, inplace=True)
            for col in [depth_col, gr_col, rt_col, rhob_col, nphi_col, dt_col]:
                if col != "None":
                    work[col] = pd.to_numeric(work[col], errors="coerce")
            work = work.dropna(subset=[depth_col, gr_col, rt_col]).sort_values(depth_col).reset_index(drop=True)
            if not work.empty:
                min_d, max_d = float(work[depth_col].min()), float(work[depth_col].max())
                st.session_state.setdefault("p_top", round(min_d, 2))
                st.session_state.setdefault("p_base", round(max_d, 2))
                z1, z2 = st.columns(2)
                top = z1.number_input(L("Target-zone top", "قمة المكمن المستهدف"), step=0.5, key="p_top")
                base = z2.number_input(L("Target-zone base", "قاعدة المكمن المستهدف"), step=0.5, key="p_base")

                eval_tab, xplot_tab, ml_tab = st.tabs([
                    L("Formation evaluation & 5-track log", "تقييم التكوين والمسارات الخمسة"),
                    L("Pickett, Buckles & Lithology plots", "مخططات بيكيت وباكلز والصخور"),
                    L("Machine learning", "التعلّم الآلي"),
                ])

                with eval_tab:
                    if run_module("petro_eval", L("Run comprehensive evaluation", "تشغيل التقييم البتروفيزيائي الشامل")):
                        if base <= top:
                            st.error(L("Target-zone base must be deeper than top.", "يجب أن تكون قاعدة المكمن أعمق من القمة."))
                        elif por_method in ["Density", "Neutron-Density (RMS)"] and rho_ma <= rho_fl:
                            st.error(L("Matrix density must exceed fluid density.", "يجب أن تكون كثافة الصخر الأم أكبر من كثافة المائع."))
                        else:
                            zone = work[(work[depth_col] >= top) & (work[depth_col] <= base)].copy()
                            if zone.empty:
                                st.error(L("Selected depth interval contains no data.", "الفترة العمقية المختارة لا تحتوي على بيانات."))
                            else:
                                gr_min, gr_max = zone[gr_col].quantile(0.05), zone[gr_col].quantile(0.95)
                                igr = np.clip((zone[gr_col] - gr_min) / (gr_max - gr_min + 1e-9), 0, 1)
                                if vsh_method == "Larionov (Tertiary)":
                                    zone["VSH"] = 0.083 * (2 ** (3.7 * igr) - 1)
                                elif vsh_method == "Larionov (Older Rocks)":
                                    zone["VSH"] = 0.33 * (2 ** (2 * igr) - 1)
                                elif vsh_method == "Clavier":
                                    zone["VSH"] = 1.7 - np.sqrt(np.maximum(3.38 - (igr + 0.7) ** 2, 0.0))
                                elif vsh_method == "Steiber":
                                    zone["VSH"] = igr / (3.0 - 2.0 * igr)
                                else:
                                    zone["VSH"] = igr
                                zone["VSH"] = np.clip(zone["VSH"], 0, 1)

                                has_rhob = rhob_col != "None" and zone[rhob_col].notna().sum() > 5
                                has_nphi = nphi_col != "None" and zone[nphi_col].notna().sum() > 5
                                has_dt = dt_col != "None" and zone[dt_col].notna().sum() > 5

                                if por_method == "Density" and has_rhob:
                                    zone["PHIT"] = np.clip((rho_ma - zone[rhob_col]) / (rho_ma - rho_fl), 0.001, 0.45)
                                elif por_method == "Neutron-Density (RMS)" and has_rhob and has_nphi:
                                    phid = np.clip((rho_ma - zone[rhob_col]) / (rho_ma - rho_fl), 0.001, 0.45)
                                    nphi_vals = zone[nphi_col].copy()
                                    if nphi_vals.median() > 1.0:
                                        nphi_vals = nphi_vals / 100.0
                                    phin = np.clip(nphi_vals, 0.001, 0.45)
                                    zone["PHIT"] = np.sqrt((phid ** 2 + phin ** 2) / 2.0)
                                elif por_method == "Sonic (Wyllie)" and has_dt:
                                    zone["PHIT"] = np.clip((zone[dt_col] - dt_ma) / (189.0 - dt_ma), 0.001, 0.45)
                                elif has_rhob and rho_ma > rho_fl:
                                    zone["PHIT"] = np.clip((rho_ma - zone[rhob_col]) / (rho_ma - rho_fl), 0.001, 0.45)
                                else:
                                    zone["PHIT"] = np.clip(0.22 * (1.0 - zone["VSH"]), 0.01, 0.35)
                                    st.info(L("Selected porosity log not available; clean-sand baseline estimate was used.", "منحنى المسامية المختار غير متوفر؛ تم استخدام تقدير خط الأساس للرمل النظيف."))

                                zone["PHIE"] = np.clip(zone["PHIT"] - zone["VSH"] * 0.08, 0.001, 0.45)
                                rt_clean = zone[rt_col].clip(lower=0.01)
                                zone["SW"] = np.clip(((archie_a * rw_val) / ((zone["PHIE"] ** archie_m) * rt_clean)) ** (1.0 / archie_n), 0.0, 1.0)
                                zone["BVW"] = zone["PHIE"] * zone["SW"]
                                zone["NET_RES"] = ((zone["VSH"] <= vsh_cut) & (zone["PHIE"] >= por_cut)).astype(int)
                                zone["NET_PAY"] = ((zone["NET_RES"] == 1) & (zone["SW"] <= sw_cut)).astype(int)

                                st.session_state["evaluated_zone"] = zone.copy()
                                st.session_state["evaluated_archie"] = (archie_a, archie_m, archie_n, rw_val, depth_col, gr_col, rt_col, rhob_col, nphi_col)

                                diffs = np.diff(zone[depth_col].values)
                                pos_diffs = diffs[diffs > 0]
                                step = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.5
                                gross = base - top
                                net_res = zone["NET_RES"].sum() * step
                                net_pay = zone["NET_PAY"].sum() * step
                                pay = zone[zone["NET_PAY"] == 1]
                                hpv = float((pay["PHIE"] * (1.0 - pay["SW"])).sum() * step) if not pay.empty else 0.0

                                show_metrics([
                                    (L("Gross / Net pay", "الإجمالي / الصافي المنتج"), f"{gross:.1f} / {net_pay:.1f}", "ft/m", COLORS["green"]),
                                    (L("Net reservoir", "صافي المكمن"), f"{net_res:.1f}", "ft/m", COLORS["blue"]),
                                    (L("Net-to-gross", "نسبة الصافي للإجمالي"), f"{net_pay / gross * 100 if gross > 0 else 0:.1f}", "%", COLORS["amber"]),
                                    (L("Pay avg PHIE", "متوسط مسامية Pay"), f"{pay['PHIE'].mean() * 100 if not pay.empty else 0:.1f}", "%", COLORS["teal"]),
                                    (L("Pay avg Sw", "متوسط التشبع المائي"), f"{pay['SW'].mean() * 100 if not pay.empty else 0:.1f}", "%", COLORS["rose"]),
                                    (L("Hydrocarbon column HPV", "عمود الهيدروكربون HPV"), f"{hpv:.2f}", "ft/m", "#a78bfa"),
                                ])
                                export_columns = [depth_col, gr_col, rt_col, "VSH", "PHIT", "PHIE", "SW", "BVW", "NET_RES", "NET_PAY"]
                                download_csv(L("Export interpreted log", "تصدير المنحنى المفسَّر"), zone[export_columns], f"Petrophysics_{well_name or 'Well'}.csv", "petro_export")

                                # --- Auto Perforation Interval Recommender (gap-aware) ---
                                subsection(L("Recommended perforation intervals (auto-detected)", "فترات التثقيب المقترحة تلقائياً (Perforation Intervals)"))
                                min_perf_thick = 2.0
                                pay_flag = zone["NET_PAY"].values
                                depths = zone[depth_col].values
                                max_gap = step * 3.0

                                intervals = []
                                in_pay = False
                                start_idx = 0

                                def flush_interval(s_i: int, e_i: int) -> None:
                                    seg = zone.iloc[s_i: e_i + 1]
                                    thick = float(len(seg) * step)
                                    if thick >= min_perf_thick:
                                        seg_hpv = float((seg["PHIE"] * (1.0 - seg["SW"])).sum() * step)
                                        intervals.append({
                                            "Top": round(float(depths[s_i]), 1),
                                            "Base": round(float(depths[e_i]), 1),
                                            "Net Pay": round(thick, 1),
                                            "Avg PHIE (%)": round(float(seg["PHIE"].mean() * 100), 1),
                                            "Avg Sw (%)": round(float(seg["SW"].mean() * 100), 1),
                                            "Avg Vsh (%)": round(float(seg["VSH"].mean() * 100), 1),
                                            "HPV": round(seg_hpv, 2),
                                        })

                                for idx in range(len(pay_flag)):
                                    if in_pay and idx > start_idx and (depths[idx] - depths[idx - 1]) > max_gap:
                                        flush_interval(start_idx, idx - 1)
                                        in_pay = False
                                    if pay_flag[idx] == 1 and not in_pay:
                                        in_pay = True
                                        start_idx = idx
                                    if in_pay and (pay_flag[idx] == 0 or idx == len(pay_flag) - 1):
                                        end_idx = idx if pay_flag[idx] == 1 else idx - 1
                                        flush_interval(start_idx, end_idx)
                                        in_pay = False

                                if intervals:
                                    perf_df = pd.DataFrame(intervals).sort_values("HPV", ascending=False).reset_index(drop=True)
                                    perf_df.insert(0, "Rank", range(1, len(perf_df) + 1))
                                    st.dataframe(perf_df, width="stretch", hide_index=True)
                                    download_csv(
                                        L("Export perforation intervals (CSV)", "تصدير جدول فترات التثقيب (CSV)"),
                                        perf_df,
                                        f"Perforation_Intervals_{well_name or 'Well'}.csv",
                                        "perf_export",
                                    )
                                else:
                                    st.info(L(f"No continuous pay interval ≥ {min_perf_thick:.1f} depth units met the current cut-offs.", f"لا توجد فترة منتجة متصلة بسماكة ≥ {min_perf_thick:.1f} تحقق الحدود الحالية."))

                                fig = make_subplots(rows=1, cols=5, shared_yaxes=True, horizontal_spacing=0.02, subplot_titles=("GR", "Vshale", "RT", "Porosity", "Sw / Net Pay"))
                                fig.add_trace(go.Scatter(x=zone[gr_col], y=zone[depth_col], name="GR", line=dict(color=COLORS["green"], width=1.3)), row=1, col=1)
                                fig.add_trace(go.Scatter(x=zone["VSH"], y=zone[depth_col], name="VSH", fill="tozerox", line=dict(color=COLORS["amber"], width=1.3)), row=1, col=2)
                                fig.add_trace(go.Scatter(x=zone[rt_col], y=zone[depth_col], name="RT", line=dict(color=COLORS["rose"], width=1.3)), row=1, col=3)
                                fig.add_trace(go.Scatter(x=zone["PHIT"], y=zone[depth_col], name="PHIT", line=dict(color="#8494aa", width=1, dash="dot")), row=1, col=4)
                                fig.add_trace(go.Scatter(x=zone["PHIE"], y=zone[depth_col], name="PHIE", fill="tozerox", line=dict(color=COLORS["blue"], width=1.3)), row=1, col=4)
                                fig.add_trace(go.Scatter(x=zone["SW"], y=zone[depth_col], name="SW", fill="tozerox", line=dict(color="#22d3ee", width=1.3)), row=1, col=5)
                                fig.add_trace(go.Scatter(x=zone["NET_PAY"], y=zone[depth_col], name="NET PAY", fill="tozerox", line=dict(color=COLORS["green"], width=0.7)), row=1, col=5)
                                fig.update_xaxes(type="log", row=1, col=3)
                                fig.update_xaxes(range=[0.45, 0], row=1, col=4)
                                fig.update_xaxes(range=[0, 1], row=1, col=2)
                                fig.update_xaxes(range=[1, 0], row=1, col=5)
                                fig.update_yaxes(autorange="reversed", title_text=L("Depth", "العمق"))
                                plotly_chart(fig, 820)

                with xplot_tab:
                    if run_module("petro_xplot", L("Generate Pickett, Buckles & crossplots", "رسم مخططات بيكيت وباكلز والتوافقية")):
                        if "evaluated_zone" not in st.session_state:
                            st.warning(L("Run comprehensive evaluation in the first sub-tab first.", "شغّل التقييم البتروفيزيائي الشامل في التبويب الفرعي الأول أولاً."))
                        else:
                            ez = st.session_state["evaluated_zone"]
                            a_p, m_p, n_p, rw_p, d_c, gr_c, rt_c, rh_c, np_c = st.session_state["evaluated_archie"]

                            p_col1, p_col2 = st.columns(2)
                            with p_col1:
                                fig_pk = go.Figure()
                                fig_pk.add_trace(go.Scatter(
                                    x=ez["PHIE"], y=ez[rt_c], mode="markers",
                                    marker=dict(size=6, color=ez["VSH"], colorscale="Viridis", showscale=True, colorbar=dict(title="Vsh")),
                                    text=ez[d_c], name=L("Log samples", "عينات المجس"),
                                    hovertemplate="PHIE: %{x:.3f}<br>RT: %{y:.2f} ohm.m<br>Depth: %{text}",
                                ))
                                phi_grid = np.logspace(np.log10(0.02), np.log10(0.45), 40)
                                for sw_iso, clr in [(1.0, COLORS["blue"]), (0.5, COLORS["amber"]), (0.25, COLORS["green"])]:
                                    rt_iso = (a_p * rw_p) / ((phi_grid ** m_p) * (sw_iso ** n_p))
                                    fig_pk.add_trace(go.Scatter(x=phi_grid, y=rt_iso, mode="lines", name=f"Sw = {int(sw_iso * 100)}%", line=dict(dash="dash", color=clr, width=1.8)))
                                fig_pk.update_xaxes(type="log", title_text="Effective Porosity PHIE (v/v)", range=[np.log10(0.02), np.log10(0.5)])
                                fig_pk.update_yaxes(type="log", title_text="Deep Resistivity RT (ohm.m)")
                                fig_pk.update_layout(title=L("Pickett plot (Archie Sw lines)", "مخطط بيكيت اللوغاريتمي (خطوط تشبع أرتشي)"))
                                plotly_chart(fig_pk, 450)

                            with p_col2:
                                fig_bk = go.Figure()
                                fig_bk.add_trace(go.Scatter(
                                    x=ez["PHIE"], y=ez["SW"], mode="markers",
                                    marker=dict(size=6, color=ez[gr_c], colorscale="Plasma", showscale=True, colorbar=dict(title="GR")),
                                    text=ez[d_c], name=L("Log samples", "عينات المجس"),
                                    hovertemplate="PHIE: %{x:.3f}<br>Sw: %{y:.3f}<br>Depth: %{text}",
                                ))
                                phi_lin = np.linspace(0.03, 0.45, 60)
                                for bvw_val in [0.02, 0.04, 0.06, 0.08]:
                                    sw_bvw = np.minimum(bvw_val / phi_lin, 1.0)
                                    fig_bk.add_trace(go.Scatter(x=phi_lin, y=sw_bvw, mode="lines", name=f"BVW = {bvw_val:.2f}", line=dict(dash="dot", width=1.5)))
                                fig_bk.update_xaxes(title_text="Effective Porosity PHIE (v/v)", range=[0, 0.45])
                                fig_bk.update_yaxes(title_text="Water Saturation Sw (v/v)", range=[0, 1.05])
                                fig_bk.update_layout(title=L("Buckles plot (Bulk Volume Water, BVW)", "مخطط باكلز (الحجم الكلي للماء BVW)"))
                                plotly_chart(fig_bk, 450)

                            x1, x2 = st.columns(2)
                            with x1:
                                if rh_c != "None" and np_c != "None":
                                    nphi_plot = ez[np_c] / 100.0 if ez[np_c].median() > 1.0 else ez[np_c]
                                    fig_nd = go.Figure(go.Scatter(x=nphi_plot, y=ez[rh_c], mode="markers", marker=dict(size=6, color=ez[gr_c], colorscale="Viridis", showscale=True, colorbar=dict(title="GR")), text=ez[d_c], hovertemplate="NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<br>Depth: %{text}"))
                                    fig_nd.update_yaxes(autorange="reversed", title_text="RHOB (g/cc)")
                                    fig_nd.update_xaxes(title_text="NPHI (v/v)")
                                    fig_nd.update_layout(title=L("Neutron–density crossplot", "المخطط التوافقي للنيوترون والكثافة"))
                                    plotly_chart(fig_nd, 450)
                                else:
                                    st.info(L("Map RHOB and NPHI for this crossplot.", "اربط RHOB وNPHI لعرض هذا المخطط."))
                            with x2:
                                fig_gr = go.Figure(go.Scatter(x=ez[gr_c], y=ez[rt_c], mode="markers", marker=dict(size=6, color=ez[d_c], colorscale="Plasma", showscale=True, colorbar=dict(title=L("Depth", "العمق")))))
                                fig_gr.update_yaxes(type="log", title_text="RT (ohm.m)")
                                fig_gr.update_xaxes(title_text="GR (API)")
                                fig_gr.update_layout(title=L("Gamma ray–resistivity diagnostic", "مخطط أشعة غاما والمقاومية التشخيصي"))
                                plotly_chart(fig_gr, 450)

                with ml_tab:
                    if not SKLEARN_AVAILABLE:
                        st.error(L("Install scikit-learn for machine-learning tools.", "ثبّت مكتبة scikit-learn لاستخدام أدوات التعلّم الآلي."))
                    else:
                        available = list(dict.fromkeys([curve for curve in [gr_col, rt_col, rhob_col, nphi_col, dt_col] if curve != "None" and curve != depth_col]))
                        m1, m2 = st.columns(2)
                        with m1:
                            subsection(L("Random Forest synthetic-log prediction", "توقع المنحنى الاصطناعي بالغابات العشوائية"))
                            if len(available) >= 2:
                                target = st.selectbox(L("Target curve", "المنحنى المستهدف"), available, index=len(available) - 1, key="ml_target")
                                if st.button(L("Train model & predict", "تدريب النموذج والتوقع"), key="train_rf", type="primary", width="stretch"):
                                    features = [curve for curve in available if curve != target]
                                    training = work[[depth_col] + available].dropna(subset=available)
                                    if len(training) > 25:
                                        X_tr, X_te, y_tr, y_te = train_test_split(
                                            training[features], training[target], test_size=0.2, random_state=42
                                        )
                                        forest = RandomForestRegressor(n_estimators=100, random_state=42)
                                        forest.fit(X_tr, y_tr)
                                        test_r2 = r2_score(y_te, forest.predict(X_te))
                                        prediction = forest.predict(training[features])
                                        st.success(f"{L('Validation R² (20% holdout)', 'معامل التحديد للاختبار R² (عينة تحقق 20%)')} = {test_r2:.3f}")
                                        fig_ml = go.Figure()
                                        fig_ml.add_trace(go.Scatter(x=training[target], y=training[depth_col], name=L("Measured", "المقاس"), line=dict(color=COLORS["blue"])))
                                        fig_ml.add_trace(go.Scatter(x=prediction, y=training[depth_col], name=L("Predicted", "المتوقع"), line=dict(color=COLORS["rose"], dash="dash")))
                                        fig_ml.update_yaxes(autorange="reversed", title_text=L("Depth", "العمق"))
                                        plotly_chart(fig_ml, 500)
                                    else:
                                        st.warning(L("Insufficient overlapping samples (need > 25).", "العينات الصالحة المتداخلة غير كافية (يلزم أكثر من 25 عينة)."))
                        with m2:
                            subsection(L("K-Means electrofacies", "السحنات الكهربائية بطريقة K-Means"))
                            n_facies = st.number_input(L("Number of electrofacies (2–8)", "عدد السحنات الكهربائية (2–8)"), value=None, min_value=2, max_value=8, step=1, placeholder="4", key="ml_n_facies")
                            if st.button(L("Classify electrofacies", "تصنيف السحنات الكهربائية"), key="run_facies", type="primary", width="stretch") and len(available) >= 2:
                                if check_required({L("Number of electrofacies", "عدد السحنات"): n_facies}):
                                    zone = work[(work[depth_col] >= top) & (work[depth_col] <= base)].copy()
                                    cluster_data = zone[[depth_col] + available].dropna().copy()
                                    if len(cluster_data) >= max(10, int(n_facies)):
                                        scaled = StandardScaler().fit_transform(cluster_data[available])
                                        cluster_data["Facies"] = KMeans(n_clusters=int(n_facies), random_state=42, n_init=10).fit_predict(scaled) + 1
                                        fig_facies = go.Figure(go.Scatter(x=cluster_data["Facies"], y=cluster_data[depth_col], mode="markers", marker=dict(size=8, color=cluster_data["Facies"], colorscale="Turbo", cmin=1, cmax=int(n_facies)), text=cluster_data["Facies"], hovertemplate="Facies: %{x}<br>Depth: %{y}"))
                                        fig_facies.update_yaxes(autorange="reversed", title_text=L("Depth", "العمق"))
                                        fig_facies.update_xaxes(title_text=L("Electrofacies", "السحنات الكهربائية"), dtick=1)
                                        plotly_chart(fig_facies, 500)
                                    else:
                                        st.warning(L("Insufficient samples for clustering.", "العينات غير كافية للتصنيف."))
        else:
            st.warning(L("Map measured depth, gamma ray and deep resistivity.", "اربط العمق المقاس وأشعة غاما والمقاومية العميقة."))

# =============================================================================
# 03 — Decline curve analysis (Calendar Dates + Fit Window + Water/Pressure)
# =============================================================================
with TABS[2]:
    section_header(
        "03",
        L("AI decline-curve analysis & reserves forecast", "تحليل منحنى التناقص وتقدير الاحتياطي المتبقي"),
        L("Select your stabilized decline window, define economic oil & water-cut limits, and forecast real abandonment dates, remaining reserves, EUR, and water cut.", "حدد نافذة التناقص المستقر وحدود الإنتاج الاقتصادية والقطع المائي، ثم احسب تاريخ الإغلاق المتوقع والاحتياطي المتبقي وEUR وتوقّع المياه."),
        L("Engineering DCA", "تحليل تناقص هندسي"),
    )
    production_upload("dca_upload")
    df_dca = st.session_state.production_df
    if df_dca is None or df_dca.empty:
        empty_state(L("Build a forecast from production history", "أنشئ توقعًا من تاريخ الإنتاج"), L("Upload production data above or send cleaned data from Tab 01.", "حمّل بيانات الإنتاج أعلاه أو أرسل البيانات النظيفة من تبويب 01."))
    else:
        dca_columns = [str(column) for column in df_dca.columns]
        opt_dca = ["None"] + dca_columns
        work_dca = df_dca.copy()
        work_dca.columns = dca_columns

        sync_choice("dca_time", dca_columns, 0)
        sync_choice("dca_rate", dca_columns, len(dca_columns) - 1)
        sync_choice("dca_water", opt_dca, 0)
        sync_choice("dca_press", opt_dca, 0)
        sync_choice("dca_mode_code", PROD_MODE_CODES, 0)
        sync_choice("dca_scale_code", SCALE_CODES, 0)

        subsection(L("1. Column mapping & data format", "1. ربط الأعمدة وصيغة البيانات"))
        c1, c2, c3 = st.columns(3)
        time_col = c1.selectbox(L("Date column", "عمود التاريخ"), dca_columns, key="dca_time")
        rate_col = c2.selectbox(L("Oil column", "عمود الزيت"), dca_columns, key="dca_rate")
        d_mode = c3.selectbox(L("Oil data format / unit", "صيغة ووحدة بيانات الزيت"), PROD_MODE_CODES, format_func=fmt_prod_mode, key="dca_mode_code")

        c4, c5, c6 = st.columns(3)
        water_dca_col = c4.selectbox(L("Water column (optional — for WC forecast)", "عمود الماء (اختياري — لتوقّع المياه)"), opt_dca, key="dca_water")
        press_dca_col = c5.selectbox(L("Pressure column (optional — P vs Np trend)", "عمود الضغط (اختياري — لتقدير الضغط)"), opt_dca, key="dca_press")
        arps_model = c6.selectbox(L("Decline model", "نموذج التناقص"), ["Auto Hyperbolic (0 ≤ b ≤ 1)", "Exponential (b = 0)", "Harmonic (b = 1)"], key="dca_model")

        parsed_dt = pd.to_datetime(work_dca[time_col], errors="coerce")
        if parsed_dt.notna().sum() < 4:
            st.error(L("Selected date column does not contain valid dates.", "عمود التاريخ المختار لا يحتوي على تواريخ صالحة."))
        else:
            work_dca["__dt"] = fix_two_digit_years(parsed_dt)
            work_dca["__oil_raw"] = pd.to_numeric(work_dca[rate_col], errors="coerce")
            valid_dates = work_dca.dropna(subset=["__dt", "__oil_raw"])
            valid_dates = valid_dates[valid_dates["__oil_raw"] > 0].sort_values("__dt")

            dup_count = int(valid_dates.duplicated(subset=["__dt"]).sum())
            if dup_count > 0:
                st.warning(
                    L(
                        f"Detected {dup_count} duplicate date(s); kept the latest entry per date to prevent double-counting cumulative Np.",
                        f"تم اكتشاف {dup_count} تاريخ مكرر؛ تم الإبقاء على أحدث سجل لكل تاريخ لمنع مضاعفة الإنتاج التراكمي Np.",
                    )
                )
                valid_dates = valid_dates.drop_duplicates(subset=["__dt"], keep="last")

            if len(valid_dates) < 4:
                st.warning(L("At least four positive oil records are required.", "يلزم توفر أربعة سجلات إنتاج زيت موجبة على الأقل."))
            else:
                min_dt = valid_dates["__dt"].min().date()
                max_dt = valid_dates["__dt"].max().date()

                cur_start = st.session_state.get("dca_fit_start")
                cur_end = st.session_state.get("dca_fit_end")
                if cur_start is None or cur_start < min_dt or cur_start > max_dt:
                    st.session_state["dca_fit_start"] = min_dt
                if cur_end is None or cur_end < min_dt or cur_end > max_dt:
                    st.session_state["dca_fit_end"] = max_dt

                subsection(L("2. History fit window & abandonment limits", "2. نافذة التطابق وحدود الإغلاق الاقتصادي"))
                f1, f2, f3, f4 = st.columns(4)
                fit_start = f1.date_input(L("Fit start date (stabilized decline)", "بداية فترة التطابق (بداية التناقص المستقر)"), min_value=min_dt, max_value=max_dt, key="dca_fit_start")
                fit_end = f2.date_input(L("Fit end date", "نهاية فترة التطابق"), min_value=min_dt, max_value=max_dt, key="dca_fit_end")
                dca_econ_input = f3.number_input(L("Economic oil limit (STB/D)", "الحد الاقتصادي للزيت (STB/D)"), value=None, min_value=0.01, placeholder="100", key="dca_econ_limit")
                max_years = f4.number_input(L("Max forecast horizon (years)", "أقصى مدة توقع (سنوات)"), value=None, min_value=1, max_value=100, step=5, placeholder="30", key="dca_max_yrs")

                g1, g2 = st.columns(2)
                wc_limit = g1.number_input(L("Max water cut limit (%) — optional", "الحد الأقصى للقطع المائي (%) — اختياري"), value=None, min_value=1.0, max_value=99.9, step=1.0, placeholder="95.0", key="dca_wc_lim")
                scale_code = g2.selectbox(L("Rate-axis scale", "مقياس محور المعدل"), SCALE_CODES, format_func=fmt_scale, key="dca_scale_code")

                if run_module("dca", L("Run history matching & forecast", "تشغيل مطابقة تاريخ الإنتاج والتوقع")):
                    if check_required({L("Economic oil limit", "الحد الاقتصادي للزيت"): dca_econ_input, L("Max forecast horizon", "أقصى مدة توقع"): max_years}):
                        if fit_end <= fit_start:
                            st.error(L("Fit end date must be after fit start date.", "يجب أن يكون تاريخ نهاية التطابق بعد تاريخ البداية."))
                        else:
                            hist = valid_dates.copy()
                            days_m = hist["__dt"].dt.days_in_month.astype(float)

                            if d_mode == "monthly_vol":
                                hist["__qo"] = hist["__oil_raw"] / days_m
                                hist["__vol_o"] = hist["__oil_raw"]
                            elif d_mode == "monthly_rate":
                                hist["__qo"] = hist["__oil_raw"]
                                hist["__vol_o"] = hist["__oil_raw"] * days_m
                            else:
                                hist["__qo"] = hist["__oil_raw"]
                                hist["__vol_o"] = hist["__oil_raw"]

                            hist["__np"] = hist["__vol_o"].cumsum()

                            has_water = water_dca_col != "None"
                            if has_water:
                                w_raw = pd.to_numeric(hist[water_dca_col], errors="coerce").fillna(0.0).clip(lower=0.0)
                                hist["__qw"] = (w_raw / days_m) if d_mode == "monthly_vol" else w_raw
                                hist["__wc"] = np.where((hist["__qo"] + hist["__qw"]) > 0, hist["__qw"] / (hist["__qo"] + hist["__qw"]) * 100.0, 0.0)
                                hist["__wor"] = np.where(hist["__qo"] > 0, hist["__qw"] / hist["__qo"], 0.0)

                            has_press = press_dca_col != "None"
                            if has_press:
                                hist["__p"] = pd.to_numeric(hist[press_dca_col], errors="coerce")

                            fit_df = hist[(hist["__dt"].dt.date >= fit_start) & (hist["__dt"].dt.date <= fit_end)].copy()
                            if len(fit_df) < 4:
                                st.error(L("Selected fit window needs at least 4 positive records.", "نافذة التطابق المختارة يجب أن تحتوي على 4 نقاط موجبة على الأقل."))
                            else:
                                t0_dt = fit_df["__dt"].iloc[0]
                                t_fit_m = ((fit_df["__dt"] - t0_dt).dt.total_seconds() / (86400.0 * 30.4375)).values
                                q_fit = fit_df["__qo"].values
                                last_hist_dt = hist["__dt"].iloc[-1]
                                t_last_m = float((last_hist_dt - t0_dt).total_seconds() / (86400.0 * 30.4375))
                                np_hist_stb = float(hist["__np"].iloc[-1])

                                try:
                                    qi_guess = float(q_fit[0])
                                    qi_lower = max(min(qi_guess * 0.1, float(np.min(q_fit)) * 0.5), 1e-6)
                                    qi_upper = max(float(np.max(q_fit)) * 2.0, qi_guess * 3.0, qi_lower * 10.0)
                                    if arps_model == "Exponential (b = 0)":
                                        popt, _ = curve_fit(lambda t, qi, di: arps_equation(t, qi, 0.0, di), t_fit_m, q_fit, p0=[qi_guess, 0.01], bounds=([qi_lower, 1e-5], [qi_upper, 1.0]), maxfev=25000)
                                        qi_opt, b_opt, di_opt = popt[0], 0.0, popt[1]
                                    elif arps_model == "Harmonic (b = 1)":
                                        popt, _ = curve_fit(lambda t, qi, di: arps_equation(t, qi, 1.0, di), t_fit_m, q_fit, p0=[qi_guess, 0.01], bounds=([qi_lower, 1e-5], [qi_upper, 1.0]), maxfev=25000)
                                        qi_opt, b_opt, di_opt = popt[0], 1.0, popt[1]
                                    else:
                                        popt, _ = curve_fit(arps_equation, t_fit_m, q_fit, p0=[qi_guess, 0.3, 0.01], bounds=([qi_lower, 0.0, 1e-5], [qi_upper, 1.0, 1.0]), maxfev=25000)
                                        qi_opt, b_opt, di_opt = popt

                                    if b_opt < 1e-4:
                                        d_eff_yr = (1.0 - np.exp(-12.0 * di_opt)) * 100.0
                                    else:
                                        d_eff_yr = (1.0 - (1.0 + 12.0 * b_opt * di_opt) ** (-1.0 / b_opt)) * 100.0

                                    max_fc_months = int(max_years * 12)
                                    fut_m = np.arange(0, max_fc_months + 1, 1.0)
                                    t_fut_rel = t_last_m + fut_m
                                    q_fut = arps_equation(t_fut_rel, qi_opt, b_opt, di_opt)
                                    fut_dates = [last_hist_dt + pd.Timedelta(days=float(m * 30.4375)) for m in fut_m]

                                    cum_rem = np.zeros_like(q_fut)
                                    for i in range(1, len(q_fut)):
                                        cum_rem[i] = cum_rem[i - 1] + 0.5 * (q_fut[i - 1] + q_fut[i]) * 30.4375
                                    np_fut = np_hist_stb + cum_rem

                                    wc_fut = qw_fut = None
                                    wor_model_ok = False
                                    if has_water:
                                        w_fit = fit_df[fit_df["__wor"] > 1e-4]
                                        if len(w_fit) >= 3 and w_fit["__np"].nunique() >= 2:
                                            try:
                                                ln_wor_vals = np.log(w_fit["__wor"].values)
                                                slope_w, int_w = np.polyfit(w_fit["__np"].values, ln_wor_vals, 1)
                                                if slope_w < 0.0:
                                                    slope_w = 0.0
                                                    recent_n = min(6, len(ln_wor_vals))
                                                    int_w = float(np.median(ln_wor_vals[-recent_n:]))
                                                wor_fut = np.exp(np.clip(slope_w * np_fut + int_w, -10.0, 8.0))
                                                wc_fut = (wor_fut / (1.0 + wor_fut)) * 100.0
                                                qw_fut = q_fut * wor_fut
                                                wor_model_ok = True
                                            except np.linalg.LinAlgError:
                                                wor_model_ok = False

                                    stop_idx = len(fut_m) - 1
                                    stop_reason = L("Max horizon reached", "الوصول لأقصى مدة توقع")
                                    for i in range(len(fut_m)):
                                        if q_fut[i] <= dca_econ_input:
                                            stop_idx = i
                                            stop_reason = L("Oil economic limit", "الحد الاقتصادي للزيت")
                                            break
                                        if wor_model_ok and wc_limit is not None and wc_fut[i] >= wc_limit:
                                            stop_idx = i
                                            stop_reason = L(f"Water cut ≥ {wc_limit:.1f}%", f"القطع المائي ≥ {wc_limit:.1f}%")
                                            break

                                    rem_res_stb = float(cum_rem[stop_idx])
                                    eur_total_stb = np_hist_stb + rem_res_stb
                                    rem_years = float(fut_m[stop_idx] / 12.0)
                                    ab_date_dt = fut_dates[stop_idx]
                                    ab_date_str = ab_date_dt.strftime("%Y-%m")
                                    ab_iso = ab_date_dt.strftime("%Y-%m-%d")

                                    p_ab_est = None
                                    if has_press:
                                        p_fit = fit_df.dropna(subset=["__p"])
                                        p_fit = p_fit[p_fit["__p"] > 0]
                                        if len(p_fit) >= 3 and p_fit["__np"].nunique() >= 2:
                                            try:
                                                slope_p, int_p = np.polyfit(p_fit["__np"].values, p_fit["__p"].values, 1)
                                                p_ab_est = max(float(slope_p * eur_total_stb + int_p), 0.0)
                                            except np.linalg.LinAlgError:
                                                p_ab_est = None

                                    show_metrics([
                                        (L("Annual decline Deff / b", "التناقص السنوي Deff / b"), f"{d_eff_yr:.1f}% / {b_opt:.2f}", "", COLORS["amber"]),
                                        (L("Historical cum, Np", "التراكمي التاريخي Np"), f"{np_hist_stb / 1e6:,.2f}", "MMSTB", "#a78bfa"),
                                        (L("Remaining reserves", "الاحتياطي المتبقي"), f"{rem_res_stb / 1e6:,.2f}", "MMSTB", COLORS["green"]),
                                        (L("Total EUR", "الاحتياطي الكلي EUR"), f"{eur_total_stb / 1e6:,.2f}", "MMSTB", COLORS["blue"]),
                                        (L("Abandonment date", "تاريخ الإغلاق المتوقع"), f"{ab_date_str}", f"({rem_years:.1f} yr)", COLORS["rose"]),
                                    ])

                                    extra_metrics = [
                                        (L("Abandonment trigger", "سبب التوقف"), stop_reason, "", COLORS["teal"]),
                                        (L("Rate at abandonment", "معدل الزيت عند الإغلاق"), f"{q_fut[stop_idx]:,.1f}", "STB/D", COLORS["blue"]),
                                    ]
                                    if wor_model_ok:
                                        extra_metrics.append((L("Water cut at abandonment", "القطع المائي عند الإغلاق"), f"{wc_fut[stop_idx]:.1f}", "%", COLORS["amber"]))
                                        extra_metrics.append((L("Water rate at abandonment", "معدل الماء عند الإغلاق"), f"{qw_fut[stop_idx]:,.0f}", "STB/D", COLORS["rose"]))
                                    if p_ab_est is not None:
                                        extra_metrics.append((L("Est. pressure at aban. (P–Np)", "الضغط التقديري عند الإغلاق"), f"{p_ab_est:,.0f}", "psi", "#a78bfa"))
                                    show_metrics(extra_metrics)

                                    if p_ab_est is not None:
                                        st.caption(L("Note: Abandonment pressure is a linear P vs. Np depletion estimate from your pressure column (not a full material-balance simulation).", "ملاحظة: الضغط التقديري عند الإغلاق مبني على اتجاه خطي بين الضغط والإنتاج التراكمي من ملفك وليس محاكاة موازنة حجمية كاملة."))

                                    fig = go.Figure()
                                    fig.add_trace(go.Scatter(x=hist["__dt"], y=hist["__qo"], mode="markers", name=L("Full history", "كامل التاريخ"), marker=dict(color="#8494aa", size=5, opacity=0.45)))
                                    fig.add_trace(go.Scatter(x=fit_df["__dt"], y=fit_df["__qo"], mode="markers", name=L("Selected fit window", "نافذة التطابق المختارة"), marker=dict(color=COLORS["green"], size=6)))
                                    fit_curve_q = arps_equation(t_fit_m, qi_opt, b_opt, di_opt)
                                    fig.add_trace(go.Scatter(x=fit_df["__dt"], y=fit_curve_q, mode="lines", name=L("Arps match", "مطابقة أربس"), line=dict(color=COLORS["amber"], width=2.5, dash="dash")))
                                    fig.add_trace(go.Scatter(x=fut_dates[: stop_idx + 1], y=q_fut[: stop_idx + 1], mode="lines", name=L("Economic forecast", "التوقع الاقتصادي"), line=dict(color=COLORS["blue"], width=3)))
                                    fig.add_trace(go.Scatter(x=[hist["__dt"].iloc[0], ab_date_dt], y=[dca_econ_input, dca_econ_input], mode="lines", name=f"{L('Economic limit', 'الحد الاقتصادي')} ({dca_econ_input:,.0f})", line=dict(color=COLORS["rose"], dash="dot", width=2)))
                                    fig.add_shape(type="line", x0=ab_iso, x1=ab_iso, y0=0, y1=1, yref="paper", line=dict(color=COLORS["rose"], dash="dash", width=1.6))
                                    fig.update_xaxes(title_text=L("Calendar date", "التاريخ"))
                                    y_max_val = max(float(hist["__qo"].max()), float(np.max(q_fut[: stop_idx + 1])), float(dca_econ_input)) * 1.3
                                    y_min_val = max(min(float(hist["__qo"].quantile(0.02)), float(dca_econ_input)) * 0.5, 1e-2)
                                    if y_max_val <= y_min_val:
                                        y_max_val = y_min_val * 10.0
                                    if scale_code == "log":
                                        fig.update_yaxes(type="log", title_text="Oil Rate (STB/D)", range=[np.log10(y_min_val), np.log10(y_max_val)])
                                    else:
                                        fig.update_yaxes(type="linear", title_text="Oil Rate (STB/D)", range=[0, y_max_val])
                                    fig.update_layout(title=L("History match & calendar-date production forecast", "مطابقة تاريخ الإنتاج والتوقع الزمني بالتواريخ الحقيقية"))
                                    plotly_chart(fig, 480)

                                    if wor_model_ok:
                                        fig_wc = go.Figure()
                                        fig_wc.add_trace(go.Scatter(x=hist["__dt"], y=hist["__wc"], mode="markers", name=L("Historical WC (%)", "القطع المائي التاريخي (%)"), marker=dict(color="#8494aa", size=5, opacity=0.5)))
                                        fig_wc.add_trace(go.Scatter(x=fut_dates[: stop_idx + 1], y=wc_fut[: stop_idx + 1], mode="lines", name=L("Forecast WC (%)", "توقع القطع المائي (%)"), line=dict(color=COLORS["amber"], width=3)))
                                        if wc_limit is not None:
                                            fig_wc.add_hline(y=wc_limit, line_dash="dot", line_color=COLORS["rose"], annotation_text=f"Max WC ({wc_limit:.0f}%)")
                                        fig_wc.update_xaxes(title_text=L("Calendar date", "التاريخ"))
                                        fig_wc.update_yaxes(title_text=L("Water cut (%)", "القطع المائي (%)"), range=[0, 105])
                                        fig_wc.update_layout(title=L("Water-cut projection (ln WOR vs. Np)", "توقع القطع المائي (علاقة ln WOR مقابل Np)"))
                                        plotly_chart(fig_wc, 360)

                                    export_dict = {
                                        "Date": [d.strftime("%Y-%m-%d") for d in fut_dates[: stop_idx + 1]],
                                        "Forecast_Oil_STBD": np.round(q_fut[: stop_idx + 1], 2),
                                        "Cum_Remaining_Oil_STB": np.round(cum_rem[: stop_idx + 1], 1),
                                        "Total_Cum_Oil_STB": np.round(np_fut[: stop_idx + 1], 1),
                                    }
                                    if wor_model_ok:
                                        export_dict["Forecast_Water_STBD"] = np.round(qw_fut[: stop_idx + 1], 2)
                                        export_dict["Forecast_WC_pct"] = np.round(wc_fut[: stop_idx + 1], 2)
                                    download_csv(L("Export calendar forecast (CSV)", "تصدير جدول التوقع بالتواريخ (CSV)"), pd.DataFrame(export_dict), f"DCA_Forecast_{field_name or 'Field'}_{well_name or 'Well'}.csv", "dca_export")
                                except (RuntimeError, ValueError) as exc:
                                    st.error(f"{L('Decline fit did not converge', 'لم تتقارب مطابقة التناقص')}: {exc}")

# =============================================================================
# 04 — Monte Carlo OOIP
# =============================================================================
with TABS[3]:
    section_header("04", L("Monte Carlo OOIP assessment", "تقدير الزيت الأصلي في المكمن بمونت كارلو"), L("Triangular uncertainty distributions combined through 10,000 reproducible iterations using OOIP = 7758 × A × h × φ × (1−Sw) ÷ Boi.", "دمج التوزيعات المثلثية لعدم التيقن عبر 10,000 دورة قابلة للتكرار باستخدام OOIP = 7758 × A × h × φ × (1−Sw) ÷ Boi."), L("10,000 iterations", "10,000 دورة"))
    groups = [
        ("area", L("Drainage area (acres)", "مساحة التصريف (فدان)"), ("100", "250", "400")),
        ("thick", L("Net-pay thickness (ft)", "صافي السماكة المنتجة (قدم)"), ("30", "50", "80")),
        ("poro", L("Effective porosity (%)", "المسامية الفعالة (%)"), ("10", "15", "20")),
        ("sw", L("Water saturation (%)", "التشبع المائي (%)"), ("15", "20", "25")),
        ("boi", L("Initial oil FVF, Boi (rb/STB)", "معامل الحجم التكويني الابتدائي Boi"), ("1.15", "1.20", "1.25")),
    ]
    distributions = {}
    for row_start in range(0, 5, 3):
        columns = st.columns(3)
        for column, (key, label, phs) in zip(columns, groups[row_start:row_start + 3]):
            with column:
                with st.container(border=True):
                    st.markdown(f'<div class="panel-title">{escape(label)}</div>', unsafe_allow_html=True)
                    minimum = st.number_input(L("Min", "الأدنى"), value=None, min_value=0.0, key=f"mc_{key}_min", step=0.01 if key == "boi" else 1.0, placeholder=phs[0])
                    mode = st.number_input(L("Most likely", "الأرجح"), value=None, min_value=0.0, key=f"mc_{key}_mode", step=0.01 if key == "boi" else 1.0, placeholder=phs[1])
                    maximum = st.number_input(L("Max", "الأعلى"), value=None, min_value=0.0, key=f"mc_{key}_max", step=0.01 if key == "boi" else 1.0, placeholder=phs[2])
                    distributions[key] = (minimum, mode, maximum)

    if run_module("monte", L("Run Monte Carlo simulation", "تشغيل محاكاة مونت كارلو")):
        flat_req = {f"{k} ({t})": val for k, vals in distributions.items() for t, val in zip(["Min", "Mode", "Max"], vals)}
        if check_required(flat_req):
            if not all(low <= mode <= high for low, mode, high in distributions.values()):
                st.error(L("Each input must satisfy Min ≤ Most Likely ≤ Max.", "يجب أن تحقق كل قيمة: الأدنى ≤ الأرجح ≤ الأعلى."))
            elif distributions["boi"][0] <= 0 or distributions["sw"][2] >= 100 or distributions["poro"][2] > 100:
                st.error(L("Check physical limits: Boi > 0, Porosity ≤ 100%, Sw < 100%.", "تحقق من الحدود الفيزيائية: Boi > 0، المسامية ≤ 100%، التشبع المائي < 100%."))
            else:
                rng = np.random.default_rng(42)
                n = 10000

                def sample_tri(low, mode, high, scale_div=1.0):
                    if low == high:
                        return np.full(n, low / scale_div)
                    return rng.triangular(low / scale_div, mode / scale_div, high / scale_div, n)

                area = sample_tri(*distributions["area"])
                thick = sample_tri(*distributions["thick"])
                poro = sample_tri(*distributions["poro"], scale_div=100.0)
                sw = sample_tri(*distributions["sw"], scale_div=100.0)
                boi = sample_tri(*distributions["boi"])
                ooip = 7758.0 * area * thick * poro * (1.0 - sw) / boi
                p90, p50, p10 = np.percentile(ooip, [10, 50, 90])
                show_metrics([
                    (L("P90 · Proven", "P90 · احتياطي مؤكد"), f"{p90 / 1e6:.2f}", "MMSTB", COLORS["amber"]),
                    (L("P50 · Probable", "P50 · احتياطي محتمل"), f"{p50 / 1e6:.2f}", "MMSTB", COLORS["green"]),
                    (L("P10 · Possible", "P10 · احتياطي ممكن"), f"{p10 / 1e6:.2f}", "MMSTB", COLORS["blue"]),
                    (L("Arithmetic mean", "المتوسط الحسابي"), f"{np.mean(ooip) / 1e6:.2f}", "MMSTB", "#a78bfa"),
                ])
                fig = go.Figure(go.Histogram(x=ooip / 1e6, nbinsx=50, marker_color=COLORS["teal"], opacity=0.82, name="OOIP"))
                for value, name, color in [(p90, "P90", COLORS["amber"]), (p50, "P50", COLORS["green"]), (p10, "P10", COLORS["blue"])]:
                    fig.add_vline(x=value / 1e6, line_dash="dash", line_color=color, annotation_text=name)
                fig.update_xaxes(title_text="OOIP (MMSTB)")
                fig.update_yaxes(title_text=L("Frequency", "التكرار"))
                plotly_chart(fig, 430)

# =============================================================================
# 05 — PVT Studio (Streamlined to 5 core inputs)
# =============================================================================
with TABS[4]:
    section_header("05", L("PVT correlation studio", "استوديو PVT لتحليل خواص الموائع"), L("Standing black-oil, Beggs-Robinson & Vazquez-Beggs oil viscosity, and Dranchuk–Abou-Kassem gas Z-factor using the 5 core field inputs.", "معادلات ستاندنج للزيت الأسود، وبيجز-روبنسون وفازكيز-بيجز للزوجة، وDranchuk–Abou-Kassem لمعامل z باستخدام المدخلات الحقلية الخمسة الأساسية."), L("Run-to-calculate", "حساب عند التشغيل"))
    input_col, output_col = st.columns([1, 3])
    with input_col:
        subsection(L("Core field inputs", "المدخلات الحقلية الأساسية"))
        p_res = st.number_input(L("Reservoir pressure Pr (psia)", "ضغط المكمن Pr (psia)"), value=None, min_value=15.0, step=100.0, placeholder="4200", key="pvt_p")
        t_res = st.number_input(L("Reservoir temperature Tr (°F)", "حرارة المكمن Tr (°F)"), value=None, min_value=32.0, step=10.0, placeholder="250", key="pvt_t")
        api = st.number_input(L("Oil gravity (°API)", "كثافة الزيت (°API)"), value=None, min_value=5.0, max_value=70.0, step=1.0, placeholder="32", key="pvt_api")
        rsi = st.number_input(L("Solution GOR, Rsi (scf/STB)", "نسبة الغاز الذائب Rsi (scf/STB)"), value=None, min_value=1.0, step=10.0, placeholder="412", key="pvt_rsi")
        yg = st.number_input(L("Gas specific gravity (air=1)", "الكثافة النوعية للغاز"), value=None, min_value=0.55, max_value=1.8, step=0.01, placeholder="0.85", key="pvt_yg")
        run_pvt = run_module("pvt", L("Calculate PVT properties", "حساب خواص PVT"))

    with output_col:
        if not run_pvt:
            empty_state(L("Enter PVT inputs & press Calculate", "أدخل بيانات PVT واضغط زر الحساب"), L("Fill in reservoir pressure, temperature, API, Rsi, and gas specific gravity on the side panel, then click Calculate PVT properties.", "أدخل ضغط وحرارة المكمن وكثافة الزيت وRsi والكثافة النوعية للغاز ثم اضغط على زر حساب خواص PVT."))
        else:
            if check_required({
                L("Reservoir pressure", "ضغط المكمن"): p_res,
                L("Reservoir temperature", "حرارة المكمن"): t_res,
                "API": api,
                "Rsi": rsi,
                L("Gas specific gravity", "الكثافة النوعية للغاز"): yg,
            }):
                a_st = 0.00091 * t_res - 0.0125 * api
                pb = max(18.2 * (((rsi / yg) ** 0.83) * (10.0 ** a_st) - 1.4), 14.7)
                sg_o = 141.5 / (131.5 + api)
                bo_pb = 0.9759 + 0.00012 * ((rsi * ((yg / sg_o) ** 0.5) + 1.25 * t_res) ** 1.2)

                x_vis = (t_res ** -1.163) * np.exp(6.9824 - 0.04658 * api)
                mu_od = max((10.0 ** x_vis) - 1.0, 0.01)
                a_vis_pb = 10.715 * ((rsi + 100.0) ** -0.515)
                b_vis_pb = 5.44 * ((rsi + 150.0) ** -0.338)
                mu_ob = a_vis_pb * (mu_od ** b_vis_pb)

                p_pc, t_pc = gas_pseudocritical_sutton(yg)
                t_pr = (t_res + 459.67) / t_pc
                z_res = dranchuk_abou_kassem_z(p_res / p_pc, t_pr)

                co_vb = (-1433.0 + 5.0 * rsi + 17.2 * t_res - 1180.0 * yg + 12.61 * api) / (1e5 * max(p_res, pb))
                co_eff = float(np.clip(co_vb, 3e-6, 5e-5))

                show_metrics([
                    (L("Bubble-point pressure Pb", "ضغط نقطة الفقاعة Pb"), f"{pb:,.1f}", "psia", COLORS["amber"]),
                    (L("Bo at bubble point", "Bo عند نقطة الفقاعة"), f"{bo_pb:.3f}", "rb/STB", COLORS["teal"]),
                    (L("Oil viscosity at Pb", "لزوجة الزيت عند Pb"), f"{mu_ob:.4f}", "cP", COLORS["rose"]),
                    (L("Gas Z-factor at Pr", "معامل z عند Pr"), f"{z_res:.4f}", "", COLORS["blue"]),
                ])

                p_max_plot = max(p_res, pb + 500.0)
                p_arr = np.sort(np.unique(np.concatenate([np.linspace(50.0, p_max_plot, 25), [pb, p_res]])))
                rs_arr, bo_arr, mu_arr, z_arr, bg_arr = [], [], [], [], []
                for pressure in p_arr:
                    if pressure <= pb:
                        base_term = max((pressure / 18.2) + 1.4, 1e-6)
                        rs_calc = yg * ((base_term * (10.0 ** (-a_st))) ** (1.0 / 0.83))
                        rs_calc = min(rs_calc, rsi)
                        bo_calc = 0.9759 + 0.00012 * ((rs_calc * ((yg / sg_o) ** 0.5) + 1.25 * t_res) ** 1.2)
                        a_p = 10.715 * ((rs_calc + 100.0) ** -0.515)
                        b_p = 5.44 * ((rs_calc + 150.0) ** -0.338)
                        mu_calc = a_p * (mu_od ** b_p)
                    else:
                        rs_calc = rsi
                        bo_calc = bo_pb * np.exp(-co_eff * (pressure - pb))
                        m_vb = 2.6 * (pressure ** 1.187) * np.exp(-11.513 - 8.98e-5 * pressure)
                        mu_calc = mu_ob * ((pressure / pb) ** m_vb)

                    z_calc = dranchuk_abou_kassem_z(pressure / p_pc, t_pr)
                    bg_calc = 0.02827 * z_calc * (t_res + 459.67) / pressure
                    rs_arr.append(rs_calc)
                    bo_arr.append(bo_calc)
                    mu_arr.append(mu_calc)
                    z_arr.append(z_calc)
                    bg_arr.append(bg_calc)

                chart_specs = [
                    (L("Solution gas–oil ratio, Rs", "نسبة الغاز الذائب إلى الزيت Rs"), rs_arr, COLORS["amber"], "Rs (scf/STB)"),
                    (L("Oil formation volume factor, Bo", "معامل الحجم التكويني للزيت Bo"), bo_arr, COLORS["teal"], "Bo (rb/STB)"),
                    (L("Oil viscosity, μo", "لزوجة الزيت μo"), mu_arr, COLORS["rose"], "μo (cP)"),
                    (L("Gas compressibility factor, z", "معامل انضغاطية الغاز z"), z_arr, COLORS["blue"], "z"),
                ]
                for start in [0, 2]:
                    columns = st.columns(2)
                    for column, (title, values, color, y_title) in zip(columns, chart_specs[start:start + 2]):
                        with column:
                            fig = go.Figure(go.Scatter(x=p_arr, y=values, mode="lines+markers", line=dict(color=color, width=2.7), marker=dict(size=4)))
                            fig.add_vline(x=pb, line_dash="dash", line_color="#8494aa", annotation_text="Pb")
                            fig.update_xaxes(title_text=L("Pressure (psia)", "الضغط (psia)"))
                            fig.update_yaxes(title_text=y_title)
                            fig.update_layout(title=title, showlegend=False)
                            plotly_chart(fig, 320)

                pvt_table = pd.DataFrame({
                    "Pressure (psia)": np.round(p_arr, 1),
                    "z-factor": np.round(z_arr, 4),
                    "Bg (rcf/scf)": np.round(bg_arr, 5),
                    "Rs (scf/STB)": np.round(rs_arr, 1),
                    "Bo (rb/STB)": np.round(bo_arr, 4),
                    "Oil visc. (cP)": np.round(mu_arr, 4),
                }).sort_values("Pressure (psia)", ascending=False)
                download_csv(L("Download PVT table", "تنزيل جدول PVT"), pvt_table, f"PVT_{field_name or 'Field'}_{well_name or 'Well'}.csv", "pvt_export")
                st.dataframe(pvt_table, width="stretch", height=300, hide_index=True)

# =============================================================================
# 06 — Relative permeability (Corey)
# =============================================================================
with TABS[5]:
    section_header("06", L("Corey relative permeability", "النفاذية النسبية بمعادلة كوري"), L("Relative-permeability curves and ECLIPSE SWOF export. Enter saturation endpoints and Corey exponents, then click Calculate.", "منحنيات النفاذية النسبية وجدول SWOF لمحاكي ECLIPSE. أدخل قيم التشبع ونقاط النهاية وأسس كوري ثم اضغط زر الحساب."), L("Run-to-calculate", "حساب عند التشغيل"))
    c1, c2, c3 = st.columns(3)
    swc = c1.number_input(L("Connate-water saturation, Swc", "التشبع المائي الأولي Swc"), min_value=0.0, max_value=0.80, value=None, step=0.01, placeholder="0.20", key="rp_swc")
    sor = c2.number_input(L("Residual-oil saturation, Sorw", "التشبع بالزيت المتبقي Sorw"), min_value=0.0, max_value=0.80, value=None, step=0.01, placeholder="0.25", key="rp_sor")
    krw_max = c3.number_input(L("Water endpoint, Krw@Sorw", "نقطة نهاية الماء Krw@Sorw"), min_value=0.01, max_value=1.0, value=None, step=0.05, placeholder="0.30", key="rp_krwmax")

    c4, c5, c6 = st.columns(3)
    kro_max = c4.number_input(L("Oil endpoint, Kro@Swc", "نقطة نهاية الزيت Kro@Swc"), min_value=0.01, max_value=1.0, value=None, step=0.05, placeholder="0.80", key="rp_kromax")
    nw = c5.number_input(L("Water Corey exponent, nw", "أس كوري للماء nw"), min_value=1.0, max_value=6.0, value=None, step=0.1, placeholder="2.0", key="rp_nw")
    no = c6.number_input(L("Oil Corey exponent, no", "أس كوري للزيت no"), min_value=1.0, max_value=6.0, value=None, step=0.1, placeholder="2.0", key="rp_no")

    if run_module("relperm", L("Calculate relative permeability", "حساب النفاذية النسبية")):
        if check_required({"Swc": swc, "Sorw": sor, "Krw@Sorw": krw_max, "Kro@Swc": kro_max, "nw": nw, "no": no}):
            if swc + sor < 1.0:
                sw_array = np.linspace(swc, 1.0 - sor, 30)
                s_norm = (sw_array - swc) / (1.0 - swc - sor)
                krw_array = krw_max * (s_norm ** nw)
                kro_array = kro_max * ((1.0 - s_norm) ** no)
                pc_array = np.zeros_like(sw_array)
                show_metrics([
                    (L("Mobile-oil saturation window", "نطاق التشبع بالزيت المتحرك"), f"{(1.0 - swc - sor) * 100:.1f}", "%", COLORS["blue"]),
                    (L("Krw at Sorw", "Krw عند Sorw"), f"{krw_array[-1]:.3f}", "", COLORS["green"]),
                    (L("Kro at Swc", "Kro عند Swc"), f"{kro_array[0]:.3f}", "", COLORS["amber"]),
                ])
                left, right = st.columns([2, 1])
                with left:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=sw_array, y=krw_array, mode="lines", name="Krw", line=dict(color=COLORS["blue"], width=3)))
                    fig.add_trace(go.Scatter(x=sw_array, y=kro_array, mode="lines", name="Krow", line=dict(color=COLORS["green"], width=3)))
                    fig.update_xaxes(title_text="Sw", range=[0, 1])
                    fig.update_yaxes(title_text="Kr", range=[0, 1])
                    plotly_chart(fig, 450)
                with right:
                    swof = pd.DataFrame({"Sw": sw_array, "Krw": krw_array, "Krow": kro_array, "Pcow": pc_array})
                    download_csv(L("Download SWOF table", "تنزيل جدول SWOF"), swof, "SWOF_RelPerm.csv", "swof_export")
                    st.dataframe(swof.style.format("{:.4f}"), width="stretch", height=400, hide_index=True)
            else:
                st.error(L("Swc + Sorw must be less than 1.0.", "يجب أن يكون مجموع Swc وSorw أقل من 1.0."))

# =============================================================================
# 07 — Twelve streamlined engineering tools (Empty by default, run-to-calculate)
# =============================================================================
with TABS[6]:
    section_header("07", L("Reservoir engineering toolkit", "عدة حسابات هندسة المكامن"), L("Twelve verified engineering calculators including Gilbert's Choke Equation. Enter your values and click Run calculation.", "اثنتا عشرة حاسبة هندسية مراجَعة تتضمن معادلة الخانق لغيلبرت. أدخل قيمك واضغط على زر تشغيل الحساب."), L("12 Run-to-calculate tools", "12 أداة عند التشغيل"))
    run_label = L("Run calculation", "تشغيل الحساب")

    # 01 — Composite Vogel IPR (Pb optional -> defaults to saturated Vogel if blank)
    with st.expander(L("01  Composite / Two-phase IPR · Vogel", "01  الأداء الداخلي المركب / الثنائي الطور · فوجل"), expanded=True):
        c = st.columns(4)
        pr_v = c[0].number_input(L("Reservoir pressure Pr (psi)", "ضغط المكمن Pr (psi)"), value=None, min_value=1.0, placeholder="3000", key="v_pr")
        q_test = c[1].number_input(L("Test rate (STB/D)", "معدل الاختبار (STB/D)"), value=None, min_value=0.01, placeholder="1000", key="v_q")
        pwf_test = c[2].number_input(L("Test Pwf (psi)", "ضغط القاع المتدفق Pwf (psi)"), value=None, min_value=0.0, placeholder="2000", key="v_pwf")
        pb_v = c[3].number_input(L("Bubble point Pb (optional)", "نقطة الفقاعة Pb (اختياري)"), value=None, min_value=1.0, placeholder="= Pr", key="v_pb")
        if run_module("tool_vogel", run_label):
            if check_required({"Pr": pr_v, "q_test": q_test, "Pwf": pwf_test}):
                if pwf_test < pr_v:
                    pb_eff = pb_v if pb_v is not None else pr_v
                    pb_safe = max(pb_eff, 1e-6)
                    pwf_arr = np.linspace(0.0, pr_v, 60)
                    if pr_v <= pb_eff:
                        denom = 1.0 - 0.2 * (pwf_test / pr_v) - 0.8 * ((pwf_test / pr_v) ** 2)
                        qmax = q_test / denom
                        q_arr = qmax * (1.0 - 0.2 * (pwf_arr / pr_v) - 0.8 * ((pwf_arr / pr_v) ** 2))
                        j_val = (1.8 * qmax) / pr_v
                        mode_txt = L("Saturated (Pure Vogel)", "مشبع (فوجل الصرف)")
                    else:
                        if pwf_test >= pb_eff:
                            j_val = q_test / (pr_v - pwf_test)
                        else:
                            vogel_part = 1.0 - 0.2 * (pwf_test / pb_safe) - 0.8 * ((pwf_test / pb_safe) ** 2)
                            j_val = q_test / ((pr_v - pb_eff) + (pb_eff / 1.8) * vogel_part)
                        qb = j_val * (pr_v - pb_eff)
                        qmax = qb + (j_val * pb_eff) / 1.8
                        q_arr = np.where(
                            pwf_arr >= pb_eff,
                            j_val * (pr_v - pwf_arr),
                            qb + (j_val * pb_eff / 1.8) * (1.0 - 0.2 * (pwf_arr / pb_safe) - 0.8 * ((pwf_arr / pb_safe) ** 2)),
                        )
                        mode_txt = L("Undersaturated (Composite IPR)", "غير مشبع (IPR مركب)")

                    show_metrics([
                        (L("Absolute open flow, AOF", "أقصى معدل تدفق AOF"), f"{qmax:,.0f}", "STB/D", COLORS["green"]),
                        (L("Productivity index, J", "دليل الإنتاجية J"), f"{j_val:.2f}", "STB/D/psi", COLORS["blue"]),
                        (L("Reservoir regime", "نظام المكمن"), mode_txt, "", COLORS["amber"]),
                    ])
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=q_arr, y=pwf_arr, mode="lines", name="IPR", line=dict(color=COLORS["green"], width=3)))
                    fig.add_trace(go.Scatter(x=[q_test], y=[pwf_test], mode="markers", name=L("Test point", "نقطة الاختبار"), marker=dict(color=COLORS["rose"], size=11)))
                    if pr_v > pb_eff > 0:
                        fig.add_hline(y=pb_eff, line_dash="dash", line_color=COLORS["amber"], annotation_text="Pb")
                    fig.update_xaxes(title_text="Rate (STB/D)")
                    fig.update_yaxes(title_text="Pwf (psi)")
                    plotly_chart(fig, 360)
                else:
                    st.error(L("Pwf must be lower than reservoir pressure.", "يجب أن يكون Pwf أقل من ضغط المكمن."))

    # 02 — Horizontal-well productivity · Joshi (Standard rw = 0.328 ft)
    with st.expander(L("02  Horizontal-well productivity · Joshi", "02  إنتاجية البئر الأفقي · جوشي")):
        st.caption(L("Assumes standard wellbore radius rw = 0.328 ft and L < 2 × re.", "تعتمد نصف قطر البئر القياسي rw = 0.328 قدم وشرط L < 2 × re."))
        c = st.columns(4)
        kh_j = c[0].number_input(L("Horizontal kh (md)", "النفاذية الأفقية kh (md)"), value=None, min_value=0.001, placeholder="50", key="j_kh")
        kv_j = c[1].number_input(L("Vertical kv (md)", "النفاذية الرأسية kv (md)"), value=None, min_value=0.001, placeholder="5", key="j_kv")
        h_j = c[2].number_input(L("Reservoir height h (ft)", "سماكة المكمن h (قدم)"), value=None, min_value=1.0, placeholder="40", key="j_h")
        L_j = c[3].number_input(L("Horizontal length L (ft)", "طول القطاع الأفقي L (قدم)"), value=None, min_value=10.0, placeholder="2000", key="j_l")
        c = st.columns(4)
        re_j = c[0].number_input(L("Drainage radius re (ft)", "نصف قطر التصريف re (قدم)"), value=None, min_value=10.0, placeholder="1500", key="j_re")
        mu_j = c[1].number_input(L("Oil viscosity μo (cP)", "لزوجة الزيت μo (cP)"), value=None, min_value=0.01, placeholder="1.2", key="j_mu")
        bo_j = c[2].number_input("Bo (rb/STB)", value=None, min_value=0.5, placeholder="1.15", key="j_bo")
        dP_j = c[3].number_input(L("Drawdown ΔP (psi)", "هبوط الضغط ΔP (psi)"), value=None, min_value=1.0, placeholder="500", key="j_dp")
        if run_module("tool_joshi", run_label):
            if check_required({"kh": kh_j, "kv": kv_j, "h": h_j, "L": L_j, "re": re_j, "μo": mu_j, "Bo": bo_j, "ΔP": dP_j}):
                rw_std = 0.328
                beta = np.sqrt(kh_j / kv_j)
                if L_j >= 2.0 * re_j:
                    st.error(L("Horizontal length L must be less than drainage diameter (2 × re).", "يجب أن يكون طول القطاع الأفقي L أقل من قطر التصريف (2 × re)."))
                else:
                    a_j = (L_j / 2.0) * ((0.5 + np.sqrt(0.25 + (2.0 * re_j / L_j) ** 4)) ** 0.5)
                    if a_j <= L_j / 2.0 or (beta * h_j) <= (2.0 * rw_std):
                        st.error(L("Invalid geometry: verify reservoir dimensions.", "الأبعاد الهندسية غير صالحة."))
                    else:
                        denom_h = np.log((a_j + np.sqrt(a_j ** 2 - (L_j / 2.0) ** 2)) / (L_j / 2.0)) + (beta * h_j / L_j) * np.log((beta * h_j) / (2.0 * rw_std))
                        Qh = (7.08e-3 * kh_j * h_j * dP_j) / (mu_j * bo_j * denom_h)
                        Qv = (7.08e-3 * kh_j * h_j * dP_j) / (mu_j * bo_j * np.log(re_j / rw_std))
                        show_metrics([
                            (L("Horizontal-well rate", "معدل البئر الأفقي"), f"{Qh:,.0f}", "STB/D", COLORS["blue"]),
                            (L("Equivalent vertical-well rate", "معدل بئر رأسي مكافئ"), f"{Qv:,.0f}", "STB/D", "#a78bfa"),
                            (L("Productivity multiplier", "معامل تحسين الإنتاجية"), f"{Qh / Qv:.2f}×", "", COLORS["green"]),
                        ])

    # 03 — Nodal analysis · IPR / VLP
    with st.expander(L("03  Nodal analysis · IPR / VLP", "03  التحليل العقدي · IPR / VLP")):
        c = st.columns(5)
        pr_n = c[0].number_input(L("Reservoir pressure Pr (psi)", "ضغط المكمن Pr (psi)"), value=None, min_value=1.0, placeholder="2500", key="n_pr")
        pi_n = c[1].number_input(L("Productivity index PI", "دليل الإنتاجية PI"), value=None, min_value=0.01, placeholder="2.5", key="n_pi")
        pwh_n = c[2].number_input(L("Tubing-head pressure THP", "ضغط رأس البئر THP"), value=None, min_value=0.0, placeholder="200", key="n_pwh")
        tvd_n = c[3].number_input(L("True vertical depth TVD (ft)", "العمق الرأسي TVD (قدم)"), value=None, min_value=10.0, placeholder="5000", key="n_tvd")
        sg_n = c[4].number_input(L("Fluid specific gravity", "الكثافة النوعية للمائع"), value=None, min_value=0.2, max_value=1.5, placeholder="0.85", key="n_sg")
        if run_module("tool_nodal", run_label):
            if check_required({"Pr": pr_n, "PI": pi_n, "THP": pwh_n, "TVD": tvd_n, "SG": sg_n}):
                q_arr_n = np.linspace(0.0, pr_n * pi_n, 200)
                ipr_p = np.maximum(pr_n - (q_arr_n / pi_n), 0.0)
                vlp_p = pwh_n + (0.433 * sg_n * tvd_n) + 0.0001 * (q_arr_n ** 1.8)
                diff = ipr_p - vlp_p
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=q_arr_n, y=ipr_p, mode="lines", name="IPR", line=dict(color=COLORS["green"], width=3)))
                fig.add_trace(go.Scatter(x=q_arr_n, y=vlp_p, mode="lines", name="VLP (Simplified)", line=dict(color=COLORS["amber"], width=3)))
                cross_idx = np.where(np.diff(np.sign(diff)))[0]
                if len(cross_idx) > 0:
                    idx = cross_idx[0]
                    frac = diff[idx] / (diff[idx] - diff[idx + 1])
                    q_op = q_arr_n[idx] + frac * (q_arr_n[idx + 1] - q_arr_n[idx])
                    pwf_op = ipr_p[idx] + frac * (ipr_p[idx + 1] - ipr_p[idx])
                    show_metrics([
                        (L("Operating rate", "معدل التشغيل المتوقع"), f"{q_op:,.0f}", "STB/D", COLORS["green"]),
                        (L("Operating Pwf", "ضغط القاع التشغيلي Pwf"), f"{pwf_op:,.0f}", "psi", COLORS["blue"]),
                    ])
                    fig.add_trace(go.Scatter(x=[q_op], y=[pwf_op], mode="markers", name=L("Operating point", "نقطة التشغيل"), marker=dict(color=COLORS["rose"], size=12)))
                else:
                    st.warning(L("No natural flow intersection found (well may require artificial lift).", "لا توجد نقطة تقاطع للتدفق الطبيعي (قد يحتاج البئر إلى رفع صناعي)."))
                fig.update_xaxes(title_text="Rate (STB/D)")
                fig.update_yaxes(title_text="Pressure (psi)", range=[0, pr_n + 500])
                plotly_chart(fig, 400)

    # 04 — Water coning · Critical Rate (Meyer & Garder)
    with st.expander(L("04  Water coning · critical rate (Meyer & Garder)", "04  التكوّن المخروطي للماء · معدل الإنتاج الحرج")):
        st.caption(L("Uses standard drainage geometry (re = 1,000 ft, rw = 0.328 ft).", "تعتمد الأبعاد القياسية للتصريف (re = 1000 قدم، rw = 0.328 قدم)."))
        c = st.columns(3)
        kh_w = c[0].number_input(L("Effective oil permeability ko (md)", "النفاذية الفعالة للزيت ko (md)"), value=None, min_value=0.01, placeholder="50", key="c_kh")
        h_w = c[1].number_input(L("Oil-column thickness h (ft)", "سماكة عمود الزيت h (قدم)"), value=None, min_value=1.0, placeholder="50", key="c_h")
        hp_w = c[2].number_input(L("Perforated interval hp (ft)", "طول الفترة المثقوبة hp (قدم)"), value=None, min_value=0.5, placeholder="20", key="c_hp")
        c = st.columns(3)
        sg_w = c[0].number_input(L("Density contrast Δρ (g/cc)", "فرق الكثافة Δρ (g/cc)"), value=None, min_value=0.01, placeholder="0.25", key="c_sg")
        mu_w = c[1].number_input(L("Oil viscosity μo (cP)", "لزوجة الزيت μo (cP)"), value=None, min_value=0.01, placeholder="1.2", key="c_mu")
        bo_w = c[2].number_input("Bo (rb/STB)", value=None, min_value=0.5, placeholder="1.15", key="c_bo")
        if run_module("tool_coning", run_label):
            if check_required({"ko": kh_w, "h": h_w, "hp": hp_w, "Δρ": sg_w, "μo": mu_w, "Bo": bo_w}):
                if hp_w >= h_w:
                    st.error(L("Perforated interval hp must be less than oil-column thickness h.", "يجب أن تكون الفترة المثقوبة hp أقل من سماكة عمود الزيت h."))
                else:
                    Qc = (0.001535 * kh_w * sg_w * (h_w ** 2 - hp_w ** 2)) / (mu_w * bo_w * np.log(1000.0 / 0.328))
                    show_metrics([(L("Critical oil rate before water coning", "معدل الزيت الحرج قبل التكوّن المخروطي للماء"), f"{Qc:,.1f}", "STB/D", COLORS["amber"])])

    # 05 — Gas material balance · P/Z
    with st.expander(L("05  Gas material balance · P/Z", "05  الموازنة الحجمية للغاز · P/Z")):
        st.caption(L("Enter at least two pressure, Z-factor, and cumulative gas (Gp) rows below.", "أدخل صفّين على الأقل من الضغط ومعامل z والإنتاج التراكمي للغاز Gp أدناه."))
        pz_df = pd.DataFrame({
            "Pressure (psi)": pd.Series([None, None, None], dtype="float64"),
            "Z-factor": pd.Series([None, None, None], dtype="float64"),
            "Gp (BSCF)": pd.Series([None, None, None], dtype="float64"),
        })
        edited_pz = st.data_editor(pz_df, num_rows="dynamic", key="pz_data", width="stretch")
        if run_module("tool_pz", run_label):
            try:
                pz = edited_pz.apply(pd.to_numeric, errors="coerce").dropna()
                if len(pz) < 2 or pz["Gp (BSCF)"].nunique() < 2:
                    st.warning(L("Enter at least two complete rows with distinct Gp values.", "أدخل صفّين مكتملين على الأقل بقيم Gp مختلفة."))
                elif (pz["Z-factor"] <= 0).any():
                    st.error(L("Z-factor must be positive.", "يجب أن يكون معامل z موجباً."))
                else:
                    p_arr, z_arr, gp_arr = pz["Pressure (psi)"].values, pz["Z-factor"].values, pz["Gp (BSCF)"].values
                    slope, intercept = np.polyfit(gp_arr, p_arr / z_arr, 1)
                    if slope >= 0:
                        st.error(L("P/Z must decline with increasing Gp (slope must be negative).", "يجب أن يتناقص P/Z مع زيادة Gp (الميل يجب أن يكون سالباً)."))
                    else:
                        ogip = -intercept / slope
                        show_metrics([(L("Original gas in place, OGIP", "الغاز الأصلي في المكمن OGIP"), f"{ogip:,.2f}", "BSCF", COLORS["green"])])
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=gp_arr, y=p_arr / z_arr, mode="markers", name="P/Z", marker=dict(size=10, color=COLORS["rose"])))
                        x_line = np.linspace(0, ogip, 30)
                        fig.add_trace(go.Scatter(x=x_line, y=slope * x_line + intercept, mode="lines", name=L("Material-balance trend", "خط الموازنة الحجمية"), line=dict(dash="dash", color=COLORS["blue"])))
                        fig.update_xaxes(title_text="Gp (BSCF)")
                        fig.update_yaxes(title_text="P/Z (psi)")
                        plotly_chart(fig, 400)
            except (ValueError, TypeError, np.linalg.LinAlgError):
                st.error(L("Enter valid, distinct pressure and Gp points.", "أدخل نقاط ضغط وGp صالحة ومختلفة."))

    # 06 — Horner pressure build-up test (Clean 5 inputs + optional Skin toggle)
    with st.expander(L("06  Horner pressure build-up test", "06  اختبار تراكم الضغط بطريقة هورنر")):
        c = st.columns(5)
        q_h = c[0].number_input(L("Rate before shut-in q (STB/D)", "معدل الإنتاج قبل الإغلاق q"), value=None, min_value=0.1, placeholder="500", key="h_q")
        bo_h = c[1].number_input("Bo (rb/STB)", value=None, min_value=0.5, placeholder="1.2", key="h_bo")
        mu_h = c[2].number_input(L("Viscosity μ (cP)", "اللزوجة μ (cP)"), value=None, min_value=0.01, placeholder="1.5", key="h_mu")
        h_h = c[3].number_input(L("Net pay h (ft)", "صافي السماكة h (قدم)"), value=None, min_value=0.5, placeholder="40", key="h_h")
        slope_h = c[4].number_input(L("Horner slope m (psi/cycle)", "ميل هورنر m (psi/cycle)"), value=None, min_value=0.01, placeholder="50", key="h_m")

        calc_skin = st.checkbox(L("Also calculate Skin Factor (s)", "حساب معامل القشرة (Skin Factor) أيضاً"), value=False, key="h_calc_skin")
        p1hr = pwf0 = phi_h = ct_h = rw_h = None
        if calc_skin:
            c = st.columns(5)
            p1hr = c[0].number_input(L("P1hr (psi)", "الضغط عند ساعة P1hr"), value=None, placeholder="2500", key="h_p1")
            pwf0 = c[1].number_input(L("Pwf at shut-in (psi)", "ضغط القاع لحظة الإغلاق Pwf"), value=None, placeholder="2100", key="h_pwf0")
            phi_h = c[2].number_input(L("Porosity φ (v/v)", "المسامية φ (كسر)"), value=None, min_value=0.01, max_value=0.5, placeholder="0.15", key="h_phi")
            ct_h = c[3].number_input(L("Total comp. ct (1/psi)", "الانضغاطية الكلية ct"), value=None, min_value=1e-7, format="%.2e", placeholder="1.5e-5", key="h_ct")
            rw_h = c[4].number_input(L("Wellbore radius rw (ft)", "نصف قطر البئر rw"), value=None, min_value=0.05, placeholder="0.328", key="h_rw")

        if run_module("tool_horner", run_label):
            req = {"q": q_h, "Bo": bo_h, "μ": mu_h, "h": h_h, "m": slope_h}
            if calc_skin:
                req.update({"P1hr": p1hr, "Pwf": pwf0, "φ": phi_h, "ct": ct_h, "rw": rw_h})
            if check_required(req):
                k_val = (162.6 * q_h * bo_h * mu_h) / (abs(slope_h) * h_h)
                metrics = [(L("Permeability k (Horner)", "النفاذية k من تحليل هورنر"), f"{k_val:.2f}", "md", COLORS["green"])]
                if calc_skin:
                    skin_val = 1.151 * (((p1hr - pwf0) / abs(slope_h)) - np.log10(k_val / (phi_h * mu_h * ct_h * (rw_h ** 2))) + 3.23)
                    dp_skin = 0.869 * abs(slope_h) * skin_val
                    metrics.append((L("Skin factor, s", "معامل القشرة s"), f"{skin_val:.2f}", "", COLORS["amber"]))
                    metrics.append((L("Pressure drop due to skin", "هبوط الضغط بسبب القشرة"), f"{dp_skin:.1f}", "psi", COLORS["rose"]))
                show_metrics(metrics)

    # 07 — Fractional flow · Waterflood
    with st.expander(L("07  Fractional flow · waterflood", "07  الجريان الكسري · الغمر المائي")):
        st.caption(L("Uses baseline Corey endpoints (Krw* = 0.30, Kro* = 0.80, nw = no = 2.0).", "تعتمد معاملات كوري القياسية (Krw* = 0.30، Kro* = 0.80، nw = no = 2.0)."))
        c = st.columns(4)
        mu_oil = c[0].number_input(L("Oil viscosity μo (cP)", "لزوجة الزيت μo (cP)"), value=None, min_value=0.01, placeholder="2.5", key="f_muo")
        mu_wat = c[1].number_input(L("Water viscosity μw (cP)", "لزوجة الماء μw (cP)"), value=None, min_value=0.01, placeholder="0.8", key="f_muw")
        swc_f = c[2].number_input(L("Connate water Swc", "التشبع المائي الأولي Swc"), value=None, min_value=0.0, max_value=0.7, placeholder="0.20", key="f_swc")
        sor_f = c[3].number_input(L("Residual oil Sor", "الزيت المتبقي Sor"), value=None, min_value=0.0, max_value=0.7, placeholder="0.20", key="f_sor")
        if run_module("tool_fw", run_label):
            if check_required({"μo": mu_oil, "μw": mu_wat, "Swc": swc_f, "Sor": sor_f}):
                if swc_f + sor_f >= 1.0:
                    st.error(L("Swc + Sor must be less than 1.0.", "يجب أن يكون مجموع Swc وSor أقل من 1.0."))
                else:
                    sw_f = np.linspace(swc_f, 1.0 - sor_f, 60)
                    s_star = (sw_f - swc_f) / (1.0 - swc_f - sor_f)
                    krw_f = 0.3 * (s_star ** 2)
                    kro_f = 0.8 * ((1.0 - s_star) ** 2)
                    fw = 1.0 / (1.0 + (kro_f * mu_wat) / (krw_f * mu_oil + 1e-12))
                    mob_ratio = (0.3 / mu_wat) / (0.8 / mu_oil)
                    show_metrics([(L("End-point mobility ratio, M", "نسبة الحركية عند نقاط النهاية M"), f"{mob_ratio:.2f}", "", COLORS["green"] if mob_ratio <= 1.0 else COLORS["amber"])])
                    fig = go.Figure(go.Scatter(x=sw_f, y=fw, mode="lines", name="fw", line=dict(color=COLORS["blue"], width=3)))
                    fig.update_xaxes(title_text="Sw")
                    fig.update_yaxes(title_text=L("Water fractional flow, fw", "الكسر الجاري للماء fw"), range=[0, 1])
                    plotly_chart(fig, 380)

    # 08 — Radial flow · Darcy (PSS, standard rw = 0.328 ft)
    with st.expander(L("08  Radial flow · Darcy (Pseudo-Steady State)", "08  الجريان الشعاعي · دارسي")):
        st.caption(L("Assumes standard wellbore radius rw = 0.328 ft.", "تعتمد نصف قطر البئر القياسي rw = 0.328 قدم."))
        c = st.columns(4)
        k_d = c[0].number_input(L("Permeability k (md)", "النفاذية k (md)"), value=None, min_value=0.001, placeholder="50", key="d_k")
        h_d = c[1].number_input(L("Net pay h (ft)", "صافي السماكة h (قدم)"), value=None, min_value=0.5, placeholder="30", key="d_h")
        pr_d = c[2].number_input(L("Avg reservoir Pr (psi)", "ضغط المكمن Pr (psi)"), value=None, min_value=1.0, placeholder="2500", key="d_pr")
        pwf_d = c[3].number_input(L("Flowing Pwf (psi)", "ضغط القاع المتدفق Pwf (psi)"), value=None, min_value=0.0, placeholder="1500", key="d_pwf")
        c = st.columns(4)
        mu_d = c[0].number_input(L("Viscosity μo (cP)", "اللزوجة μo (cP)"), value=None, min_value=0.01, placeholder="1.2", key="d_mu")
        bo_d = c[1].number_input("Bo (rb/STB)", value=None, min_value=0.5, placeholder="1.15", key="d_bo")
        re_d = c[2].number_input(L("Drainage radius re (ft)", "نصف قطر التصريف re (قدم)"), value=None, min_value=10.0, placeholder="1490", key="d_re")
        skin_d = c[3].number_input(L("Skin factor s", "معامل القشرة s"), value=None, placeholder="2.0", key="d_skin")
        if run_module("tool_darcy", run_label):
            if check_required({"k": k_d, "h": h_d, "Pr": pr_d, "Pwf": pwf_d, "μo": mu_d, "Bo": bo_d, "re": re_d, "Skin": skin_d}):
                denom_d = np.log(re_d / 0.328) - 0.75 + skin_d
                if pr_d <= pwf_d:
                    st.error(L("Pr must exceed Pwf.", "يجب أن يكون Pr أكبر من Pwf."))
                elif denom_d <= 0:
                    st.error(L("Check ln(re/0.328) - 0.75 + s > 0.", "تحقق من أن المقام موجب."))
                else:
                    q_darcy = (7.08e-3 * k_d * h_d * (pr_d - pwf_d)) / (mu_d * bo_d * denom_d)
                    show_metrics([(L("Theoretical radial-flow rate", "معدل الجريان الشعاعي النظري"), f"{q_darcy:,.2f}", "STB/D", COLORS["blue"])])

    # 09 — Productivity index & AOF
    with st.expander(L("09  Productivity index & AOF", "09  دليل الإنتاجية والتدفق عند الفتح المطلق")):
        c = st.columns(3)
        q_pi = c[0].number_input(L("Test rate (STB/D)", "معدل الاختبار (STB/D)"), value=None, min_value=0.01, placeholder="1200", key="pi_q")
        pr_pi = c[1].number_input(L("Reservoir pressure Pr (psi)", "ضغط المكمن Pr (psi)"), value=None, min_value=1.0, placeholder="2800", key="pi_pr")
        pwf_pi = c[2].number_input(L("Flowing Pwf (psi)", "ضغط القاع المتدفق Pwf (psi)"), value=None, min_value=0.0, placeholder="1800", key="pi_pwf")
        if run_module("tool_pi", run_label):
            if check_required({"q": q_pi, "Pr": pr_pi, "Pwf": pwf_pi}):
                if pr_pi > pwf_pi:
                    j_pi = q_pi / (pr_pi - pwf_pi)
                    show_metrics([
                        (L("Productivity index, PI", "دليل الإنتاجية PI"), f"{j_pi:.2f}", "STB/D/psi", COLORS["blue"]),
                        (L("Absolute open flow, AOF", "التدفق عند الفتح المطلق AOF"), f"{j_pi * pr_pi:,.0f}", "STB/D", COLORS["green"]),
                    ])
                else:
                    st.error(L("Reservoir pressure must exceed Pwf.", "يجب أن يكون ضغط المكمن أكبر من Pwf."))

    # 10 — Gas initially in place
    with st.expander(L("10  Gas initially in place (GIIP)", "10  الغاز الأصلي في المكمن (GIIP)")):
        c = st.columns(5)
        a_g = c[0].number_input(L("Area (acres)", "المساحة (فدان)"), value=None, min_value=0.1, placeholder="640", key="g_a")
        h_g = c[1].number_input(L("Thickness (ft)", "السماكة (قدم)"), value=None, min_value=0.1, placeholder="50", key="g_h")
        p_g = c[2].number_input(L("Porosity (%)", "المسامية (%)"), value=None, min_value=0.1, max_value=50.0, placeholder="15", key="g_p")
        sw_g = c[3].number_input(L("Water saturation (%)", "التشبع المائي (%)"), value=None, min_value=0.0, max_value=99.0, placeholder="20", key="g_sw")
        bgi_g = c[4].number_input("Bgi (rcf/scf)", value=None, min_value=0.0001, format="%.5f", placeholder="0.00500", key="g_bgi")
        if run_module("tool_giip", run_label):
            if check_required({"Area": a_g, "Thickness": h_g, "Porosity": p_g, "Sw": sw_g, "Bgi": bgi_g}):
                giip = 43560.0 * a_g * h_g * (p_g / 100.0) * (1.0 - sw_g / 100.0) / bgi_g
                show_metrics([(L("Gas initially in place, GIIP", "الغاز الأصلي في المكمن GIIP"), f"{giip / 1e9:,.2f}", "BSCF", "#a78bfa")])

    # 11 — API ↔ Specific Gravity (Bidirectional)
    with st.expander(L("11  API ↔ specific gravity", "11  التحويل بين كثافة API والكثافة النوعية")):
        conv_dir = st.radio(L("Conversion direction", "اتجاه التحويل"), ["API → Specific Gravity", "Specific Gravity → API"], horizontal=True, key="api_dir")
        if conv_dir == "API → Specific Gravity":
            api_conv = st.number_input(L("Oil API gravity (°API)", "كثافة الزيت API"), value=None, min_value=1.0, max_value=100.0, placeholder="35.0", key="api_val")
            if run_module("tool_api", run_label):
                if check_required({"API": api_conv}):
                    sg_conv = 141.5 / (131.5 + api_conv)
                    show_metrics([
                        (L("Specific gravity", "الكثافة النوعية"), f"{sg_conv:.4f}", "", COLORS["blue"]),
                        (L("Oil density", "كثافة الزيت"), f"{sg_conv * 62.4:.2f}", "lb/ft³", COLORS["amber"]),
                    ])
        else:
            sg_conv_in = st.number_input(L("Oil specific gravity (water=1)", "الكثافة النوعية للزيت"), value=None, min_value=0.5, max_value=1.1, step=0.01, placeholder="0.85", key="sg_val")
            if run_module("tool_api_rev", run_label):
                if check_required({"SG": sg_conv_in}):
                    api_out = (141.5 / sg_conv_in) - 131.5
                    show_metrics([
                        (L("Oil API gravity", "كثافة الزيت API"), f"{api_out:.2f}", "°API", COLORS["green"]),
                        (L("Oil density", "كثافة الزيت"), f"{sg_conv_in * 62.4:.2f}", "lb/ft³", COLORS["amber"]),
                    ])

    # 12 — Wellhead Choke Rate · Gilbert's Equation (Clean 4 core inputs)
    with st.expander(L("12  Wellhead choke rate · Gilbert's equation", "12  حساب معدل الإنتاج من الخانق · معادلة غيلبرت")):
        st.caption(L("Critical two-phase choke flow: qL = (Pwh × S^b) / (C × GLR^a). Valid when P_downstream / Pwh ≤ 0.55–0.70.", "التدفق الحرج عبر الخانق السطحي: qL = (Pwh × S^b) / (C × GLR^a). تُطبَّق عند تحقق شرط التدفق الحرج."))
        c = st.columns(4)
        choke_corr = c[0].selectbox(L("Correlation", "المعادلة"), ["Gilbert (1954)", "Baxendell (1958)", "Ros (1960)", "Achong (1961)"], key="chk_corr")
        pwh_chk = c[1].number_input(L("Flowing WHP, Pwh (psi)", "ضغط رأس البئر Pwh (psi)"), value=None, min_value=1.0, placeholder="500", key="chk_pwh")
        s_chk = c[2].number_input(L("Choke size S (in 1/64\")", "مقاس الخانق S (بمضاعفات 1/64 بوصة)"), value=None, min_value=1.0, max_value=256.0, step=1.0, placeholder="32", key="chk_s")
        glr_chk = c[3].number_input(L("GLR (scf/STB)", "نسبة الغاز للسائل GLR (scf/STB)"), value=None, min_value=1.0, placeholder="500", key="chk_glr")

        if run_module("tool_gilbert", run_label):
            if check_required({"Pwh": pwh_chk, "Choke Size S": s_chk, "GLR": glr_chk}):
                corr_params = {
                    "Gilbert (1954)": (10.0, 0.546, 1.89),
                    "Baxendell (1958)": (9.56, 0.546, 1.93),
                    "Ros (1960)": (17.4, 0.500, 2.00),
                    "Achong (1961)": (3.82, 0.650, 1.88),
                }
                c_coef, a_exp, b_exp = corr_params[choke_corr]
                q_liq = (pwh_chk * (s_chk ** b_exp)) / (c_coef * (glr_chk ** a_exp))
                show_metrics([
                    (L("Liquid rate, qL", "معدل السائل الكلي qL"), f"{q_liq:,.1f}", "STB/D", COLORS["green"]),
                    (L("Choke diameter", "قطر الخانق الفعلي"), f"{s_chk / 64.0:.3f}", "in", COLORS["blue"]),
                ])
                s_range = np.linspace(max(4.0, s_chk * 0.4), min(128.0, s_chk * 1.6), 40)
                q_range = (pwh_chk * (s_range ** b_exp)) / (c_coef * (glr_chk ** a_exp))
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=s_range, y=q_range, mode="lines", name=choke_corr, line=dict(color=COLORS["green"], width=3)))
                fig.add_trace(go.Scatter(x=[s_chk], y=[q_liq], mode="markers", name=L("Current choke", "الخانق الحالي"), marker=dict(color=COLORS["rose"], size=11)))
                fig.update_xaxes(title_text=L("Choke size (1/64\")", "مقاس الخانق (1/64 بوصة)"))
                fig.update_yaxes(title_text=L("Liquid rate qL (STB/D)", "معدل السائل qL (STB/D)"))
                fig.update_layout(title=L("Choke performance sensitivity", "حساسية الإنتاج لمقاس الخانق"))
                plotly_chart(fig, 360)

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown(
    f'''<footer class="sr-footer">
        <div class="sr-footer-author">{L("Designed & Developed by <span>NASR BALASH</span>", "تصميم وتطوير المهندس <span>نصر بلاش</span>")}</div>
        <div class="sr-footer-review">{L("Equations Review: Mohsen Ali", "المراجعة الفنية: محسن علي")}</div>
        <div class="sr-footer-org">{logo_img(30)}<span>{L("Sirte Oil Company · Reservoir Engineering Department · Reservoir Atlas V1.0", "شركة سرت لإنتاج وتصنيع النفط والغاز · إدارة هندسة المكامن · أطلس المكامن V1.0")}</span></div>
    </footer>''',
    unsafe_allow_html=True,
)
