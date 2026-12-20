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
    page_title="Sirte Reservoir Atlas V1.0 | أطلس سرت للمكامن",
    page_icon=str(APP_ROOT / "logo.png") if (APP_ROOT / "logo.png").exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Session state defaults
# -----------------------------------------------------------------------------
for _k, _v in [
    ("language", "English"),
    ("theme", "Dark"),
    ("workspace", "ws_prod"),
    ("production_df", None),
    ("production_name", ""),
    ("log_df", None),
    ("log_name", ""),
    ("log_loader_used", ""),
    ("shared_pvt", None),
    ("shared_petro", None),
    ("exec_summary", {}),
]:
    st.session_state.setdefault(_k, _v)

LANG = "ar" if st.session_state["language"] == "العربية" else "en"
DARK = st.session_state["theme"] == "Dark"


def L(en: str, ar: str) -> str:
    return ar if LANG == "ar" else en


# Language-independent internal codes
WS_CODES = ["ws_prod", "ws_petro", "ws_fluid", "ws_perf", "ws_res", "ws_summary"]
PROD_MODES = ["monthly_vol", "daily", "monthly_rate"]
OUTLIER_MODES = ["flag", "replace", "remove"]
SCALE_MODES = ["log", "linear"]


def fmt_ws(code: str) -> str:
    return {
        "ws_prod": L("01 · Production & Surveillance", "01 · الإنتاج ومراقبة الآبار"),
        "ws_petro": L("02 · Petrophysics & Core", "02 · البتروفيزياء واللباب"),
        "ws_fluid": L("03 · Fluid & Rock Dynamics", "03 · ديناميكا الموائع والصخور"),
        "ws_perf": L("04 · Well Performance & PTA", "04 · أداء الآبار واختبارات الضغط"),
        "ws_res": L("05 · Reserves & Material Balance", "05 · الاحتياطي والموازنة المادية"),
        "ws_summary": L("06 · Executive Summary", "06 · الملخص التنفيذي"),
    }[code]


def fmt_prod_mode(code: str) -> str:
    return {
        "monthly_vol": L("Monthly volume (STB/Month)", "حجم شهري (STB/Month)"),
        "daily": L("Daily volume (STB/day produced)", "حجم يومي منتَج (STB/day)"),
        "monthly_rate": L("Monthly avg daily rate (STB/D)", "معدل يومي بصفوف شهرية (STB/D)"),
    }[code]


def fmt_outlier(code: str) -> str:
    return {
        "flag": L("Flag only (keep values)", "تمييز فقط دون تعديل"),
        "replace": L("Auto-fix (rolling median)", "تصحيح تلقائي بالوسيط المتحرك"),
        "remove": L("Remove outlier rows", "حذف الصفوف الشاذة"),
    }[code]


def fmt_scale(code: str) -> str:
    return {"log": L("Logarithmic", "لوغاريتمي"), "linear": L("Linear", "خطي")}[code]


def record_summary(section: str, data: dict[str, str]) -> None:
    st.session_state["exec_summary"][section] = data


def run_module(key: str, label: str) -> bool:
    sk = f"ran_{key}"
    st.session_state.setdefault(sk, False)
    if st.button(label, key=f"btn_{key}", type="primary", width="stretch"):
        st.session_state[sk] = True
    return bool(st.session_state[sk])


def check_required(fields: dict[str, object]) -> bool:
    missing = [k for k, v in fields.items() if v is None]
    if missing:
        st.warning(L(f"Enter required values: {', '.join(missing)}", f"يرجى إدخال القيم المطلوبة: {'، '.join(missing)}"))
        return False
    return True


def sync_choice(key: str, options: list[str], default_idx: int = 0) -> None:
    if not options:
        return
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[min(default_idx, len(options) - 1)]


def deduplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    seen: dict[str, int] = {}
    cols: list[str] = []
    for c in df.columns:
        name = str(c).strip() or "Column"
        if name in seen:
            seen[name] += 1
            cols.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            cols.append(name)
    out = df.copy()
    out.columns = cols
    return out


def read_csv_robust(raw: bytes) -> pd.DataFrame:
    """Read CSV bytes with encoding fallback (UTF-8 / Windows-1256 / Latin-1) and delimiter sniffing."""
    text = None
    for enc in ("utf-8-sig", "cp1256", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw.decode("latin-1", errors="replace")
    try:
        return pd.read_csv(io.StringIO(text), sep=None, engine="python")
    except Exception:
        return pd.read_csv(io.StringIO(text))


# -----------------------------------------------------------------------------
# Visual theme & styling
# -----------------------------------------------------------------------------
COLORS = {
    "bg": "#070d17" if DARK else "#f1f5fa",
    "surface": "rgba(14,25,42,.90)" if DARK else "rgba(255,255,255,.94)",
    "surface2": "#101e31" if DARK else "#f7f9fc",
    "text": "#edf3fb" if DARK else "#14243a",
    "soft": "#b7c5d6" if DARK else "#42556e",
    "muted": "#8092a9" if DARK else "#6e8097",
    "border": "rgba(148,163,184,.16)" if DARK else "rgba(30,55,85,.12)",
    "input": "#0a1423" if DARK else "#f8fbff",
    "grid": "rgba(148,163,184,.10)" if DARK else "rgba(70,95,125,.12)",
    "blue": "#6d9cff" if DARK else "#4b7bec",
    "green": "#34d399" if DARK else "#159a72",
    "teal": "#2dd4bf" if DARK else "#0ea894",
    "amber": "#fbbf24" if DARK else "#c68a12",
    "rose": "#fb7185" if DARK else "#d9526c",
    "violet": "#a78bfa" if DARK else "#7c5cbf",
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');
:root {{ --bg:{COLORS['bg']};--surface:{COLORS['surface']};--surface2:{COLORS['surface2']};--text:{COLORS['text']};--soft:{COLORS['soft']};--muted:{COLORS['muted']};--border:{COLORS['border']};--input:{COLORS['input']};--blue:{COLORS['blue']}; }}
html,body,[class*="css"] {{ font-family:'Inter','Segoe UI',Tahoma,Arial,sans-serif; }}
html {{ direction:{'rtl' if LANG == 'ar' else 'ltr'};scroll-behavior:smooth; }}
[data-testid="stAppViewContainer"] {{ color:var(--text);background:radial-gradient(ellipse 70% 38% at 5% -5%,rgba(75,123,236,.13),transparent 70%),radial-gradient(ellipse 45% 30% at 100% 0%,rgba(45,212,191,.06),transparent 70%),var(--bg); }}
[data-testid="stHeader"] {{ background:{'rgba(7,13,23,.78)' if DARK else 'rgba(250,252,255,.84)'};backdrop-filter:blur(18px); }}
[data-testid="stDecoration"] {{ height:2px;background:linear-gradient(90deg,#2dd4bf,#5b8cff,#a78bfa); }}
[data-testid="stMainBlockContainer"] {{ max-width:1680px;padding:1.3rem 2rem 4rem;direction:{'rtl' if LANG == 'ar' else 'ltr'}; }}
[data-testid="stSidebar"] {{ background:{'#080f1b' if DARK else '#f8fbff'};border-inline-end:1px solid var(--border); }}
[data-testid="stSidebar"]>div:first-child {{ padding:.9rem .85rem 2rem;direction:{'rtl' if LANG == 'ar' else 'ltr'}; }}
h1,h2,h3,h4,h5,h6,p,label,.stMarkdown {{ color:var(--text); }}
.sr-brand {{ display:flex;align-items:center;gap:12px;padding:4px 4px 14px;border-bottom:1px solid var(--border);margin-bottom:12px; }}
.sr-brand-logo,.sr-hero-logo {{ display:grid;place-items:center;background:linear-gradient(145deg,#fff,#eaf0fa);border:1px solid rgba(255,255,255,.55);box-shadow:0 10px 24px rgba(0,0,0,.16); }}
.sr-brand-logo {{ width:46px;height:46px;border-radius:12px;flex:0 0 auto; }}
.sr-brand-logo img {{ width:36px;height:36px;object-fit:contain; }}
.sr-brand strong {{ display:block;font-size:13px;letter-spacing:.12em; }}
.sr-brand span {{ display:block;color:var(--muted);font-size:9px;margin-top:3px; }}
.settings-label {{ color:var(--muted);font-size:8px;font-weight:700;letter-spacing:.13em;margin:10px 0 6px; }}
.sr-hero {{ position:relative;isolation:isolate;overflow:hidden;padding:22px 26px 0;margin-bottom:16px;background:linear-gradient(118deg,rgba(20,40,67,.98),rgba(9,23,41,.99));border:1px solid rgba(148,173,211,.22);border-radius:20px;box-shadow:0 18px 48px rgba(0,0,0,.16); }}
.sr-hero:before {{ position:absolute;z-index:-1;inset:0;content:'';opacity:.16;background-image:linear-gradient(rgba(139,174,238,.14) 1px,transparent 1px),linear-gradient(90deg,rgba(139,174,238,.14) 1px,transparent 1px);background-size:34px 34px;mask-image:linear-gradient(100deg,transparent,#000); }}
.sr-hero-main {{ display:flex;align-items:center;gap:16px; }}
.sr-hero-logo {{ width:70px;height:70px;border-radius:18px;flex:0 0 auto; }}
.sr-hero-logo img {{ width:56px;height:56px;object-fit:contain; }}
.sr-eyebrow {{ display:flex;align-items:center;gap:8px;color:#91b5f5;font-size:9px;font-weight:700;letter-spacing:.1em;text-transform:uppercase; }}
.sr-eyebrow i {{ width:6px;height:6px;background:#34d399;border-radius:50%;box-shadow:0 0 0 4px rgba(52,211,153,.12); }}
.sr-hero h1 {{ color:#f4f8fd;font-size:clamp(24px,2.4vw,36px);margin:6px 0 0;line-height:1.2; }}
.sr-hero h1 span {{ color:#8fb5ff;font-weight:500; }}
.sr-hero p {{ color:#93a7bf;font-size:11px;line-height:1.7;margin:6px 0 0; }}
.sr-hero-footer {{ display:flex;align-items:center;justify-content:space-between;margin-top:18px;padding:12px 0;border-top:1px solid rgba(148,163,184,.13); }}
.sr-stats {{ display:flex;align-items:center; }}
.sr-stat {{ display:flex;align-items:center;gap:8px;padding:0 18px;border-inline-end:1px solid rgba(148,163,184,.13); }}
.sr-stat:first-child {{ padding-inline-start:0; }}
.sr-stat:last-child {{ border:0; }}
.sr-stat strong {{ color:#e6eef9;font-family:'JetBrains Mono',monospace;font-size:14px; }}
.sr-stat span,.sr-project {{ color:#8295ac;font-size:9px; }}
.section-head {{ display:flex;align-items:flex-end;justify-content:space-between;gap:18px;margin:.8rem 0 1rem;padding-bottom:14px;border-bottom:1px solid var(--border); }}
.section-kicker {{ color:var(--blue);font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.1em;text-transform:uppercase;margin-bottom:5px; }}
.section-head h2 {{ font-size:22px;margin:0;line-height:1.3; }}
.section-head p {{ color:var(--muted);font-size:11px;line-height:1.7;margin:6px 0 0;max-width:880px; }}
.live-badge {{ display:inline-flex;align-items:center;gap:7px;padding:6px 10px;color:{COLORS['green']};background:rgba(52,211,153,.08);border:1px solid rgba(52,211,153,.2);border-radius:99px;font-size:9px;white-space:nowrap; }}
.live-badge i {{ width:5px;height:5px;background:{COLORS['green']};border-radius:50%; }}
.sync-pill {{ display:inline-flex;align-items:center;gap:6px;padding:5px 9px;margin:3px 0;font-size:9px;color:{COLORS['teal']};background:rgba(45,212,191,.09);border:1px solid rgba(45,212,191,.22);border-radius:8px;width:100%; }}
.metric-card {{ --accent:{COLORS['blue']};position:relative;min-height:96px;padding:13px 15px;margin-bottom:10px;overflow:hidden;background:var(--surface);border:1px solid var(--border);border-radius:12px;box-shadow:0 8px 22px rgba(0,0,0,.07); }}
.metric-card:before {{ position:absolute;top:0;right:0;left:0;height:2px;content:'';background:linear-gradient(90deg,var(--accent),transparent 82%); }}
.metric-label {{ display:flex;align-items:center;justify-content:space-between;gap:6px;color:var(--muted);font-size:8px;font-weight:650;letter-spacing:.06em;text-transform:uppercase;white-space:nowrap;overflow:hidden;text-overflow:ellipsis; }}
.metric-label i {{ flex:0 0 auto;width:6px;height:6px;background:var(--accent);border-radius:50%; }}
.metric-value {{ margin-top:13px;color:var(--text);font-family:'JetBrains Mono',monospace;font-size:clamp(18px,1.7vw,23px);font-weight:600;letter-spacing:-.04em; }}
.metric-value small {{ color:var(--muted);font-family:'Inter',sans-serif;font-size:8px;margin-inline-start:5px; }}
.subsection {{ display:flex;align-items:center;gap:8px;margin:16px 0 9px;font-size:12px;font-weight:650; }}
.subsection:before {{ width:3px;height:14px;content:'';background:var(--blue);border-radius:5px; }}
.empty {{ padding:34px 22px;margin:14px 0;text-align:center;background:radial-gradient(ellipse 55% 70% at 50% 0%,rgba(91,140,255,.08),transparent),var(--surface);border:1px dashed var(--border);border-radius:14px; }}
.empty h3 {{ font-size:17px;margin:6px 0; }}
.empty p {{ color:var(--muted);font-size:11px;line-height:1.75;max-width:600px;margin:0 auto; }}
[data-testid="stPlotlyChart"] {{ padding:5px;background:var(--surface);border:1px solid var(--border);border-radius:13px;overflow:hidden; }}
[data-testid="stDataFrame"],[data-testid="stTable"] {{ border:1px solid var(--border);border-radius:10px;overflow:hidden; }}
[data-testid="stFileUploaderDropzone"] {{ background:var(--input);border:1px dashed var(--border);border-radius:10px;padding:14px 12px; }}
[data-testid="stExpander"] {{ background:var(--surface);border:1px solid var(--border);border-radius:11px;margin-bottom:8px; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ background:var(--surface);border-color:var(--border) !important;border-radius:12px; }}
.stTextInput input,.stNumberInput input,[data-testid="stSelectbox"] [data-baseweb="select"]>div {{ min-height:38px;color:var(--text);background:var(--input);border:1px solid var(--border);border-radius:8px;font-size:11px; }}
.stButton>button,.stDownloadButton>button {{ min-height:38px;color:#f7faff;background:linear-gradient(180deg,#6d9cff,#4b7bec);border:1px solid rgba(151,181,255,.3);border-radius:8px;font-size:10px;font-weight:650; }}
.stTabs [role="tablist"] {{ gap:4px;padding:4px;background:{'rgba(8,15,27,.86)' if DARK else 'rgba(250,252,255,.92)'};border:1px solid var(--border);border-radius:11px;overflow-x:auto; }}
.stTabs [role="tab"] {{ height:auto;padding:8px 12px;color:var(--muted);border:0;border-radius:7px;font-size:10px;font-weight:600;white-space:nowrap; }}
.stTabs [role="tab"][aria-selected="true"] {{ color:var(--text);background:rgba(91,140,255,.16);box-shadow:inset 0 0 0 1px rgba(121,165,255,.22); }}
.stTabs [role="tablist"] [data-baseweb="tab-highlight"],.stTabs [role="tablist"] [data-baseweb="tab-border"] {{ display:none; }}
.sr-footer {{ display:flex;flex-direction:column;align-items:center;justify-content:center;gap:5px;margin-top:36px;padding:24px 12px 16px;border-top:1px solid var(--border);text-align:center; }}
.sr-footer-author {{ font-size:15px;font-weight:700;color:var(--text); }}
.sr-footer-author span {{ color:var(--blue);font-weight:800; }}
.sr-footer-review {{ font-size:15px;font-weight:600;color:var(--soft); }}
.sr-footer-org {{ display:flex;align-items:center;justify-content:center;gap:10px;font-size:15px;color:var(--soft);font-weight:600;margin-top:4px; }}
.sr-footer-org img {{ width:30px;height:30px;object-fit:contain; }}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Shared UI helpers & Plotly configuration
# -----------------------------------------------------------------------------
@st.cache_data
def _load_logo_b64() -> str:
    try:
        return base64.b64encode((APP_ROOT / "logo.png").read_bytes()).decode()
    except OSError:
        return ""


LOGO_B64 = _load_logo_b64()


def logo_img(size: int) -> str:
    if LOGO_B64:
        return f'<img src="data:image/png;base64,{LOGO_B64}" width="{size}" height="{size}" style="width:{size}px;height:{size}px;object-fit:contain;" alt="Sirte Oil Company">'
    return '<strong style="color:#2458b8;font-size:11px">SIRTE</strong>'


def show_metrics(items: list[tuple[str, str, str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (title, value, unit, accent) in zip(cols, items):
        col.markdown(
            f'<div class="metric-card" style="--accent:{accent}"><div class="metric-label">{escape(str(title))}<i></i></div>'
            f'<div class="metric-value">{escape(str(value))}<small>{escape(unit)}</small></div></div>',
            unsafe_allow_html=True,
        )


def section_header(num: str, title: str, desc: str, scope_tag: str, badge: str | None = None) -> None:
    b_html = f'<span class="live-badge"><i></i>{escape(badge)}</span>' if badge else ""
    st.markdown(
        f'<div class="section-head"><div><div class="section-kicker">{escape(num)} · {escape(scope_tag)}</div>'
        f'<h2>{escape(title)}</h2><p>{escape(desc)}</p></div>{b_html}</div>',
        unsafe_allow_html=True,
    )


def subsection(title: str) -> None:
    st.markdown(f'<div class="subsection">{escape(title)}</div>', unsafe_allow_html=True)


def empty_state(title: str, desc: str) -> None:
    st.markdown(f'<div class="empty"><h3>{escape(title)}</h3><p>{escape(desc)}</p></div>', unsafe_allow_html=True)


pio.templates["sirte_v2"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, Segoe UI, sans-serif", size=11, color=COLORS["muted"]),
    colorway=[COLORS["blue"], COLORS["green"], COLORS["amber"], COLORS["rose"], COLORS["violet"], COLORS["teal"]],
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=56, r=28, t=58, b=46),
    hoverlabel=dict(bgcolor=COLORS["surface2"], font=dict(color=COLORS["text"])),
    legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=9)),
    xaxis=dict(gridcolor=COLORS["grid"], zeroline=False, tickfont=dict(size=9)),
    yaxis=dict(gridcolor=COLORS["grid"], zeroline=False, tickfont=dict(size=9)),
))
PLOT_CFG = {"displaylogo": False, "responsive": True, "toImageButtonOptions": {"filename": "sirte_atlas_plot", "scale": 2}}


def plotly_chart(fig: go.Figure, height: int | None = None) -> None:
    fig.update_layout(template="sirte_v2")
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, config=PLOT_CFG, width="stretch", theme=None)


def download_csv(label: str, frame: pd.DataFrame, filename: str, key: str) -> None:
    st.download_button(label, data=frame.to_csv(index=False).encode("utf-8-sig"), file_name=filename, mime="text/csv", key=key)


def download_text(label: str, content: str, filename: str, key: str, mime: str = "text/plain") -> None:
    st.download_button(label, data=content.encode("utf-8"), file_name=filename, mime=mime, key=key)


# -----------------------------------------------------------------------------
# Engineering physics & correlations
# -----------------------------------------------------------------------------
def gas_pseudocritical_sutton(yg: float) -> tuple[float, float]:
    return float(756.8 - 131.0 * yg - 3.6 * yg ** 2), float(169.2 + 349.5 * yg - 74.0 * yg ** 2)


def dranchuk_abou_kassem_z(p_pr: float, t_pr: float) -> float:
    if p_pr <= 0 or t_pr <= 0:
        return 1.0
    a1, a2, a3, a4, a5 = 0.3265, -1.0700, -0.5339, 0.01569, -0.05165
    a6, a7, a8, a9, a10, a11 = 0.5475, -0.7361, 0.1844, 0.1056, 0.6134, 0.7210
    c1 = a1 + a2 / t_pr + a3 / t_pr ** 3 + a4 / t_pr ** 4 + a5 / t_pr ** 5
    c2 = a6 + a7 / t_pr + a8 / t_pr ** 2
    c3 = a9 * (a7 / t_pr + a8 / t_pr ** 2)
    c4 = a10 / t_pr ** 3
    rhs = 0.27 * p_pr / t_pr
    rho = max(rhs, 1e-6)
    for _ in range(50):
        u = a11 * rho ** 2
        eu = np.exp(-min(u, 50.0))
        f = 1.0 + c1 * rho + c2 * rho ** 2 - c3 * rho ** 5 + c4 * rho ** 2 * (1.0 + u) * eu - rhs / rho
        df = c1 + 2.0 * c2 * rho - 5.0 * c3 * rho ** 4 + 2.0 * c4 * rho * (1.0 + u - u ** 2) * eu + rhs / rho ** 2
        if abs(df) < 1e-12:
            break
        rho_new = max(rho - f / df, 1e-7)
        if abs(rho_new - rho) < 1e-8:
            rho = rho_new
            break
        rho = rho_new
    return float(np.clip(rhs / rho, 0.05, 5.0))


def lee_gonzalez_gas_visc(p_psia: float, t_f: float, yg: float, z: float) -> float:
    """Lee–Gonzalez–Eakin (1966) gas viscosity in cP."""
    t_r = t_f + 459.67
    mg = 28.967 * yg
    rho_g = (p_psia * mg) / (10.7316 * max(z, 0.05) * t_r * 62.428)
    k_val = ((9.379 + 0.01607 * mg) * (t_r ** 1.5)) / (209.2 + 19.26 * mg + t_r)
    x_val = 3.448 + 986.4 / t_r + 0.01009 * mg
    y_val = 2.447 - 0.2224 * x_val
    return float(max(1e-4 * k_val * np.exp(x_val * (rho_g ** y_val)), 1e-4))


def arps_equation(t, qi, b, di):
    t_arr = np.asarray(t, dtype=float)
    return qi * np.exp(-di * t_arr) if b < 1e-4 else qi / ((1.0 + b * di * t_arr) ** (1.0 / b))


def fix_two_digit_years(s: pd.Series) -> pd.Series:
    cutoff = pd.Timestamp.now().year + 10
    mask = s.dt.year > cutoff
    if mask.any():
        s = s.copy()
        s.loc[mask] = s.loc[mask] - pd.DateOffset(years=100)
    return s


def compute_vlp_curve(
    q_arr: np.ndarray, whp: float, tvd: float, id_in: float, wc_pct: float,
    glr: float, api: float, yg: float, t_avg: float = 150.0,
) -> np.ndarray:
    """Multiphase VLP estimate combining gas-expanded mixture head + Darcy-Weisbach friction.
    NOTE: simplified homogeneous-type model (constant friction factor) — screening-level accuracy only."""
    sg_o = 141.5 / (131.5 + api)
    wc = np.clip(wc_pct / 100.0, 0.0, 0.99)
    rho_l = (sg_o * (1.0 - wc) + 1.03 * wc) * 62.4  # lb/ft3
    d_ft = max(id_in / 12.0, 0.05)
    area_ft2 = np.pi * (d_ft ** 2) / 4.0
    p_pc, t_pc = gas_pseudocritical_sutton(yg)
    t_r = t_avg + 459.67

    pwf_out = np.zeros_like(q_arr, dtype=float)
    for idx, q in enumerate(q_arr):
        q_eff = max(float(q), 1e-3)
        p_est = whp + 0.35 * tvd
        for _ in range(3):
            p_avg = max(0.5 * (whp + p_est), 14.7)
            z = dranchuk_abou_kassem_z(p_avg / p_pc, t_r / t_pc)
            bg_rcf = 0.02827 * z * t_r / p_avg
            q_l_cfs = (q_eff * 5.61458) / 86400.0
            q_g_cfs = (q_eff * max(glr, 0.0) * bg_rcf) / 86400.0
            lam_l = q_l_cfs / (q_l_cfs + q_g_cfs + 1e-12)
            hl = np.clip(lam_l + 0.15 * (1.0 - lam_l) * lam_l, 0.05, 1.0)
            rho_g = (2.7 * p_avg * yg) / (max(z, 0.1) * t_r)
            rho_m = hl * rho_l + (1.0 - hl) * rho_g
            v_m = (q_l_cfs + q_g_cfs) / area_ft2
            f_moody = 0.022
            dp_hyd = (rho_m / 144.0) * tvd
            dp_fric = (f_moody * tvd * rho_m * (v_m ** 2)) / (2.0 * 32.174 * d_ft * 144.0)
            p_est = whp + dp_hyd + dp_fric
        pwf_out[idx] = p_est
    return pwf_out


# -----------------------------------------------------------------------------
# Cached data parsers & auto-population
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=5, ttl=3600)
def parse_prod_bytes(raw: bytes, filename: str) -> pd.DataFrame | None:
    bio = io.BytesIO(raw)
    df = read_csv_robust(raw) if filename.lower().endswith(".csv") else pd.read_excel(bio)
    df.dropna(how="all", inplace=True)
    df.dropna(how="all", axis=1, inplace=True)
    df.reset_index(drop=True, inplace=True)
    keywords = ["date", "oil", "rate", "qo", "time", "stb"]
    cols_low = [str(c).strip().lower() for c in df.columns]
    if not (any(k in c for c in cols_low for k in keywords) and not all(c.startswith("unnamed") for c in cols_low)):
        for i in range(min(15, len(df))):
            row_vals = [str(v).strip().lower() for v in df.iloc[i].values]
            if any(k in v for v in row_vals for k in keywords):
                df.columns = df.iloc[i]
                df = df.iloc[i + 1:].reset_index(drop=True)
                break
    df = df.loc[:, df.columns.notna()].copy()
    return deduplicate_columns(df)


@st.cache_data(show_spinner=False, max_entries=5, ttl=3600)
def parse_log_bytes(raw: bytes, filename: str) -> tuple[pd.DataFrame | None, str]:
    low = filename.lower()
    if low.endswith(".las"):
        if PETROLIB_AVAILABLE:
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".las", delete=False) as tmp:
                    tmp.write(raw)
                    tmp_path = tmp.name
                fr = getattr(petrolib, "file_reader", None)
                if fr is None:
                    try:
                        fr = importlib.import_module("petrolib.file_reader")
                    except Exception:
                        fr = None
                loader = getattr(fr, "load_las", None) if fr is not None else getattr(petrolib, "load_las", None)
                if callable(loader):
                    res = loader(tmp_path)
                    items = res if isinstance(res, tuple) else (res,)
                    for item in items:
                        if isinstance(item, pd.DataFrame) and not item.empty:
                            return deduplicate_columns(item.reset_index() if item.index.name else item), f"PetroLib v{PETROLIB_VER}"
                        if hasattr(item, "df") and callable(item.df):
                            return deduplicate_columns(item.df().reset_index()), f"PetroLib v{PETROLIB_VER}"
            except Exception:
                pass
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
        if LASIO_AVAILABLE:
            df = lasio.read(io.StringIO(raw.decode("utf-8", errors="replace"))).df().reset_index()
            return deduplicate_columns(df), "lasio"
        return None, ""
    if low.endswith(".csv"):
        return deduplicate_columns(read_csv_robust(raw)), "CSV"
    if low.endswith((".xls", ".xlsx")):
        return deduplicate_columns(pd.read_excel(io.BytesIO(raw))), "Excel"
    return None, ""


@st.cache_data(show_spinner=False)
def run_mc_simulation(area_t, thick_t, poro_t, sw_t, boi_t, n: int = 10000) -> np.ndarray:
    rng = np.random.default_rng(42)

    def tri(low, mode, high, div=1.0):
        return np.full(n, low / div) if low == high else rng.triangular(low / div, mode / div, high / div, n)

    return 7758.0 * tri(*area_t) * tri(*thick_t) * tri(*poro_t, 100.0) * (1.0 - tri(*sw_t, 100.0)) / tri(*boi_t)


def match_column(columns: list[str], exact: list[str], partial: list[str], fallback_first: bool = False, exclude: tuple = ()) -> str:
    """Pick a column: exact (case-insensitive) names first, then partial keywords.
    `exclude` tokens skip columns in the partial pass (prevents e.g. 'Water_Inj' being taken as water production)."""
    low_map = {str(c).strip().lower(): str(c) for c in columns}
    for p in exact:
        if p in low_map:
            return low_map[p]
    for c in columns:
        low = str(c).strip().lower()
        if any(x in low for x in exclude):
            continue
        if any(p in low for p in partial):
            return str(c)
    return str(columns[0]) if (fallback_first and columns) else "None"


def auto_populate_prod(df: pd.DataFrame) -> None:
    cols = [str(c) for c in df.columns]
    well_c = match_column(cols, ["well", "well_name", "well name", "uwi", "api"], ["well", "uwi"])
    date_c = match_column(cols, ["date", "time", "prod_date", "month"], ["date", "time", "month", "year"])
    hrs_c = match_column(cols, ["on-stream hrs", "hours", "hrs", "uptime"], ["hour", "hrs", "uptime"])
    oil_c = match_column(cols, ["oil_rate_stbd", "oil", "qo", "oil rate", "oil rate (stb/d)"], ["oil", "qo", "stb", "prod"],
                         exclude=("water", "wat", "gas", "inj", "date", "hour", "hrs"))
    wat_c = match_column(cols, ["water_rate_stbd", "water", "qw", "water rate"], ["water", "qw", "wat"], exclude=("inj",))
    gas_c = match_column(cols, ["gas_rate_mscfd", "gas", "qg", "gas rate"], ["gas", "qg", "mcf", "mscf"], exclude=("inj",))
    prs_c = match_column(cols, ["pressure", "pres", "bhp", "whp", "thp", "pr"], ["press", "bhp", "whp", "thp"], exclude=("inj",))
    inj_c = match_column(cols, ["water_inj", "wi", "inj", "injection"], ["inj"])

    st.session_state.update({
        "prod_well_col": well_c, "qc_date": date_c, "qc_hours": hrs_c, "qc_oil": oil_c,
        "qc_water": wat_c, "qc_gas": gas_c, "inj_col": inj_c,
        "dca_time": date_c if date_c != "None" else (cols[0] if cols else ""),
        "dca_rate": oil_c if oil_c != "None" else (cols[-1] if cols else ""),
        "dca_water": wat_c, "dca_press": prs_c,
        "ran_qc": False, "ran_dca": False, "ran_chan": False,
    })
    st.session_state.pop("dca_fit_start", None)
    st.session_state.pop("dca_fit_end", None)


def auto_populate_petro(df: pd.DataFrame) -> None:
    cols = [str(c) for c in df.columns]
    depth_c = match_column(cols, ["dept", "depth", "md", "tvd", "index"], ["dept", "depth", "md"], True)
    gr_c = match_column(cols, ["gr", "sgr", "cgr", "gapi", "gamma"], ["gr", "gamma"])
    rt_c = match_column(cols, ["rt", "ild", "lld", "rd", "rdep", "at90", "res"], ["rt", "lld", "ild", "rdep", "res", "deep"])
    rhob_c = match_column(cols, ["rhob", "rhoz", "zden", "den"], ["rhob", "rhoz", "zden", "den"])
    nphi_c = match_column(cols, ["nphi", "tnph", "npor", "cnl", "neu"], ["nphi", "tnph", "npor", "neu", "cnl"])
    dt_c = match_column(cols, ["dt", "dtc", "dtco", "ac", "sonic"], ["dt", "sonic", "ac"])

    tmp = df.copy()
    tmp.columns = cols
    tmp.replace([-999.25, -999, -9999], np.nan, inplace=True)
    d_vals = pd.to_numeric(tmp[depth_c], errors="coerce").dropna() if depth_c != "None" else pd.Series(dtype=float)
    has_rhob = rhob_c != "None" and pd.to_numeric(tmp[rhob_c], errors="coerce").notna().sum() > 5
    has_nphi = nphi_c != "None" and pd.to_numeric(tmp[nphi_c], errors="coerce").notna().sum() > 5
    has_dt = dt_c != "None" and pd.to_numeric(tmp[dt_c], errors="coerce").notna().sum() > 5

    por_m = "Neutron-Density (RMS)" if (has_rhob and has_nphi) else ("Density" if has_rhob else ("Sonic (Wyllie)" if has_dt else "Density"))
    rho_ma, dt_ma = 2.65, 55.5
    if has_rhob:
        rhob_s = pd.to_numeric(tmp[rhob_c], errors="coerce")
        med_r = float(rhob_s.median())
        if 2.67 <= med_r <= 2.82:
            rho_ma, dt_ma = 2.71, 47.5

    st.session_state.update({
        "p_depth": depth_c, "p_gr": gr_c, "p_rt": rt_c, "p_rhob": rhob_c, "p_nphi": nphi_c, "p_dt": dt_c,
        "p_vsh_m": "Larionov (Tertiary)", "p_por_m": por_m, "p_sw_m": "Archie",
        "p_rhoma": rho_ma, "p_rhofl": 1.00, "p_dtma": dt_ma, "p_rw": 0.050, "p_rsh": 5.0,
        "p_a": 1.0, "p_m": 2.0, "p_n": 2.0, "p_vsh_cut": 0.40, "p_por_cut": 0.10, "p_sw_cut": 0.50,
        "p_top": round(float(d_vals.min()), 2) if not d_vals.empty else 0.0,
        "p_base": round(float(d_vals.max()), 2) if not d_vals.empty else 100.0,
        "ran_petro_eval": False, "ran_petro_xplot": False,
    })
    st.session_state.pop("evaluated_zone", None)
    st.session_state.pop("evaluated_meta", None)


# Deferred state transitions before widgets instantiate
if st.session_state.pop("pending_prod_init", False) and st.session_state.production_df is not None:
    auto_populate_prod(st.session_state.production_df)

if st.session_state.pop("pending_clean_to_dca", False):
    payload = st.session_state.pop("clean_payload_df", None)
    cmode = st.session_state.pop("clean_payload_mode", "daily")
    if payload is not None:
        st.session_state.production_df = payload.copy()
        bn = st.session_state.production_name or "Production"
        if not bn.startswith("CLEAN_"):
            st.session_state.production_name = f"CLEAN_{bn}"
        auto_populate_prod(payload)
        synced = "monthly_rate" if cmode != "daily" else "daily"
        st.session_state["dca_mode_code"] = synced
        st.session_state["qc_mode_code"] = synced
        st.session_state["clean_sent_notice"] = True

if st.session_state.pop("pending_apply_pvt", False) and st.session_state.get("shared_pvt"):
    sp = st.session_state["shared_pvt"]
    st.session_state.update({
        "v_pr": sp["pr"], "v_pb": sp["pb"],
        "nd_pr": sp["pr"], "nd_pb": sp["pb"], "nd_api": sp["api"], "nd_yg": sp["yg"], "nd_glr": sp["rsi"],
        "j_bo": sp["bo"], "j_mu": sp["mu"], "d_bo": sp["bo"], "d_mu": sp["mu"], "d_pr": sp["pr"],
        "c_bo": sp["bo"], "c_mu": sp["mu"], "h_bo": sp["bo"], "h_mu": sp["mu"],
        "pvt_applied_notice": True,
    })

if st.session_state.pop("pending_apply_petro", False) and st.session_state.get("shared_petro"):
    pe = st.session_state["shared_petro"]
    st.session_state.update({
        "mc_thick_min": round(pe["net_pay"] * 0.85, 1), "mc_thick_mode": round(pe["net_pay"], 1), "mc_thick_max": round(pe["net_pay"] * 1.15, 1),
        "mc_poro_min": round(max(pe["phie_pct"] * 0.85, 1.0), 1), "mc_poro_mode": round(pe["phie_pct"], 1), "mc_poro_max": round(min(pe["phie_pct"] * 1.15, 45.0), 1),
        "mc_sw_min": round(max(pe["sw_pct"] * 0.85, 1.0), 1), "mc_sw_mode": round(pe["sw_pct"], 1), "mc_sw_max": round(min(pe["sw_pct"] * 1.15, 95.0), 1),
        "petro_applied_notice": True,
    })


# -----------------------------------------------------------------------------
# Sidebar navigation & project controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div class="sr-brand"><div class="sr-brand-logo">{logo_img(36)}</div>'
        f'<div><strong>SIRTE</strong><span>{L("Reservoir Atlas · V1.0", "أطلس سرت للمكامن · V1.0")}</span></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="settings-label">{L("WORKSPACES", "الوحدات الهندسية")}</div>', unsafe_allow_html=True)
    sync_choice("workspace", WS_CODES, 0)
    active_ws = st.radio(L("Navigation", "التنقل"), WS_CODES, format_func=fmt_ws, key="workspace", label_visibility="collapsed")

    st.markdown(f'<div class="settings-label">{L("PROJECT", "المشروع")}</div>', unsafe_allow_html=True)
    # Intentionally NO placeholder text here (empty fields — avoids any impression of real company data).
    field_name = st.text_input(L("Field name", "اسم الحقل"), key="proj_field")
    well_name = st.text_input(L("Well name", "اسم البئر"), key="proj_well")

    if st.session_state.get("shared_pvt") or st.session_state.get("shared_petro"):
        st.markdown(f'<div class="settings-label">{L("ACTIVE SYNC", "البيانات المتزامنة")}</div>', unsafe_allow_html=True)
        if st.session_state.get("shared_pvt"):
            sp = st.session_state["shared_pvt"]
            st.markdown(f'<div class="sync-pill">PVT: Pr={sp["pr"]:.0f} · Pb={sp["pb"]:.0f} · Bo={sp["bo"]:.3f}</div>', unsafe_allow_html=True)
        if st.session_state.get("shared_petro"):
            pe = st.session_state["shared_petro"]
            st.markdown(f'<div class="sync-pill">Pay: h={pe["net_pay"]:.1f} · φ={pe["phie_pct"]:.1f}% · Sw={pe["sw_pct"]:.1f}%</div>', unsafe_allow_html=True)

    st.markdown('<div class="settings-label">INTERFACE / الواجهة</div>', unsafe_allow_html=True)
    st.selectbox("Language / اللغة", ["English", "العربية"], key="language")
    st.radio("Theme / المظهر", ["Dark", "Light"], horizontal=True, key="theme")


# Hero banner
report_tag = " | ".join(filter(None, [
    f"{L('Field', 'حقل')}: {field_name}" if field_name else "",
    f"{L('Well', 'بئر')}: {well_name}" if well_name else "",
])) or L("Project Workspace", "مساحة عمل المشروع")

st.markdown(
    f'''<section class="sr-hero"><div class="sr-hero-main"><div class="sr-hero-logo">{logo_img(56)}</div>
    <div><div class="sr-eyebrow"><i></i>{L("Sirte Oil Company · Integrated Reservoir Engineering Suite", "شركة سرت لإنتاج وتصنيع النفط والغاز · منظومة هندسة المكامن المتكاملة")}</div>
    <h1>{L("Sirte Reservoir <span>Atlas V1.0</span>", "أطلس سرت <span>للمكامن V1.0</span>")}</h1>
    <p>{L("Unified surveillance, formation evaluation, fluid/rock simulation prep, well performance, and material-balance suite.", "منظومة موحّدة لمراقبة الإنتاج، وتقييم التكوينات، وتجهيز مدخلات المحاكاة، وأداء الآبار، والموازنة المادية.")}</p></div></div>
    <div class="sr-hero-footer"><div class="sr-stats">
    <div class="sr-stat"><strong>06</strong><span>{L("Workspaces", "وحدات هندسية")}</span></div>
    <div class="sr-stat"><strong>.INC</strong><span>{L("Simulation export", "تصدير المحاكاة")}</span></div>
    <div class="sr-stat"><strong>SYNC</strong><span>{L("Cross-module", "ربط تلقائي")}</span></div>
    <div class="sr-stat"><strong>AI</strong><span>{L("Diagnostics & ML", "تشخيص وتعلّم آلي")}</span></div>
    </div><div class="sr-project">{escape(report_tag)}</div></div></section>''',
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Production QC & Surveillance engines
# -----------------------------------------------------------------------------
def hampel_filter(series: pd.Series, window: int = 15, k: float = 4.0) -> pd.Series:
    min_p = max(3, min(5, window // 2))
    med = series.rolling(window, center=True, min_periods=min_p).median()
    mad = (series - med).abs().rolling(window, center=True, min_periods=min_p).median()
    floor = max(float(series.abs().median()) * 0.01, 1e-6)
    return (series - med).abs() > k * (1.4826 * mad.clip(lower=floor))


def perform_data_qc(df: pd.DataFrame, date_c: str, hrs_c: str, oil_c: str, wat_c: str, gas_c: str, mode: str = "daily", min_hrs: float = 2.0):
    work = df.copy()
    for c in [hrs_c, oil_c, wat_c, gas_c]:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work[date_c] = pd.to_datetime(work[date_c], errors="coerce")
    bad_dates = int(work[date_c].isna().sum())
    work = work.dropna(subset=[date_c]).copy()
    work[date_c] = fix_two_digit_years(work[date_c])
    work = work.sort_values(date_c).reset_index(drop=True)
    for c in [hrs_c, oil_c, wat_c, gas_c]:
        work[c] = work[c].fillna(0.0)

    work["is_dup"] = work.duplicated(subset=[date_c], keep="last")
    work["shut_in"] = ((work[hrs_c] == 0) | (work[oil_c] == 0)) if mode == "daily" else (work[oil_c] == 0)
    work["partial"] = (work[hrs_c] > 0) & (work[hrs_c] < min_hrs) if mode == "daily" else False
    work["over24"] = (work[hrs_c] > 24.0) if mode == "daily" else False
    work["neg"] = (work[[oil_c, wat_c, gas_c]] < 0).any(axis=1)

    # Vectorized issue report (replaces slow row-by-row iterrows loop)
    flag_defs = [("is_dup", "Duplicate date"), ("neg", "Negative volume"), ("shut_in", "Shut-in / zero oil"),
                 ("partial", f"Partial hrs < {min_hrs}"), ("over24", "Hours > 24")]
    flags = pd.DataFrame({label: work[col].astype(bool) for col, label in flag_defs})
    any_issue = flags.any(axis=1)
    if any_issue.any():
        issue_text = flags[any_issue].apply(lambda r: " | ".join(c for c in flags.columns if r[c]), axis=1)
        issues_df = pd.DataFrame({
            "Date": work.loc[any_issue, date_c].dt.strftime("%Y-%m-%d"),
            "Oil": work.loc[any_issue, oil_c], "Water": work.loc[any_issue, wat_c],
            "Gas": work.loc[any_issue, gas_c], "Hours": work.loc[any_issue, hrs_c],
            "Issue": issue_text,
        }).reset_index(drop=True)
    else:
        issues_df = pd.DataFrame()

    valid_mask = (~work["is_dup"]) & (~work["neg"]) & (work[oil_c] > 0)
    if mode == "daily":
        valid_mask &= work[hrs_c] >= min_hrs
    valid = work[valid_mask].copy().set_index(date_c, drop=False)
    audit = {
        "total": len(work), "bad_dates": bad_dates, "duplicates": int(work["is_dup"].sum()),
        "shut": int(work["shut_in"].sum()), "partial": int(work["partial"].sum()),
        "negative": int(work["neg"].sum()), "valid": len(valid),
    }
    return valid, audit, issues_df


def calc_surveillance(df: pd.DataFrame, date_c: str, hrs_c: str, oil_c: str, wat_c: str, gas_c: str, mode: str, action: str):
    p = df.copy()
    days_m = p[date_c].dt.days_in_month.astype(float)
    if mode == "monthly_vol":
        p["q_o"], p["q_w"], p["q_g"] = p[oil_c] / days_m, p[wat_c] / days_m, p[gas_c] / days_m
        p["Np"] = p[oil_c].cumsum()
        wh, rw = 7, 6
    elif mode == "monthly_rate":
        p["q_o"], p["q_w"], p["q_g"] = p[oil_c], p[wat_c], p[gas_c]
        p["Np"] = (p[oil_c] * days_m).cumsum()
        wh, rw = 7, 6
    else:
        h = p[hrs_c].clip(lower=1e-6, upper=24.0)
        p["q_o"], p["q_w"], p["q_g"] = p[oil_c] / h * 24.0, p[wat_c] / h * 24.0, p[gas_c] / h * 24.0
        p["Np"] = p[oil_c].cumsum()
        wh, rw = 15, 30

    tot_liq = (p["q_o"] + p["q_w"]).replace(0, np.nan)
    p["WC"] = (p["q_w"] / tot_liq).fillna(0.0)
    p["WOR"] = (p["q_w"] / p["q_o"].replace(0, np.nan)).fillna(0.0)
    p["GOR"] = (p["q_g"] / p["q_o"].replace(0, np.nan)).fillna(0.0)
    p["out_GOR"] = hampel_filter(p["GOR"], window=wh)
    p["out_WC"] = hampel_filter(p["WC"], window=wh)
    sm = p[["q_o", "q_w", "WC", "WOR", "GOR"]].rolling(rw, center=True, min_periods=3).median()

    cleaned = p.copy()
    if action == "remove":
        cleaned = cleaned[~(cleaned["out_GOR"] | cleaned["out_WC"])].copy()
    elif action == "replace":
        cleaned.loc[cleaned["out_GOR"], "GOR"] = sm["GOR"].fillna(p["GOR"].median()).loc[cleaned["out_GOR"]]
        cleaned.loc[cleaned["out_GOR"], "q_g"] = cleaned.loc[cleaned["out_GOR"], "q_o"] * cleaned.loc[cleaned["out_GOR"], "GOR"]
        cleaned.loc[cleaned["out_WC"], "WC"] = sm["WC"].fillna(p["WC"].median()).loc[cleaned["out_WC"]]
        wc_s = cleaned.loc[cleaned["out_WC"], "WC"].clip(0.0, 0.999)
        cleaned.loc[cleaned["out_WC"], "q_w"] = cleaned.loc[cleaned["out_WC"], "q_o"] * (wc_s / (1.0 - wc_s))
        cleaned["WOR"] = (cleaned["q_w"] / cleaned["q_o"].replace(0, np.nan)).fillna(0.0)
    sm_c = cleaned[["q_o", "q_w", "WC", "WOR", "GOR"]].rolling(rw, center=True, min_periods=3).median()
    return p, sm, cleaned, sm_c


def prod_uploader(key: str) -> None:
    sig_k = f"fsig_{key}"
    c1, c2 = st.columns([2, 1])
    with c1:
        f = st.file_uploader(L("Upload production file (OFM / CSV / Excel)", "تحميل ملف بيانات الإنتاج (OFM / CSV / Excel)"), type=["csv", "xlsx", "xls"], key=key)
        if f is not None:
            sig = f"{f.name}_{f.size}"
            if st.session_state.get(sig_k) != sig:
                try:
                    data = parse_prod_bytes(f.getvalue(), f.name)
                    if data is not None and not data.empty:
                        st.session_state.production_df = data
                        st.session_state.production_name = f.name
                        st.session_state[sig_k] = sig
                        st.session_state["pending_prod_init"] = True
                        st.rerun()
                except Exception as exc:
                    st.error(f"{L('Could not read file', 'تعذر قراءة الملف')}: {exc}")
        else:
            st.session_state[sig_k] = ""
    with c2:
        tpl = pd.DataFrame({
            "Well": ["A1", "A1"], "Date": ["2026-01-01", "2026-02-01"],
            "On-Stream Hrs": [24, 24], "Oil Rate (STB/D)": [1500, 1460],
            "Water Rate (STB/D)": [200, 230], "Gas Rate (Mscf/D)": [500, 490], "Water_Inj": [1800, 1800],
        })
        download_csv(L("Download template", "تنزيل قالب الإنتاج"), tpl, "Production_Template.csv", f"tpl_{key}")
        st.caption(L("Single-well or multi-well OFM exports supported", "يدعم ملفات البئر الواحد أو عدة آبار من OFM"))


# =============================================================================
# WORKSPACE 01 — PRODUCTION & SURVEILLANCE (OFM Scope)
# =============================================================================
if active_ws == "ws_prod":
    section_header(
        "01", L("Production & Surveillance", "الإنتاج ومراقبة أداء الآبار"),
        L("Data QC & cleaning, multi-well ranking, Chan water diagnostics, Arps calendar DCA, and waterflood VRR / Hall Plot.", "فحص وتنظيف بيانات الإنتاج، ترتيب الآبار، مخططات Chan لتشخيص المياه، منحنى التناقص بالتواريخ الحقيقية، ومراقبة الحقن (VRR وHall Plot)."),
        L("OFM-Style Surveillance Workspace", "نطاق مراقبة الإنتاج (OFM)"),
        L("Multi-Well & Diagnostics", "متعدد الآبار والتشخيص"),
    )
    if st.session_state.pop("clean_sent_notice", False):
        st.success(L("Clean dataset loaded! Open the 'Arps DCA' sub-tab to forecast.", "تم اعتماد البيانات النظيفة بنجاح! افتح التبويب الفرعي 'منحنى التناقص' للتوقع."))

    prod_uploader("ws1_upload")
    raw_df = st.session_state.production_df

    if raw_df is None or raw_df.empty:
        empty_state(L("Upload production data to unlock all 4 surveillance modules", "حمّل بيانات الإنتاج لتفعيل وحدات المراقبة الأربع"), L("Supports single-well or multi-well CSV/Excel files with automatic column detection.", "يدعم ملفات CSV/Excel لبئر واحد أو حقل كامل مع تعرّف تلقائي على الأعمدة."))
    else:
        all_cols = [str(c) for c in raw_df.columns]
        opt_cols = ["None"] + all_cols
        sync_choice("prod_well_col", opt_cols)

        # Multi-well filter bar
        w1, w2 = st.columns([1, 2])
        well_col = w1.selectbox(L("Well-name column (optional)", "عمود اسم البئر (اختياري)"), opt_cols, key="prod_well_col")
        active_df = raw_df.copy()
        active_df.columns = all_cols
        selected_well_lbl = well_name or L("All Data", "كل البيانات")

        if well_col != "None":
            wells = sorted(active_df[well_col].dropna().astype(str).unique().tolist())
            well_opts = [L("ALL WELLS (Field Roll-up)", "جميع الآبار (تجميع الحقل)")] + wells
            chosen_w = w2.selectbox(L("Active well / field filter", "تصفية البئر / الحقل"), well_opts, key="ws1_well_sel")
            if chosen_w != well_opts[0]:
                active_df = active_df[active_df[well_col].astype(str) == chosen_w].copy()
                selected_well_lbl = chosen_w
            else:
                selected_well_lbl = f"{field_name or 'Field'} ({len(wells)} wells)"
        else:
            w2.caption(f"{L('Active file', 'الملف النشط')}: **{st.session_state.production_name}** · {len(active_df):,} {L('rows', 'صف')}")

        t_qc, t_chan, t_dca, t_vrr = st.tabs([
            L("Data QC & Cleaner", "ضبط الجودة والتنظيف"),
            L("Multi-Well & Chan Diagnostics", "الآبار وتشخيص Chan للمياه"),
            L("Arps DCA & Reserves", "منحنى التناقص والاحتياطي"),
            L("Injection VRR & Hall Plot", "مراقبة الحقن VRR وHall"),
        ])

        # --- Sub-tab 1.1: Data QC & Cleaner ---
        with t_qc:
            for k in ["qc_date", "qc_hours", "qc_oil", "qc_water", "qc_gas"]:
                sync_choice(k, opt_cols)
            sync_choice("qc_mode_code", PROD_MODES, 0)
            sync_choice("qc_out_code", OUTLIER_MODES, 0)

            c1, c2, c3 = st.columns(3)
            date_c = c1.selectbox(L("Production date", "تاريخ الإنتاج"), opt_cols, key="qc_date")
            oil_c = c2.selectbox(L("Oil column", "عمود الزيت"), opt_cols, key="qc_oil")
            q_mode = c3.selectbox(L("Data format / unit", "صيغة ووحدة البيانات"), PROD_MODES, format_func=fmt_prod_mode, key="qc_mode_code")
            c4, c5, c6 = st.columns(3)
            wat_c = c4.selectbox(L("Water column (optional)", "عمود الماء (اختياري)"), opt_cols, key="qc_water")
            gas_c = c5.selectbox(L("Gas column (optional)", "عمود الغاز (اختياري)"), opt_cols, key="qc_gas")
            hrs_c = c6.selectbox(L("On-stream hours (daily only)", "ساعات التشغيل (لليومي)"), opt_cols, key="qc_hours")
            out_act = st.radio(L("Outlier action (GOR / WC)", "إجراء القيم الشاذة (GOR / WC)"), OUTLIER_MODES, format_func=fmt_outlier, horizontal=True, key="qc_out_code")

            if run_module("qc", L("Run QC audit & clean data", "تشغيل فحص الجودة وتنظيف البيانات")):
                if date_c == "None" or oil_c == "None":
                    st.error(L("Map production date and oil column.", "اربط عمود التاريخ وعمود الزيت."))
                else:
                    work = active_df.copy()
                    if well_col != "None" and st.session_state.get("ws1_well_sel", "").startswith(("ALL", "جميع")):
                        work[date_c] = pd.to_datetime(work[date_c], errors="coerce")
                        agg_cols = [c for c in [oil_c, wat_c, gas_c] if c != "None"]
                        for ac in agg_cols:
                            work[ac] = pd.to_numeric(work[ac], errors="coerce").fillna(0.0)
                        work = work.dropna(subset=[date_c]).groupby(date_c, as_index=False)[agg_cols].sum()
                        hrs_use = "__hrs"
                        work[hrs_use] = 24.0
                    else:
                        hrs_use = "__hrs" if hrs_c == "None" else hrs_c
                        if hrs_use == "__hrs":
                            work[hrs_use] = 24.0

                    wat_use = "__wat" if wat_c == "None" else wat_c
                    gas_use = "__gas" if gas_c == "None" else gas_c
                    if wat_use == "__wat": work[wat_use] = 0.0
                    if gas_use == "__gas": work[gas_use] = 0.0

                    valid, audit, issues_df = perform_data_qc(work, date_c, hrs_use, oil_c, wat_use, gas_use, mode=q_mode)
                    if valid.empty:
                        st.error(L("No valid producing records remain after QC.", "لا توجد سجلات إنتاج صالحة بعد الفحص."))
                    else:
                        p, sm, cleaned, sm_c = calc_surveillance(valid, date_c, hrs_use, oil_c, wat_use, gas_use, q_mode, out_act)
                        n_out = int((p["out_GOR"] | p["out_WC"]).sum())
                        show_metrics([
                            (L("Total records", "إجمالي السجلات"), f"{audit['total']:,}", "", COLORS["violet"]),
                            (L("Duplicates / Negative", "مكرر / سالب"), f"{audit['duplicates'] + audit['negative']:,}", "", COLORS["rose"]),
                            (L("Shut-in / Screened", "إغلاق / مستبعد"), f"{audit['shut'] + audit['partial']:,}", "", COLORS["amber"]),
                            (L("GOR / WC outliers", "قيم شاذة"), f"{n_out:,}", "", COLORS["teal"]),
                            (L("Clean valid rows", "السجلات النظيفة"), f"{len(cleaned):,}", "", COLORS["green"]),
                        ])
                        record_summary("01 · Production QC", {
                            "Target": selected_well_lbl,
                            "Clean Records": f"{len(cleaned):,} / {audit['total']:,}",
                            "Latest Oil Rate": f"{cleaned['q_o'].iloc[-1]:,.1f} STB/D",
                            "Latest Water Cut": f"{cleaned['WC'].iloc[-1]*100:.1f}%",
                            "Cumulative Oil Np": f"{cleaned['Np'].iloc[-1]/1e6:.2f} MMSTB",
                        })

                        tlbl = L("6-mo median", "وسيط 6 أشهر") if q_mode != "daily" else L("30-d median", "وسيط 30 يوماً")
                        pdf, psm = (p, sm) if out_act == "flag" else (cleaned, sm_c)
                        fig = make_subplots(
                            rows=2, cols=2, vertical_spacing=.16, horizontal_spacing=.11,
                            subplot_titles=(L("Oil rate (STB/D)", "معدل الزيت (STB/D)"), L("Water cut (%)", "القطع المائي (%)"),
                                            L("GOR (Gas unit / STB)", "نسبة الغاز للزيت GOR (وحدة الغاز/STB)"), L("Cumulative oil Np (STB)", "التراكمي Np (STB)")),
                        )
                        fig.add_trace(go.Scatter(x=pdf.index, y=pdf["q_o"], mode="markers", name="qo", marker=dict(color="#8494aa", size=4, opacity=.45)), 1, 1)
                        fig.add_trace(go.Scatter(x=psm.index, y=psm["q_o"], mode="lines", name=tlbl, line=dict(color=COLORS["green"], width=2.4)), 1, 1)
                        fig.update_yaxes(type="log", title_text="STB/D", automargin=True, row=1, col=1)

                        fig.add_trace(go.Scatter(x=pdf.index, y=pdf["WC"] * 100, mode="markers", name="WC", marker=dict(color="#8494aa", size=4, opacity=.42)), 1, 2)
                        fig.add_trace(go.Scatter(x=psm.index, y=psm["WC"] * 100, mode="lines", name="WC trend", line=dict(color=COLORS["blue"], width=2.4)), 1, 2)
                        fig.update_yaxes(range=[0, 105], title_text="%", automargin=True, row=1, col=2)

                        fig.add_trace(go.Scatter(x=pdf.index, y=pdf["GOR"], mode="markers", name="GOR", marker=dict(color="#8494aa", size=4, opacity=.45)), 2, 1)
                        fig.add_trace(go.Scatter(x=psm.index, y=psm["GOR"], mode="lines", name="GOR trend", line=dict(color=COLORS["amber"], width=2.4)), 2, 1)
                        fig.update_yaxes(title_text=L("Gas unit / STB", "وحدة الغاز/STB"), automargin=True, row=2, col=1)
                        if out_act == "flag":
                            outs = p[p["out_GOR"]]
                            fig.add_trace(go.Scatter(x=outs.index, y=outs["GOR"], mode="markers", name="Outliers", marker=dict(color=COLORS["rose"], symbol="x", size=6)), 2, 1)

                        fig.add_trace(go.Scatter(x=pdf.index, y=pdf["Np"], mode="lines", name="Np", line=dict(color=COLORS["blue"], width=2.2), fill="tozeroy"), 2, 2)
                        fig.update_yaxes(title_text="STB", automargin=True, row=2, col=2)
                        fig.update_xaxes(automargin=True)
                        fig.update_layout(height=680, hovermode="x unified")
                        plotly_chart(fig)

                        with st.expander(L(f"Detailed error report ({len(issues_df)} rows)", f"تقرير الأخطاء المفصّل ({len(issues_df)} صف)")):
                            if issues_df.empty and n_out == 0:
                                st.success(L("No structural errors found.", "لا توجد أخطاء هيكلية في البيانات."))
                            elif not issues_df.empty:
                                st.dataframe(issues_df, width="stretch", height=220, hide_index=True)

                        clean_exp = pd.DataFrame({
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
                            download_csv(L("Download CLEAN data (CSV)", "تنزيل البيانات النظيفة (CSV)"), clean_exp, f"Clean_{selected_well_lbl}.csv", "qc_dl")
                        with b2:
                            if st.button(L("Use clean data in Arps DCA", "اعتماد البيانات النظيفة في DCA"), key="qc_to_dca", width="stretch"):
                                st.session_state["clean_payload_df"] = clean_exp.copy()
                                st.session_state["clean_payload_mode"] = q_mode
                                st.session_state["pending_clean_to_dca"] = True
                                st.rerun()

        # --- Sub-tab 1.2: Multi-Well Ranking & Chan Water Diagnostics (SPE 30775) ---
        with t_chan:
            subsection(L("Chan Diagnostic Plot (Log-Log WOR & WOR' vs. Time)", "مخطط Chan التشخيصي لمصادر المياه (Log-Log WOR و WOR')"))
            st.caption(L("Distinguishes rapid channeling (steep positive WOR' slope > +0.8) from bottom-water coning (flat/negative WOR' derivative) and normal displacement. Works best with daily data; monthly data gives a noisy derivative.", "يميز بين القنوات السريعة Channeling (ميل موجب حاد لـ WOR' أكبر من +0.8) والتكون المخروطي للماء Coning (مشتقة مسطحة أو سالبة) والإزاحة الطبيعية. الأفضل استخدام بيانات يومية؛ البيانات الشهرية تعطي مشتقة ضوضائية."))
            if run_module("chan", L("Run Chan water diagnostics & well ranking", "تشغيل تشخيص Chan وترتيب الآبار")):
                d_c, o_c, w_c = st.session_state.get("qc_date", "None"), st.session_state.get("qc_oil", "None"), st.session_state.get("qc_water", "None")
                if "None" in [d_c, o_c, w_c]:
                    st.warning(L("Map Date, Oil, and Water columns in 'Data QC & Cleaner' first.", "اربط أعمدة التاريخ والزيت والماء في التبويب الأول أولاً."))
                else:
                    if well_col != "None":
                        subsection(L("Multi-Well Performance Ranking", "جدول ترتيب أداء الآبار"))
                        rw_df = raw_df.copy()
                        rw_df.columns = all_cols
                        rw_df[d_c] = pd.to_datetime(rw_df[d_c], errors="coerce")
                        rw_df[o_c] = pd.to_numeric(rw_df[o_c], errors="coerce").fillna(0.0)
                        rw_df[w_c] = pd.to_numeric(rw_df[w_c], errors="coerce").fillna(0.0)
                        rw_df = rw_df.dropna(subset=[d_c]).sort_values(d_c)
                        rank_rows = []
                        for wn, grp in rw_df.groupby(well_col):
                            last = grp.iloc[-1]
                            wc_last = (last[w_c] / (last[o_c] + last[w_c]) * 100.0) if (last[o_c] + last[w_c]) > 0 else 0.0
                            rank_rows.append({
                                "Well": str(wn), "Records": len(grp),
                                "Latest Oil": round(float(last[o_c]), 1),
                                "Latest Water": round(float(last[w_c]), 1),
                                "Latest WC (%)": round(float(wc_last), 1),
                                "Total Oil Sum": round(float(grp[o_c].sum()), 1),
                            })
                        st.dataframe(pd.DataFrame(rank_rows).sort_values("Latest Oil", ascending=False), width="stretch", hide_index=True)

                    ch = active_df.copy()
                    ch[d_c] = fix_two_digit_years(pd.to_datetime(ch[d_c], errors="coerce"))
                    ch[o_c] = pd.to_numeric(ch[o_c], errors="coerce")
                    ch[w_c] = pd.to_numeric(ch[w_c], errors="coerce")
                    ch = ch.dropna(subset=[d_c, o_c, w_c]).sort_values(d_c)
                    ch = ch.groupby(d_c, as_index=False)[[o_c, w_c]].sum()
                    ch = ch[(ch[o_c] > 0) & (ch[w_c] > 0)].copy()
                    if len(ch) < 6:
                        st.warning(L("Need at least 6 records with both positive oil and water for Chan diagnostics.", "يلزم توفر 6 سجلات على الأقل بزيت وماء موجبين لتشخيص Chan."))
                    else:
                        t_days = (ch[d_c] - ch[d_c].iloc[0]).dt.total_seconds().values / 86400.0 + 1.0
                        wor = (ch[w_c] / ch[o_c]).values
                        win = min(5, max(3, len(wor) // 8))
                        wor_sm = pd.Series(wor).rolling(win, center=True, min_periods=1).median().values
                        dwor_dt = np.gradient(wor_sm, t_days)
                        pos_d = dwor_dt > 1e-9

                        diag_txt = L("Normal displacement / transitional", "إزاحة طبيعية / مرحلة انتقالية")
                        if pos_d.sum() >= 4:
                            lt_t = np.log10(t_days[pos_d][-min(10, int(pos_d.sum())):])
                            lt_d = np.log10(dwor_dt[pos_d][-min(10, int(pos_d.sum())):])
                            if len(np.unique(lt_t)) >= 2:
                                sl = float(np.polyfit(lt_t, lt_d, 1)[0])
                                if sl > 0.8:
                                    diag_txt = L(f"Rapid Channeling / High-Perm Streak (WOR' slope ≈ +{sl:.2f})", f"قنوات مائية سريعة / طبقة عالية النفاذية (ميل WOR' ≈ +{sl:.2f})")
                                elif sl < -0.2:
                                    diag_txt = L(f"Bottom-Water Coning Signature (WOR' slope ≈ {sl:.2f})", f"بصمة تكوّن مخروطي للماء Coning (ميل WOR' ≈ {sl:.2f})")
                        elif (dwor_dt[-min(6, len(dwor_dt)):] <= 0).all():
                            diag_txt = L("Stabilized / Coning Signature (non-rising WOR')", "بصمة استقرار أو Coning (مشتقة WOR' غير متصاعدة)")

                        show_metrics([
                            (L("Latest WOR", "أحدث نسبة WOR"), f"{wor[-1]:.2f}", "STB/STB", COLORS["blue"]),
                            (L("Diagnostic indicator", "المؤشر التشخيصي"), diag_txt, "", COLORS["amber"]),
                        ])
                        fig_ch = go.Figure()
                        fig_ch.add_trace(go.Scatter(x=t_days, y=wor_sm, mode="lines+markers", name="WOR", line=dict(color=COLORS["blue"], width=2.5), marker=dict(size=4)))
                        if pos_d.any():
                            fig_ch.add_trace(go.Scatter(x=t_days[pos_d], y=dwor_dt[pos_d], mode="lines+markers", name="WOR' = d(WOR)/dt (+)", line=dict(color=COLORS["rose"], width=2.2, dash="dot"), marker=dict(size=4)))
                        fig_ch.update_xaxes(type="log", title_text=L("Time since water onset (days)", "الزمن منذ ظهور الماء (أيام)"), automargin=True)
                        fig_ch.update_yaxes(type="log", title_text="WOR & WOR' (1/day)", automargin=True)
                        fig_ch.update_layout(title=f"Chan Diagnostic Plot — {selected_well_lbl}")
                        plotly_chart(fig_ch, 460)

        # --- Sub-tab 1.3: Arps DCA & Reserves ---
        with t_dca:
            sync_choice("dca_time", all_cols, 0)
            sync_choice("dca_rate", all_cols, len(all_cols) - 1)
            sync_choice("dca_water", opt_cols, 0)
            sync_choice("dca_press", opt_cols, 0)
            sync_choice("dca_mode_code", PROD_MODES, 0)
            sync_choice("dca_scale_code", SCALE_MODES, 0)

            c1, c2, c3 = st.columns(3)
            time_c = c1.selectbox(L("Date column", "عمود التاريخ"), all_cols, key="dca_time")
            rate_c = c2.selectbox(L("Oil column", "عمود الزيت"), all_cols, key="dca_rate")
            d_mode = c3.selectbox(L("Oil data format / unit", "صيغة ووحدة بيانات الزيت"), PROD_MODES, format_func=fmt_prod_mode, key="dca_mode_code")
            c4, c5, c6 = st.columns(3)
            w_dca = c4.selectbox(L("Water column (optional)", "عمود الماء (اختياري)"), opt_cols, key="dca_water")
            p_dca = c5.selectbox(L("Pressure column (optional)", "عمود الضغط (اختياري)"), opt_cols, key="dca_press")
            arps_m = c6.selectbox(L("Decline model", "نموذج التناقص"), ["Auto Hyperbolic (0 ≤ b ≤ 1)", "Exponential (b = 0)", "Harmonic (b = 1)"], key="dca_model")

            wd = active_df.copy()
            p_dt = pd.to_datetime(wd[time_c], errors="coerce")
            if p_dt.notna().sum() < 4:
                st.error(L("Selected date column does not contain valid dates.", "عمود التاريخ لا يحتوي على تواريخ صالحة."))
            else:
                wd["__dt"] = fix_two_digit_years(p_dt)
                wd["__oil"] = pd.to_numeric(wd[rate_c], errors="coerce")
                vd = wd.dropna(subset=["__dt", "__oil"])
                vd = vd[vd["__oil"] > 0].sort_values("__dt")
                if well_col != "None" and st.session_state.get("ws1_well_sel", "").startswith(("ALL", "جميع")):
                    agg_m = {"__oil": "sum"}
                    if w_dca != "None":
                        vd["__wtmp"] = pd.to_numeric(vd[w_dca], errors="coerce").fillna(0.0)
                        agg_m["__wtmp"] = "sum"
                    if p_dca != "None":
                        vd["__ptmp"] = pd.to_numeric(vd[p_dca], errors="coerce")
                        agg_m["__ptmp"] = "mean"
                    vd = vd.groupby("__dt", as_index=False).agg(agg_m)
                    if w_dca != "None": vd[w_dca] = vd["__wtmp"]
                    if p_dca != "None": vd[p_dca] = vd["__ptmp"]
                else:
                    dups = int(vd.duplicated(subset=["__dt"]).sum())
                    if dups > 0:
                        st.warning(L(f"Removed {dups} duplicate date(s) (kept latest) to avoid double-counting Np.", f"تمت إزالة {dups} تاريخ مكرر لمنع مضاعفة Np."))
                        vd = vd.drop_duplicates(subset=["__dt"], keep="last")

                if len(vd) < 4:
                    st.warning(L("Need at least 4 positive oil records.", "يلزم 4 سجلات زيت موجبة على الأقل."))
                else:
                    min_d, max_d = vd["__dt"].min().date(), vd["__dt"].max().date()
                    if st.session_state.get("dca_fit_start") is None or not (min_d <= st.session_state["dca_fit_start"] <= max_d):
                        st.session_state["dca_fit_start"] = min_d
                    if st.session_state.get("dca_fit_end") is None or not (min_d <= st.session_state["dca_fit_end"] <= max_d):
                        st.session_state["dca_fit_end"] = max_d

                    f1, f2, f3, f4 = st.columns(4)
                    f_start = f1.date_input(L("Fit start date", "بداية فترة التطابق"), min_value=min_d, max_value=max_d, key="dca_fit_start")
                    f_end = f2.date_input(L("Fit end date", "نهاية فترة التطابق"), min_value=min_d, max_value=max_d, key="dca_fit_end")
                    econ_lim = f3.number_input(L("Economic oil limit (STB/D)", "الحد الاقتصادي للزيت (STB/D)"), value=None, min_value=0.01, placeholder="100", key="dca_econ")
                    max_yrs = f4.number_input(L("Max horizon (years)", "أقصى مدة توقع (سنوات)"), value=None, min_value=1, max_value=100, step=5, placeholder="30", key="dca_yrs")

                    g1, g2, g3 = st.columns([1, 1, 1])
                    wc_lim = g1.number_input(L("Max water cut (%) — optional", "أقصى قطع مائي (%) — اختياري"), value=None, min_value=1.0, max_value=99.9, placeholder="95.0", key="dca_wclim")
                    sc_code = g2.selectbox(L("Rate-axis scale", "مقياس محور المعدل"), SCALE_MODES, format_func=fmt_scale, key="dca_scale_code")
                    anchor_wc = g3.checkbox(L("Anchor WC forecast to latest history", "ربط بداية توقع WC بآخر التاريخ الفعلي"), value=True, key="dca_anchor_wc")

                    if run_module("dca", L("Run history matching & forecast", "تشغيل المطابقة والتوقع")):
                        if check_required({L("Economic limit", "الحد الاقتصادي"): econ_lim, L("Max horizon", "أقصى مدة"): max_yrs}):
                            if f_end <= f_start:
                                st.error(L("Fit end date must be after start date.", "تاريخ النهاية يجب أن يكون بعد البداية."))
                            else:
                                hist = vd.copy()
                                dm = hist["__dt"].dt.days_in_month.astype(float)
                                if d_mode == "monthly_vol":
                                    hist["__qo"], hist["__vo"] = hist["__oil"] / dm, hist["__oil"]
                                elif d_mode == "monthly_rate":
                                    hist["__qo"], hist["__vo"] = hist["__oil"], hist["__oil"] * dm
                                else:
                                    hist["__qo"], hist["__vo"] = hist["__oil"], hist["__oil"]
                                hist["__np"] = hist["__vo"].cumsum()

                                if w_dca != "None":
                                    wr = pd.to_numeric(hist[w_dca], errors="coerce").fillna(0.0).clip(lower=0.0)
                                    hist["__qw"] = (wr / dm) if d_mode == "monthly_vol" else wr
                                    hist["__wc"] = np.where((hist["__qo"] + hist["__qw"]) > 0, hist["__qw"] / (hist["__qo"] + hist["__qw"]) * 100.0, 0.0)
                                    hist["__wor"] = np.where(hist["__qo"] > 0, hist["__qw"] / hist["__qo"], 0.0)
                                if p_dca != "None":
                                    hist["__p"] = pd.to_numeric(hist[p_dca], errors="coerce")

                                fdf = hist[(hist["__dt"].dt.date >= f_start) & (hist["__dt"].dt.date <= f_end)].copy()
                                if len(fdf) < 4:
                                    st.error(L("Fit window needs at least 4 positive records.", "نافذة التطابق تحتاج 4 نقاط موجبة على الأقل."))
                                else:
                                    t0 = fdf["__dt"].iloc[0]
                                    tf_m = ((fdf["__dt"] - t0).dt.total_seconds() / (86400.0 * 30.4375)).values
                                    qf = fdf["__qo"].values
                                    last_dt = hist["__dt"].iloc[-1]
                                    t_last = float((last_dt - t0).total_seconds() / (86400.0 * 30.4375))
                                    np_h = float(hist["__np"].iloc[-1])
                                    try:
                                        qi0 = float(qf[0])
                                        q_lo = max(min(qi0 * 0.1, float(np.min(qf)) * 0.5), 1e-6)
                                        q_hi = max(float(np.max(qf)) * 2.0, qi0 * 3.0, q_lo * 10.0)
                                        if arps_m == "Exponential (b = 0)":
                                            popt, _ = curve_fit(lambda t, qi, di: arps_equation(t, qi, 0.0, di), tf_m, qf, p0=[qi0, 0.01], bounds=([q_lo, 1e-5], [q_hi, 1.0]), maxfev=25000)
                                            qi_o, b_o, di_o = popt[0], 0.0, popt[1]
                                        elif arps_m == "Harmonic (b = 1)":
                                            popt, _ = curve_fit(lambda t, qi, di: arps_equation(t, qi, 1.0, di), tf_m, qf, p0=[qi0, 0.01], bounds=([q_lo, 1e-5], [q_hi, 1.0]), maxfev=25000)
                                            qi_o, b_o, di_o = popt[0], 1.0, popt[1]
                                        else:
                                            popt, _ = curve_fit(arps_equation, tf_m, qf, p0=[qi0, 0.3, 0.01], bounds=([q_lo, 0.0, 1e-5], [q_hi, 1.0, 1.0]), maxfev=25000)
                                            qi_o, b_o, di_o = popt

                                        deff = (1.0 - np.exp(-12.0 * di_o)) * 100.0 if b_o < 1e-4 else (1.0 - (1.0 + 12.0 * b_o * di_o) ** (-1.0 / b_o)) * 100.0
                                        fut_m = np.arange(0, int(max_yrs * 12) + 1, 1.0)
                                        q_fut = arps_equation(t_last + fut_m, qi_o, b_o, di_o)
                                        f_dates = [last_dt + pd.Timedelta(days=float(m * 30.4375)) for m in fut_m]
                                        cum_r = np.zeros_like(q_fut)
                                        for i in range(1, len(q_fut)):
                                            cum_r[i] = cum_r[i - 1] + 0.5 * (q_fut[i - 1] + q_fut[i]) * 30.4375
                                        np_fut = np_h + cum_r

                                        wc_fut = qw_fut = None
                                        wor_ok = False
                                        if w_dca != "None":
                                            wf = fdf[fdf["__wor"] > 1e-4]
                                            hist_pos_w = hist[hist["__wor"] > 1e-4]
                                            if len(wf) >= 3 and wf["__np"].nunique() >= 2:
                                                lnw = np.log(wf["__wor"].values)
                                                sw_sl, sw_in = np.polyfit(wf["__np"].values, lnw, 1)
                                                sw_sl = max(float(sw_sl), 0.0)
                                                if anchor_wc and len(hist_pos_w) >= 1:
                                                    recent_lnw = float(np.median(np.log(hist_pos_w["__wor"].values[-min(6, len(hist_pos_w)):])))
                                                    ln_wor_fut = recent_lnw + sw_sl * (np_fut - np_h)
                                                else:
                                                    if sw_sl == 0.0:
                                                        sw_in = float(np.median(lnw[-min(6, len(lnw)):]))
                                                    ln_wor_fut = sw_sl * np_fut + sw_in
                                                wor_f = np.exp(np.clip(ln_wor_fut, -10.0, 8.0))
                                                wc_fut = (wor_f / (1.0 + wor_f)) * 100.0
                                                qw_fut = q_fut * wor_f
                                                wor_ok = True

                                        s_idx, s_rsn = len(fut_m) - 1, L("Max horizon", "أقصى مدة")
                                        for i in range(len(fut_m)):
                                            if q_fut[i] <= econ_lim:
                                                s_idx, s_rsn = i, L("Oil economic limit", "الحد الاقتصادي للزيت")
                                                break
                                            if wor_ok and wc_lim is not None and wc_fut[i] >= wc_lim:
                                                s_idx, s_rsn = i, L(f"WC ≥ {wc_lim:.1f}%", f"القطع المائي ≥ {wc_lim:.1f}%")
                                                break

                                        rem_stb, eur_stb = float(cum_r[s_idx]), np_h + float(cum_r[s_idx])
                                        ab_dt = f_dates[s_idx]
                                        ab_iso = ab_dt.strftime("%Y-%m-%d")

                                        show_metrics([
                                            (L("Deff / b", "التناقص / b"), f"{deff:.1f}% / {b_o:.2f}", "", COLORS["amber"]),
                                            (L("Cum Np", "التراكمي Np"), f"{np_h / 1e6:,.2f}", "MMSTB", COLORS["violet"]),
                                            (L("Remaining", "المتبقي"), f"{rem_stb / 1e6:,.2f}", "MMSTB", COLORS["green"]),
                                            (L("Total EUR", "الكلي EUR"), f"{eur_stb / 1e6:,.2f}", "MMSTB", COLORS["blue"]),
                                            (L("Abandonment", "الإغلاق"), ab_dt.strftime("%Y-%m"), f"({fut_m[s_idx]/12:.1f} yr)", COLORS["rose"]),
                                        ])
                                        record_summary("01 · Arps DCA Forecast", {
                                            "Target": selected_well_lbl, "Annual Deff / b": f"{deff:.1f}% / {b_o:.2f}",
                                            "Remaining Reserves": f"{rem_stb/1e6:.2f} MMSTB", "Total EUR": f"{eur_stb/1e6:.2f} MMSTB",
                                            "Abandonment Date": f"{ab_dt.strftime('%Y-%m')} ({s_rsn})",
                                        })

                                        fig = go.Figure()
                                        fig.add_trace(go.Scatter(x=hist["__dt"], y=hist["__qo"], mode="markers", name=L("History", "التاريخ"), marker=dict(color="#8494aa", size=5, opacity=.45)))
                                        fig.add_trace(go.Scatter(x=fdf["__dt"], y=fdf["__qo"], mode="markers", name=L("Fit window", "نافذة التطابق"), marker=dict(color=COLORS["green"], size=6)))
                                        fig.add_trace(go.Scatter(x=fdf["__dt"], y=arps_equation(tf_m, qi_o, b_o, di_o), mode="lines", name="Arps", line=dict(color=COLORS["amber"], width=2.4, dash="dash")))
                                        fig.add_trace(go.Scatter(x=f_dates[:s_idx + 1], y=q_fut[:s_idx + 1], mode="lines", name=L("Forecast", "التوقع"), line=dict(color=COLORS["blue"], width=3)))
                                        fig.add_trace(go.Scatter(
                                            x=[hist["__dt"].iloc[0], ab_dt], y=[econ_lim, econ_lim], mode="lines",
                                            name=f"{L('Economic limit', 'الحد الاقتصادي')} ({econ_lim:,.0f})",
                                            line=dict(color=COLORS["rose"], dash="dot", width=2),
                                        ))
                                        fig.add_shape(type="line", x0=ab_iso, x1=ab_iso, y0=0, y1=1, yref="paper", line=dict(color=COLORS["rose"], dash="dash", width=1.5))

                                        y_max_val = max(float(hist["__qo"].max()), float(np.max(q_fut[:s_idx + 1])), float(econ_lim)) * 1.35
                                        y_min_val = max(min(float(hist["__qo"].quantile(0.02)), float(econ_lim)) * 0.5, 1e-2)
                                        if y_max_val <= y_min_val:
                                            y_max_val = y_min_val * 10.0

                                        if sc_code == "log":
                                            fig.update_yaxes(type="log", title_text="Oil Rate (STB/D)", range=[np.log10(y_min_val), np.log10(y_max_val)], automargin=True)
                                        else:
                                            fig.update_yaxes(type="linear", title_text="Oil Rate (STB/D)", range=[0, y_max_val], automargin=True)
                                        fig.update_xaxes(title_text=L("Calendar Date", "التاريخ"), automargin=True)
                                        fig.update_layout(title=L("History Match & Calendar-Date Production Forecast", "مطابقة التاريخ وتوقع الإنتاج بالتواريخ الحقيقية"))
                                        plotly_chart(fig, 470)

                                        if wor_ok:
                                            fig_w = go.Figure()
                                            fig_w.add_trace(go.Scatter(x=hist["__dt"], y=hist["__wc"], mode="markers", name=L("Historical WC (%)", "القطع المائي التاريخي (%)"), marker=dict(color="#8494aa", size=4, opacity=0.55)))
                                            fig_w.add_trace(go.Scatter(x=f_dates[:s_idx + 1], y=wc_fut[:s_idx + 1], mode="lines", name=L("Forecast WC (%)", "توقع القطع المائي (%)"), line=dict(color=COLORS["amber"], width=2.8)))
                                            if wc_lim is not None:
                                                fig_w.add_trace(go.Scatter(
                                                    x=[hist["__dt"].iloc[0], ab_dt], y=[wc_lim, wc_lim], mode="lines",
                                                    name=f"Max WC ({wc_lim:.0f}%)", line=dict(color=COLORS["rose"], dash="dot", width=2),
                                                ))
                                            fig_w.update_xaxes(title_text=L("Calendar Date", "التاريخ"), automargin=True)
                                            fig_w.update_yaxes(range=[0, 105], title_text=L("Water Cut (%)", "القطع المائي (%)"), automargin=True)
                                            fig_w.update_layout(title=L("Water-Cut Projection (Anchored ln WOR vs. Np)", "توقع القطع المائي (ln WOR مقابل Np)"))
                                            plotly_chart(fig_w, 350)

                                        exp_d = {"Date": [d.strftime("%Y-%m-%d") for d in f_dates[:s_idx + 1]], "Forecast_Oil_STBD": np.round(q_fut[:s_idx + 1], 2), "Remaining_Cum_STB": np.round(cum_r[:s_idx + 1], 1), "Total_Cum_STB": np.round(np_fut[:s_idx + 1], 1)}
                                        if wor_ok:
                                            exp_d["Forecast_Water_STBD"] = np.round(qw_fut[:s_idx + 1], 2)
                                            exp_d["Forecast_WC_pct"] = np.round(wc_fut[:s_idx + 1], 2)
                                        download_csv(L("Export DCA forecast (CSV)", "تصدير توقع DCA (CSV)"), pd.DataFrame(exp_d), f"DCA_{selected_well_lbl}.csv", "dca_dl")
                                    except (RuntimeError, ValueError) as exc:
                                        st.error(f"{L('Fit failed to converge', 'فشل تقارب المطابقة')}: {exc}")

        # --- Sub-tab 1.4: Waterflood VRR & Hall Plot ---
        with t_vrr:
            subsection(L("Voidage Replacement Ratio (VRR) & Hall Plot", "نسبة تعويض الفراغ (VRR) ومخطط Hall للحقن"))

            # Build safe numeric-only column list (prevents selecting Date column -> 1e18 ns bug)
            d_c_ref = st.session_state.get("qc_date", "None")
            safe_num_cols = []
            for col_name in all_cols:
                if col_name in [d_c_ref, well_col]:
                    continue
                ser = active_df[col_name]
                if pd.api.types.is_datetime64_any_dtype(ser):
                    continue
                if pd.to_numeric(ser, errors="coerce").notna().sum() >= 3:
                    safe_num_cols.append(col_name)
            num_opts = ["None"] + safe_num_cols
            sync_choice("inj_col", num_opts, 0)
            sync_choice("hall_p_col", num_opts, 0)
            sync_choice("vrr_gas_col", num_opts, 0)
            sync_choice("vrr_mode_code", PROD_MODES, PROD_MODES.index(st.session_state.get("qc_mode_code", "monthly_vol")) if st.session_state.get("qc_mode_code") in PROD_MODES else 0)

            v1, v2, v3 = st.columns(3)
            inj_c = v1.selectbox(L("Water injection column (numeric only)", "عمود حقن الماء (أعمدة رقمية فقط)"), num_opts, key="inj_col")
            p_inj_c = v2.selectbox(L("Injection pressure — psi (for Hall Plot)", "ضغط الحقن — psi (لمخطط Hall)"), num_opts, key="hall_p_col")
            vrr_mode = v3.selectbox(L("Production & Injection data format", "صيغة بيانات الإنتاج والحقن"), PROD_MODES, format_func=fmt_prod_mode, key="vrr_mode_code")

            v4, v5, v6 = st.columns(3)
            bo_vrr = v4.number_input("Bo (rb/STB)", value=float(st.session_state["shared_pvt"]["bo"]) if st.session_state.get("shared_pvt") else 1.20, min_value=0.8, step=0.05, key="vrr_bo")
            pr_hall = v5.number_input(L("Avg reservoir Pr (psi) for Hall", "ضغط المكمن Pr لمخطط Hall"), value=float(st.session_state["shared_pvt"]["pr"]) if st.session_state.get("shared_pvt") else 2500.0, min_value=10.0, key="hall_pr")
            vrr_cap = v6.number_input(L("VRR plot Y-axis cap (0 = auto)", "سقف محور VRR الرأسي (0 = تلقائي)"), value=3.0, min_value=0.0, max_value=50.0, step=0.5, key="vrr_ycap")

            v7, v8, v9 = st.columns(3)
            bw_vrr = v7.number_input("Bw (rb/STB)", value=1.02, min_value=0.9, max_value=1.3, step=0.01, key="vrr_bw")
            gas_vrr_c = v8.selectbox(L("Produced gas column (optional, Mscf)", "عمود الغاز المنتج (اختياري، Mscf)"), num_opts, key="vrr_gas_col")
            rs_vrr = v9.number_input(L("Rs (scf/STB) — for free-gas voidage", "Rs (scf/STB) — لحساب فراغ الغاز الحر"), value=0.0, min_value=0.0, step=10.0, key="vrr_rs")

            v10, v11, v12 = st.columns(3)
            bg_vrr = v10.number_input(L("Bg (rb/scf) — for free-gas voidage", "Bg (rb/scf) — لحساب فراغ الغاز الحر"), value=0.0010, min_value=1e-5, format="%.5f", key="vrr_bg")
            hall_ptype = v11.selectbox(L("Injection pressure type", "نوع ضغط الحقن"), ["Bottomhole (BHP)", "Wellhead (add hydrostatic)"], key="hall_ptype")
            hall_tvd = v12.number_input(L("TVD for hydrostatic (ft) — wellhead only", "العمق TVD للهيدروستاتيك (قدم) — لرأس البئر فقط"), value=0.0, min_value=0.0, step=100.0, key="hall_tvd")
            hall_grad = 0.433  # psi/ft, fresh water gradient (friction ignored)

            if run_module("vrr", L("Calculate VRR & Hall Plot", "حساب VRR ومخطط Hall")):
                d_c, o_c, w_c = st.session_state.get("qc_date", "None"), st.session_state.get("qc_oil", "None"), st.session_state.get("qc_water", "None")
                if "None" in [d_c, o_c, inj_c]:
                    st.warning(L("Map Date & Oil (in Data QC) and Water Injection column above.", "اربط عمود التاريخ والزيت (في ضبط الجودة) وعمود حقن الماء أعلاه."))
                else:
                    vf = active_df.copy()
                    vf["__dt"] = fix_two_digit_years(pd.to_datetime(vf[d_c], errors="coerce"))
                    vf["__o"] = pd.to_numeric(vf[o_c], errors="coerce").fillna(0.0).clip(lower=0.0)
                    vf["__w"] = pd.to_numeric(vf[w_c], errors="coerce").fillna(0.0).clip(lower=0.0) if w_c != "None" else 0.0
                    vf["__i"] = pd.to_numeric(vf[inj_c], errors="coerce").fillna(0.0).clip(lower=0.0)
                    vf["__g"] = pd.to_numeric(vf[gas_vrr_c], errors="coerce").fillna(0.0).clip(lower=0.0) if gas_vrr_c != "None" else 0.0
                    vf = vf.dropna(subset=["__dt"]).sort_values("__dt")

                    agg = {"__o": "sum", "__w": "sum", "__i": "sum", "__g": "sum"}
                    if p_inj_c != "None":
                        vf["__pi"] = pd.to_numeric(vf[p_inj_c], errors="coerce")
                        agg["__pi"] = "mean"
                    vf = vf.groupby("__dt", as_index=False).agg(agg)
                    if p_inj_c != "None" and hall_ptype.startswith("Wellhead"):
                        vf["__pi"] = vf["__pi"] + hall_grad * hall_tvd  # convert wellhead -> bottomhole pressure

                    # Normalize to actual interval volumes (bbl) using days_in_month for monthly rates
                    days_step = vf["__dt"].dt.days_in_month.astype(float) if vrr_mode != "daily" else pd.Series(1.0, index=vf.index)
                    if vrr_mode == "monthly_rate":
                        vo, vw, vi, vg = vf["__o"] * days_step, vf["__w"] * days_step, vf["__i"] * days_step, vf["__g"] * days_step
                    else:
                        vo, vw, vi, vg = vf["__o"], vf["__w"], vf["__i"], vf["__g"]

                    # Reservoir voidage = oil + water + free gas (produced gas minus solution gas)
                    free_gas_scf = np.maximum(vg * 1000.0 - rs_vrr * vo, 0.0)  # produced gas in Mscf -> scf
                    voidage = vo * bo_vrr + vw * bw_vrr + free_gas_scf * bg_vrr
                    inj_res = vi * bw_vrr
                    # Filter near-zero voidage periods (e.g. shut-in months) so VRR doesn't spike to billions
                    pos_void = voidage[voidage > 0]
                    void_floor = max(float(pos_void.median()) * 0.05, 1.0) if not pos_void.empty else 1.0
                    vf["VRR_inst"] = np.where(voidage >= void_floor, inj_res / voidage, np.nan)
                    vf["VRR_cum"] = np.where(voidage.cumsum() > 0, inj_res.cumsum() / voidage.cumsum(), np.nan)
                    vf["Wi_step"] = vi
                    vf["days_step"] = days_step

                    # Sanity alert if values are abnormally large
                    valid_vrr = vf["VRR_inst"].dropna()
                    cum_vrr_last = float(vf["VRR_cum"].dropna().iloc[-1]) if vf["VRR_cum"].notna().any() else np.nan
                    if not valid_vrr.empty and valid_vrr.median() > 20.0:
                        st.warning(L("Median VRR > 20 — verify that Oil, Water, and Injection columns use the same units (e.g. all STB/bbl, not Mbbl vs bbl).", "وسيط VRR أكبر من 20 — تأكد أن أعمدة الزيت والماء والحقن بنفس الوحدة (مثلاً كلها برميل وليست ألف برميل)."))

                    show_metrics([
                        (L("Cumulative VRR", "VRR التراكمي"), f"{cum_vrr_last:.2f}" if np.isfinite(cum_vrr_last) else "—", "rb/rb", COLORS["green"]),
                        (L("Median Inst. VRR", "وسيط VRR اللحظي"), f"{valid_vrr.median():.2f}" if not valid_vrr.empty else "—", "rb/rb", COLORS["blue"]),
                        (L("Total Water Injected", "إجمالي الماء المحقون"), f"{vi.sum() / 1e6:,.2f}", "MMbbl", COLORS["teal"]),
                    ])

                    fig_v = go.Figure()
                    fig_v.add_trace(go.Scatter(x=vf["__dt"], y=vf["VRR_inst"], mode="markers+lines", name=L("Instantaneous VRR", "VRR اللحظي"), line=dict(color=COLORS["blue"], width=1.6), marker=dict(size=4, opacity=0.7)))
                    fig_v.add_trace(go.Scatter(x=vf["__dt"], y=vf["VRR_cum"], mode="lines", name=L("Cumulative VRR", "VRR التراكمي"), line=dict(color=COLORS["green"], width=2.8)))
                    fig_v.add_trace(go.Scatter(x=[vf["__dt"].iloc[0], vf["__dt"].iloc[-1]], y=[1.0, 1.0], mode="lines", name="Target VRR = 1.0", line=dict(color=COLORS["amber"], dash="dash", width=2)))

                    if vrr_cap > 0:
                        y_hi_vrr = vrr_cap
                    elif not valid_vrr.empty:
                        y_hi_vrr = max(float(valid_vrr.quantile(0.95)) * 1.35, 2.5)
                    else:
                        y_hi_vrr = 3.0

                    fig_v.update_xaxes(title_text=L("Date", "التاريخ"), automargin=True)
                    fig_v.update_yaxes(title_text="VRR (rb/rb)", range=[0, y_hi_vrr], automargin=True)
                    fig_v.update_layout(title=L("Voidage Replacement Ratio (VRR)", "نسبة تعويض الفراغ المكمني (VRR)"))
                    plotly_chart(fig_v, 380)

                    # Hall Plot — strictly active injection periods (Wi_step > 0 and Pbh > Pr)
                    if p_inj_c != "None":
                        if hall_ptype.startswith("Wellhead") and hall_tvd <= 0:
                            st.warning(L("Wellhead pressure selected but TVD = 0 — Hall Plot needs bottomhole pressure. Enter TVD to add the hydrostatic head.", "اخترت ضغط رأس البئر لكن TVD = 0 — مخطط Hall يحتاج ضغط قاع البئر. أدخل العمق لإضافة الضغط الهيدروستاتيكي."))
                        hf = vf.dropna(subset=["__pi"]).copy()
                        hf = hf[(hf["Wi_step"] > 0) & (hf["__pi"] > pr_hall)].copy()
                        if len(hf) < 5:
                            st.info(L("Hall Plot requires at least 5 active injection records with bottomhole injection pressure > Pr.", "مخطط Hall يتطلب 5 سجلات حقن نشطة على الأقل يكون فيها ضغط الحقن عند قاع البئر أكبر من ضغط المكمن Pr."))
                        else:
                            dp_h = (hf["__pi"] - pr_hall).values
                            dt_h = hf["days_step"].values
                            hall_psi_d = np.cumsum(dp_h * dt_h)          # psi·day
                            wi_mmbbl = np.cumsum(hf["Wi_step"].values) / 1e6  # MMbbl

                            ln_wi = np.log(np.maximum(wi_mmbbl, 1e-6))
                            hall_plot_y = hall_psi_d / 1e6  # MM psi·day
                            hall_deriv = np.full_like(hall_plot_y, np.nan)
                            if len(hall_plot_y) >= 4:
                                raw_d = np.gradient(hall_plot_y, ln_wi)
                                raw_d[0] = np.nan  # exclude boundary jump at first step
                                hall_deriv = pd.Series(raw_d).rolling(3, center=True, min_periods=1).median().values
                                hall_deriv = np.where(hall_deriv >= 0, hall_deriv, np.nan)

                            fig_h = go.Figure()
                            fig_h.add_trace(go.Scatter(x=wi_mmbbl, y=hall_plot_y, mode="lines+markers", name=L("Hall Integral (MM psi·d)", "تكامل Hall (مليون psi·يوم)"), line=dict(color=COLORS["blue"], width=2.6), marker=dict(size=4)))
                            fig_h.add_trace(go.Scatter(x=wi_mmbbl, y=hall_deriv, mode="lines", name=L("Hall Derivative (MM psi·d)", "مشتقة Hall (مليون psi·يوم)"), line=dict(color=COLORS["rose"], width=2.1, dash="dash")))
                            fig_h.update_xaxes(title_text=L("Cumulative Water Injected, Wi (MMbbl)", "الماء المحقون التراكمي Wi (مليون برميل)"), automargin=True)
                            fig_h.update_yaxes(title_text=L("Hall Integral & Derivative (MM psi·day)", "تكامل ومشتقة Hall (مليون psi·يوم)"), rangemode="tozero", automargin=True)
                            fig_h.update_layout(title=L("Hall Plot (Upward bend = Plugging · Downward = Fracturing)", "مخطط Hall (انحناء للأعلى = انسداد · للأسفل = تكسير)"))
                            plotly_chart(fig_h, 420)

# =============================================================================
# WORKSPACE 02 — PETROPHYSICS & CORE (Techlog Scope)
# =============================================================================
elif active_ws == "ws_petro":
    p_badge = f"PetroLib v{PETROLIB_VER}" if PETROLIB_AVAILABLE else L("Native Engine", "المحرك المدمج")
    section_header(
        "02", L("Petrophysics & Core Integration", "البتروفيزياء ومعايرة اللباب"),
        L("Shaly-sand saturation (Archie / Simandoux / Indonesia), Timur/Coates permeability, Amaefule HFU (RQI/FZI), Core-to-Log calibration, and ML electrofacies.", "نماذج التشبع للرمل الطفلي (أرتشي / سيماندوكس / إندونيسيا)، حساب النفاذية ووحدات الجريان الهيدروليكية (HFU)، معايرة اللباب، والتعلّم الآلي."),
        L("Techlog-Style Petrophysics Workspace", "نطاق البتروفيزياء (Techlog)"),
        p_badge,
    )
    c1, c2 = st.columns([2, 1])
    with c1:
        f_log = st.file_uploader(L("Upload well log (LAS, CSV, Excel)", "تحميل المجس البئري (LAS / CSV / Excel)"), type=["las", "csv", "xlsx", "xls"], key="ws2_log")
        if f_log is not None:
            sig = f"{f_log.name}_{f_log.size}"
            if st.session_state.get("fsig_ws2_log") != sig:
                try:
                    data, ldr = parse_log_bytes(f_log.getvalue(), f_log.name)
                except Exception as exc:
                    data, ldr = None, ""
                    st.error(f"{L('Could not read the log file', 'تعذر قراءة ملف المجس')}: {exc}")
                else:
                    if data is not None and not data.empty:
                        st.session_state.log_df = data
                        st.session_state.log_name = f_log.name
                        st.session_state.log_loader_used = ldr
                        st.session_state["fsig_ws2_log"] = sig
                        auto_populate_petro(data)
                    else:
                        st.error(L("No readable data found. For LAS files make sure 'lasio' (or 'petrolib') is installed.", "لم يتم العثور على بيانات مقروءة. لملفات LAS تأكد من تثبيت المكتبة lasio أو petrolib."))
        else:
            st.session_state["fsig_ws2_log"] = ""
    with c2:
        tpl_l = pd.DataFrame({"DEPTH": [3000.0, 3000.5], "GR": [45.0, 46.2], "RT": [12.5, 11.8], "RHOB": [2.28, 2.29], "NPHI": [0.16, 0.15], "DT": [72.0, 71.5]})
        download_csv(L("Download log template", "تنزيل قالب المجس"), tpl_l, "WellLog_Template.csv", "tpl_log")
        st.caption(L("Auto-detects curves, matrix density & zone bounds", "يتعرّف تلقائياً على المنحنيات ونطاق العمق"))

    df_log = st.session_state.log_df
    if df_log is None or df_log.empty:
        empty_state(L("Load a well log to begin petrophysical evaluation", "حمّل مجساً بئرياً لبدء التقييم البتروفيزيائي"), L("Upload LAS, CSV or Excel above — curves and parameters are auto-filled immediately.", "حمّل ملف LAS أو CSV أو Excel أعلاه لتعبئة المنحنيات والمعاملات تلقائياً."))
    else:
        l_cols = [str(c) for c in df_log.columns]
        l_opts = ["None"] + l_cols
        for k in ["p_depth", "p_gr", "p_rt", "p_rhob", "p_nphi", "p_dt"]:
            sync_choice(k, l_opts)

        st.caption(f"{L('Active log', 'المجس النشط')}: **{st.session_state.log_name}** · {len(df_log):,} {L('samples', 'عينة')} · {st.session_state.log_loader_used}")
        cc = st.columns(6)
        depth_c = cc[0].selectbox("DEPTH", l_opts, key="p_depth")
        gr_c = cc[1].selectbox("GR", l_opts, key="p_gr")
        rt_c = cc[2].selectbox("RT", l_opts, key="p_rt")
        rhob_c = cc[3].selectbox("RHOB", l_opts, key="p_rhob")
        nphi_c = cc[4].selectbox("NPHI", l_opts, key="p_nphi")
        dt_c = cc[5].selectbox("DT", l_opts, key="p_dt")

        with st.expander(L("Petrophysical models, shaly-sand Rsh, Archie & cut-offs", "نماذج التشبع ومقاومية الطفل Rsh وثوابت أرتشي وحدود الصافي"), expanded=False):
            p1, p2, p3, p4, p5 = st.columns(5)
            vsh_m = p1.selectbox(L("Vshale model", "طريقة Vshale"), ["Larionov (Tertiary)", "Larionov (Older Rocks)", "Linear", "Clavier", "Steiber"], key="p_vsh_m")
            por_m = p2.selectbox(L("Porosity model", "طريقة المسامية"), ["Density", "Neutron-Density (RMS)", "Sonic (Wyllie)"], key="p_por_m")
            sw_m = p3.selectbox(L("Saturation model", "نموذج التشبع Sw"), ["Archie", "Simandoux (Shaly Sand)", "Indonesia (Poupon-Leveaux)"], key="p_sw_m")
            perm_m = p4.selectbox(L("Permeability model", "نموذج النفاذية"), ["Timur (1968)", "Coates Free-Fluid"], key="p_perm_m")
            rsh_val = p5.number_input("Rsh (ohm.m)", min_value=0.1, step=0.5, key="p_rsh")
            a1, a2, a3, a4, a5, a6 = st.columns(6)
            rho_ma = a1.number_input("ρma (g/cc)", step=0.01, key="p_rhoma")
            rho_fl = a2.number_input("ρfl (g/cc)", step=0.05, key="p_rhofl")
            dt_ma = a3.number_input("Δtma (μs/ft)", min_value=35.0, max_value=80.0, step=0.5, key="p_dtma")
            rw_v = a4.number_input("Rw (ohm.m)", min_value=0.0001, step=0.01, format="%.3f", key="p_rw")
            a_v = a5.number_input("a", min_value=0.01, step=0.1, key="p_a")
            m_v = a6.number_input("m", min_value=0.1, step=0.1, key="p_m")
            b1, b2, b3, b4 = st.columns(4)
            n_v = b1.number_input("n", min_value=0.1, step=0.1, key="p_n")
            vsh_cut = b2.number_input("Max Vsh", min_value=0.0, max_value=1.0, step=0.05, key="p_vsh_cut")
            por_cut = b3.number_input("Min PHIE", min_value=0.0, max_value=1.0, step=0.01, key="p_por_cut")
            sw_cut = b4.number_input("Max Sw", min_value=0.0, max_value=1.0, step=0.05, key="p_sw_cut")
            gq1, gq2, gq3 = st.columns(3)
            gr_clean_in = gq1.number_input(L("GR clean sand (API) — optional", "GR للرمل النظيف (API) — اختياري"), value=None, step=1.0, key="p_gr_clean")
            gr_shale_in = gq2.number_input(L("GR shale (API) — optional", "GR للطفل (API) — اختياري"), value=None, step=1.0, key="p_gr_shale")
            phi_sh = gq3.number_input(L("Shale porosity (PHIT in shale)", "مسامية الطفل (PHIT في الطفل)"), value=0.08, min_value=0.0, max_value=0.3, step=0.01, key="p_phish")

        if "None" in [depth_c, gr_c, rt_c]:
            st.warning(L("Map DEPTH, GR, and RT curves.", "اربط منحنيات العمق وغاما والمقاومية."))
        else:
            work = df_log.copy()
            work.columns = l_cols
            work.replace([-999.25, -999, -9999], np.nan, inplace=True)
            for c in [depth_c, gr_c, rt_c, rhob_c, nphi_c, dt_c]:
                if c != "None":
                    work[c] = pd.to_numeric(work[c], errors="coerce")
            work = work.dropna(subset=[depth_c, gr_c, rt_c]).sort_values(depth_c).reset_index(drop=True)
            z1, z2 = st.columns(2)
            top = z1.number_input(L("Zone top", "قمة المكمن"), step=0.5, key="p_top")
            base = z2.number_input(L("Zone base", "قاعدة المكمن"), step=0.5, key="p_base")

            t_ev, t_xp, t_core, t_ml = st.tabs([
                L("Formation Eval, Perm & HFU", "تقييم التكوين والنفاذية وHFU"),
                L("Pickett, Buckles & HFU Plots", "بيكيت وباكلز وHFU"),
                L("Core-to-Log Calibration", "معايرة اللباب بالمسجلات"),
                L("Machine Learning", "التعلّم الآلي"),
            ])

            with t_ev:
                if run_module("petro_eval", L("Run formation evaluation & permeability", "تشغيل التقييم البتروفيزيائي وحساب النفاذية")):
                    if base <= top:
                        st.error(L("Base must exceed top.", "يجب أن تكون القاعدة أعمق من القمة."))
                    else:
                        zone = work[(work[depth_c] >= top) & (work[depth_c] <= base)].copy()
                        if zone.empty:
                            st.error(L("No log samples inside selected depth zone.", "لا توجد عينات ضمن الفترة العمقية المختارة."))
                        else:
                            # GR baselines: user-defined clean/shale values, else 5%–95% of the WHOLE cleaned log
                            if gr_clean_in is not None and gr_shale_in is not None and gr_shale_in > gr_clean_in:
                                gmin, gmax = float(gr_clean_in), float(gr_shale_in)
                            else:
                                gmin, gmax = float(work[gr_c].quantile(0.05)), float(work[gr_c].quantile(0.95))
                                st.caption(L(f"GR baselines taken automatically from the whole log (clean ≈ {gmin:.0f}, shale ≈ {gmax:.0f} API). Enter clean/shale values in the model settings for better accuracy.", f"تم أخذ خطوط أساس GR تلقائياً من كامل المجس (نظيف ≈ {gmin:.0f}، طفل ≈ {gmax:.0f} API). أدخل القيم يدوياً في إعدادات النماذج لدقة أفضل."))
                            igr = np.clip((zone[gr_c] - gmin) / (gmax - gmin + 1e-9), 0, 1)
                            if vsh_m == "Larionov (Tertiary)": zone["VSH"] = 0.083 * (2 ** (3.7 * igr) - 1)
                            elif vsh_m == "Larionov (Older Rocks)": zone["VSH"] = 0.33 * (2 ** (2 * igr) - 1)
                            elif vsh_m == "Clavier": zone["VSH"] = 1.7 - np.sqrt(np.maximum(3.38 - (igr + 0.7) ** 2, 0.0))
                            elif vsh_m == "Steiber": zone["VSH"] = igr / (3.0 - 2.0 * igr)
                            else: zone["VSH"] = igr
                            zone["VSH"] = np.clip(zone["VSH"], 0, 1)

                            has_r = rhob_c != "None" and zone[rhob_c].notna().sum() > 5
                            has_n = nphi_c != "None" and zone[nphi_c].notna().sum() > 5
                            has_d = dt_c != "None" and zone[dt_c].notna().sum() > 5
                            if por_m == "Density" and has_r and rho_ma > rho_fl:
                                zone["PHIT"] = np.clip((rho_ma - zone[rhob_c]) / (rho_ma - rho_fl), 0.001, 0.45)
                            elif por_m == "Neutron-Density (RMS)" and has_r and has_n and rho_ma > rho_fl:
                                phid = np.clip((rho_ma - zone[rhob_c]) / (rho_ma - rho_fl), 0.001, 0.45)
                                nv = zone[nphi_c] / 100.0 if zone[nphi_c].median() > 1.0 else zone[nphi_c]
                                zone["PHIT"] = np.sqrt((phid ** 2 + np.clip(nv, 0.001, 0.45) ** 2) / 2.0)
                            elif por_m == "Sonic (Wyllie)" and has_d:
                                zone["PHIT"] = np.clip((zone[dt_c] - dt_ma) / (189.0 - dt_ma), 0.001, 0.45)
                            else:
                                st.error(L("The selected porosity model has no valid input curves (RHOB / NPHI / DT) or ρma ≤ ρfl. Map the required curves or choose another model — no porosity was assumed.", "نموذج المسامية المختار لا يملك منحنيات صالحة (RHOB / NPHI / DT) أو أن ρma ≤ ρfl. اربط المنحنيات المطلوبة أو اختر نموذجاً آخر — لم يتم افتراض أي مسامية."))
                                st.stop()

                            zone["PHIE"] = np.clip(zone["PHIT"] - zone["VSH"] * phi_sh, 0.001, 0.45)
                            rt_cl = zone[rt_c].clip(lower=0.01)

                            if sw_m == "Simandoux (Shaly Sand)":
                                if abs(n_v - 2.0) > 1e-9:
                                    st.warning(L("Simandoux closed-form solution assumes n = 2; the entered n is ignored for this model.", "حل سيماندوكس المغلق يفترض n = 2؛ قيمة n المدخلة لا تُستخدم في هذا النموذج."))
                                A = (zone["PHIE"] ** m_v) / (a_v * rw_v)
                                B = zone["VSH"] / max(rsh_val, 0.1)
                                sw_raw = (-B + np.sqrt(B ** 2 + 4.0 * A / rt_cl)) / (2.0 * A)
                                zone["SW"] = np.clip(sw_raw, 0.0, 1.0)
                            elif sw_m == "Indonesia (Poupon-Leveaux)":
                                vsh_term = (zone["VSH"] ** (1.0 - 0.5 * zone["VSH"])) / np.sqrt(max(rsh_val, 0.1))
                                por_term = (zone["PHIE"] ** (m_v / 2.0)) / np.sqrt(a_v * rw_v)
                                sw_raw = (1.0 / (np.sqrt(rt_cl) * (vsh_term + por_term + 1e-12))) ** (2.0 / n_v)
                                zone["SW"] = np.clip(sw_raw, 0.0, 1.0)
                            else:
                                zone["SW"] = np.clip(((a_v * rw_v) / ((zone["PHIE"] ** m_v) * rt_cl)) ** (1.0 / n_v), 0.0, 1.0)

                            zone["BVW"] = zone["PHIE"] * zone["SW"]
                            swi_eff = zone["SW"].clip(0.08, 0.95)
                            if perm_m == "Timur (1968)":
                                zone["PERM"] = np.clip(8581.0 * (zone["PHIE"] ** 4.4) / (swi_eff ** 2), 0.01, 10000.0)
                            else:
                                zone["PERM"] = np.clip((100.0 * (zone["PHIE"] ** 2) * (1.0 - swi_eff) / swi_eff) ** 2, 0.01, 10000.0)

                            zone["RQI"] = 0.0314 * np.sqrt(zone["PERM"] / zone["PHIE"])
                            zone["PHIZ"] = zone["PHIE"] / (1.0 - zone["PHIE"])
                            zone["FZI"] = zone["RQI"] / zone["PHIZ"]
                            zone["NET_RES"] = ((zone["VSH"] <= vsh_cut) & (zone["PHIE"] >= por_cut)).astype(int)
                            zone["NET_PAY"] = ((zone["NET_RES"] == 1) & (zone["SW"] <= sw_cut)).astype(int)

                            st.session_state["evaluated_zone"] = zone.copy()
                            st.session_state["evaluated_meta"] = (a_v, m_v, n_v, rw_v, depth_c, gr_c, rt_c, rhob_c, nphi_c)

                            diffs = np.diff(zone[depth_c].values)
                            step = float(np.median(diffs[diffs > 0])) if (diffs > 0).any() else 0.5
                            gross = base - top
                            net_pay = float(zone["NET_PAY"].sum() * step)
                            pay = zone[zone["NET_PAY"] == 1]
                            avg_phi = float(pay["PHIE"].mean() * 100) if not pay.empty else 0.0
                            avg_sw = float(pay["SW"].mean() * 100) if not pay.empty else 0.0
                            avg_k = float(np.exp(np.mean(np.log(pay["PERM"])))) if not pay.empty else 0.0
                            hpv = float((pay["PHIE"] * (1.0 - pay["SW"])).sum() * step) if not pay.empty else 0.0

                            show_metrics([
                                (L("Gross / Net Pay", "الإجمالي / الصافي"), f"{gross:.1f} / {net_pay:.1f}", "ft/m", COLORS["green"]),
                                (L("NTG", "صافي/إجمالي"), f"{net_pay / gross * 100 if gross > 0 else 0:.1f}", "%", COLORS["amber"]),
                                (L("Pay PHIE", "مسامية Pay"), f"{avg_phi:.1f}", "%", COLORS["blue"]),
                                (L("Pay Sw", "تشبع Pay"), f"{avg_sw:.1f}", "%", COLORS["rose"]),
                                (L("Geom. Mean K", "متوسط النفاذية K"), f"{avg_k:.1f}", "md", COLORS["teal"]),
                                (L("HPV", "عمود الهيدروكربون"), f"{hpv:.2f}", "ft/m", COLORS["violet"]),
                            ])
                            record_summary("02 · Petrophysics", {
                                "Well / File": f"{well_name or st.session_state.log_name} ({sw_m})",
                                "Net Pay / NTG": f"{net_pay:.1f} ({net_pay/gross*100 if gross > 0 else 0:.1f}%)",
                                "Pay Avg PHIE / Sw": f"{avg_phi:.1f}% / {avg_sw:.1f}%",
                                "Geom. Mean Perm": f"{avg_k:.1f} md", "HPV": f"{hpv:.2f}",
                            })

                            sb1, sb2 = st.columns(2)
                            with sb1:
                                exp_cols = [depth_c, gr_c, rt_c, "VSH", "PHIT", "PHIE", "SW", "PERM", "RQI", "FZI", "NET_PAY"]
                                download_csv(L("Export interpreted log (CSV)", "تصدير المجس المفسّر (CSV)"), zone[exp_cols], f"Petro_{well_name or 'Well'}.csv", "petro_dl")
                            with sb2:
                                if not pay.empty and st.button(L("Sync Pay (h, φ, Sw) → Monte Carlo", "مزامنة قيم Pay إلى مونت كارلو"), key="sync_petro_mc", width="stretch"):
                                    st.session_state["shared_petro"] = {"net_pay": net_pay, "phie_pct": avg_phi, "sw_pct": avg_sw, "perm_md": avg_k}
                                    st.session_state["pending_apply_petro"] = True
                                    st.success(L("Synced! Open Workspace 05 (Reserves) to run Monte Carlo.", "تمت المزامنة! افتح الوحدة 05 (الاحتياطي) لتشغيل مونت كارلو."))

                            # Gap-aware perforation recommender
                            pf, dps, mgap = zone["NET_PAY"].values, zone[depth_c].values, step * 3.0
                            ivs, inp, si = [], False, 0
                            for i in range(len(pf)):
                                if inp and i > si and (dps[i] - dps[i - 1]) > mgap:
                                    seg = zone.iloc[si:i]
                                    if len(seg) * step >= 2.0:
                                        ivs.append({"Top": round(float(dps[si]), 1), "Base": round(float(dps[i - 1]), 1), "Net Pay": round(len(seg) * step, 1), "PHIE%": round(float(seg["PHIE"].mean() * 100), 1), "Sw%": round(float(seg["SW"].mean() * 100), 1), "K (md)": round(float(seg["PERM"].median()), 1), "HPV": round(float((seg["PHIE"] * (1 - seg["SW"])).sum() * step), 2)})
                                    inp = False
                                if pf[i] == 1 and not inp:
                                    inp, si = True, i
                                if inp and (pf[i] == 0 or i == len(pf) - 1):
                                    ei = i if pf[i] == 1 else i - 1
                                    seg = zone.iloc[si:ei + 1]
                                    if len(seg) * step >= 2.0:
                                        ivs.append({"Top": round(float(dps[si]), 1), "Base": round(float(dps[ei]), 1), "Net Pay": round(len(seg) * step, 1), "PHIE%": round(float(seg["PHIE"].mean() * 100), 1), "Sw%": round(float(seg["SW"].mean() * 100), 1), "K (md)": round(float(seg["PERM"].median()), 1), "HPV": round(float((seg["PHIE"] * (1 - seg["SW"])).sum() * step), 2)})
                                    inp = False
                            if ivs:
                                subsection(L("Recommended perforation intervals", "فترات التثقيب المقترحة"))
                                st.dataframe(pd.DataFrame(ivs).sort_values("HPV", ascending=False), width="stretch", hide_index=True)

                            fig = make_subplots(rows=1, cols=6, shared_yaxes=True, horizontal_spacing=0.018, subplot_titles=("GR", "Vshale", "RT", "Porosity", "Sw / Pay", "Perm (md)"))
                            fig.add_trace(go.Scatter(x=zone[gr_c], y=zone[depth_c], name="GR", line=dict(color=COLORS["green"], width=1.2)), 1, 1)
                            fig.add_trace(go.Scatter(x=zone["VSH"], y=zone[depth_c], name="VSH", fill="tozerox", line=dict(color=COLORS["amber"], width=1.2)), 1, 2)
                            fig.add_trace(go.Scatter(x=zone[rt_c], y=zone[depth_c], name="RT", line=dict(color=COLORS["rose"], width=1.2)), 1, 3)
                            fig.add_trace(go.Scatter(x=zone["PHIT"], y=zone[depth_c], name="PHIT", line=dict(color="#8494aa", width=1, dash="dot")), 1, 4)
                            fig.add_trace(go.Scatter(x=zone["PHIE"], y=zone[depth_c], name="PHIE", fill="tozerox", line=dict(color=COLORS["blue"], width=1.2)), 1, 4)
                            fig.add_trace(go.Scatter(x=zone["SW"], y=zone[depth_c], name="SW", fill="tozerox", line=dict(color=COLORS["teal"], width=1.2)), 1, 5)
                            fig.add_trace(go.Scatter(x=zone["NET_PAY"], y=zone[depth_c], name="PAY", fill="tozerox", line=dict(color=COLORS["green"], width=0.6)), 1, 5)
                            fig.add_trace(go.Scatter(x=zone["PERM"], y=zone[depth_c], name="PERM", line=dict(color=COLORS["violet"], width=1.3)), 1, 6)
                            fig.update_xaxes(range=[0, 1], row=1, col=2)
                            fig.update_xaxes(type="log", row=1, col=3)
                            fig.update_xaxes(range=[0.45, 0], row=1, col=4)
                            fig.update_xaxes(range=[1, 0], row=1, col=5)
                            fig.update_xaxes(type="log", row=1, col=6)
                            fig.update_yaxes(autorange="reversed", title_text=L("Depth", "العمق"))
                            plotly_chart(fig, 780)

            with t_xp:
                if run_module("petro_xplot", L("Generate Pickett, Buckles & HFU crossplots", "رسم مخططات بيكيت وباكلز وHFU")):
                    if "evaluated_zone" not in st.session_state:
                        st.warning(L("Run formation evaluation in the first sub-tab first.", "شغّل التقييم البتروفيزيائي في التبويب الأول أولاً."))
                    else:
                        ez = st.session_state["evaluated_zone"]
                        ap, mp, np_, rwp, dc, gc, rtc, rhc, npc = st.session_state["evaluated_meta"]
                        p1, p2 = st.columns(2)
                        with p1:
                            fig_pk = go.Figure(go.Scatter(x=ez["PHIE"], y=ez[rtc], mode="markers", marker=dict(size=5, color=ez["VSH"], colorscale="Viridis", showscale=True, colorbar=dict(title="Vsh")), name="Samples"))
                            pg = np.logspace(np.log10(0.02), np.log10(0.45), 35)
                            for swi, clr in [(1.0, COLORS["blue"]), (0.5, COLORS["amber"]), (0.25, COLORS["green"])]:
                                fig_pk.add_trace(go.Scatter(x=pg, y=(ap * rwp) / ((pg ** mp) * (swi ** np_)), mode="lines", name=f"Sw={int(swi*100)}%", line=dict(dash="dash", color=clr)))
                            fig_pk.update_xaxes(type="log", title_text="PHIE")
                            fig_pk.update_yaxes(type="log", title_text="RT (ohm.m)")
                            fig_pk.update_layout(title="Pickett Plot")
                            plotly_chart(fig_pk, 420)
                        with p2:
                            fig_hfu = go.Figure(go.Scatter(x=ez["PHIZ"], y=ez["RQI"], mode="markers", marker=dict(size=5, color=np.log10(ez["FZI"].clip(lower=0.05)), colorscale="Turbo", showscale=True, colorbar=dict(title="log FZI")), name="Samples"))
                            pz_g = np.logspace(-2, 0, 30)
                            for fzi_l in [0.5, 1.0, 2.5, 5.0]:
                                fig_hfu.add_trace(go.Scatter(x=pz_g, y=fzi_l * pz_g, mode="lines", name=f"FZI={fzi_l}", line=dict(dash="dot", width=1.4)))
                            fig_hfu.update_xaxes(type="log", title_text="φz = φe / (1 − φe)")
                            fig_hfu.update_yaxes(type="log", title_text="RQI (μm)")
                            fig_hfu.update_layout(title=L("Hydraulic Flow Units (Amaefule RQI vs. φz)", "وحدات الجريان الهيدروليكية (RQI مقابل φz)"))
                            plotly_chart(fig_hfu, 420)

                        x1, x2 = st.columns(2)
                        with x1:
                            fig_bk = go.Figure(go.Scatter(x=ez["PHIE"], y=ez["SW"], mode="markers", marker=dict(size=5, color=ez[gc], colorscale="Plasma", showscale=True, colorbar=dict(title="GR"))))
                            pl = np.linspace(0.03, 0.45, 50)
                            for bvw in [0.02, 0.04, 0.06, 0.08]:
                                fig_bk.add_trace(go.Scatter(x=pl, y=np.minimum(bvw / pl, 1.0), mode="lines", name=f"BVW={bvw}", line=dict(dash="dot", width=1.4)))
                            fig_bk.update_xaxes(title_text="PHIE", range=[0, 0.45])
                            fig_bk.update_yaxes(title_text="Sw", range=[0, 1.05])
                            fig_bk.update_layout(title="Buckles Plot (BVW)")
                            plotly_chart(fig_bk, 400)
                        with x2:
                            if rhc != "None" and npc != "None":
                                npv = ez[npc] / 100.0 if ez[npc].median() > 1.0 else ez[npc]
                                fig_nd = go.Figure(go.Scatter(x=npv, y=ez[rhc], mode="markers", marker=dict(size=5, color=ez[gc], colorscale="Viridis", showscale=True, colorbar=dict(title="GR"))))
                                fig_nd.update_yaxes(autorange="reversed", title_text="RHOB (g/cc)")
                                fig_nd.update_xaxes(title_text="NPHI (v/v)")
                                fig_nd.update_layout(title="Neutron–Density Crossplot")
                                plotly_chart(fig_nd, 400)
                            else:
                                st.info(L("Map RHOB & NPHI to view Neutron-Density crossplot.", "اربط RHOB وNPHI لعرض مخطط النيوترون والكثافة."))

            with t_core:
                subsection(L("Core-to-Log Calibration", "معايرة اللباب بالمسجلات (Core-to-Log)"))
                if "evaluated_zone" not in st.session_state:
                    st.info(L("Run formation evaluation first, then upload Core CSV (Depth, Core_Phi, Core_Perm).", "شغّل التقييم البتروفيزيائي أولاً ثم ارفع ملف اللباب (CSV)."))
                else:
                    cf = st.file_uploader(L("Upload Core CSV/Excel", "تحميل ملف قياسات اللباب"), type=["csv", "xlsx", "xls"], key="core_up")
                    if cf is not None:
                        cdf = None
                        try:
                            cdf = deduplicate_columns(read_csv_robust(cf.getvalue()) if cf.name.lower().endswith(".csv") else pd.read_excel(cf))
                        except Exception as exc:
                            st.error(f"{L('Could not read core file', 'تعذر قراءة ملف اللباب')}: {exc}")
                        if cdf is not None:
                            ccols = [str(c) for c in cdf.columns]
                            cc1, cc2, cc3 = st.columns(3)
                            cd_c = cc1.selectbox(L("Core Depth", "عمق اللباب"), ccols, key="c_d")
                            cp_c = cc2.selectbox(L("Core Porosity", "مسامية اللباب"), ["None"] + ccols, key="c_p")
                            ck_c = cc3.selectbox(L("Core Permeability (md)", "نفاذية اللباب (md)"), ["None"] + ccols, key="c_k")
                            ez = st.session_state["evaluated_zone"].sort_values(depth_c)
                            cdf[cd_c] = pd.to_numeric(cdf[cd_c], errors="coerce")
                            cdf = cdf.dropna(subset=[cd_c]).sort_values(cd_c)
                            merged = pd.merge_asof(cdf, ez[[depth_c, "PHIE", "PERM"]], left_on=cd_c, right_on=depth_c, direction="nearest", tolerance=1.0)
                            g1, g2 = st.columns(2)
                            with g1:
                                if cp_c != "None":
                                    mv = merged.dropna(subset=[cp_c, "PHIE"]).copy()
                                    cphi = pd.to_numeric(mv[cp_c], errors="coerce")
                                    if cphi.median() > 1.0: cphi = cphi / 100.0
                                    fig_cp = go.Figure()
                                    fig_cp.add_trace(go.Scatter(x=cphi, y=mv["PHIE"], mode="markers", name="Core vs Log", marker=dict(size=7, color=COLORS["blue"])))
                                    fig_cp.add_trace(go.Scatter(x=[0, 0.4], y=[0, 0.4], mode="lines", name="1:1 Line", line=dict(dash="dash", color=COLORS["amber"])))
                                    fig_cp.update_xaxes(title_text="Core Porosity (v/v)")
                                    fig_cp.update_yaxes(title_text="Log PHIE (v/v)")
                                    fig_cp.update_layout(title="Porosity Calibration")
                                    plotly_chart(fig_cp, 390)
                            with g2:
                                if ck_c != "None":
                                    mk = merged.dropna(subset=[ck_c, "PERM"]).copy()
                                    ck_v = pd.to_numeric(mk[ck_c], errors="coerce")
                                    fig_ck = go.Figure()
                                    fig_ck.add_trace(go.Scatter(x=ck_v, y=mk["PERM"], mode="markers", name="Core vs Log K", marker=dict(size=7, color=COLORS["green"])))
                                    fig_ck.add_trace(go.Scatter(x=[0.1, 10000], y=[0.1, 10000], mode="lines", name="1:1 Line", line=dict(dash="dash", color=COLORS["amber"])))
                                    fig_ck.update_xaxes(type="log", title_text="Core K (md)")
                                    fig_ck.update_yaxes(type="log", title_text="Log K (md)")
                                    fig_ck.update_layout(title="Permeability Calibration")
                                    plotly_chart(fig_ck, 390)

            with t_ml:
                if not SKLEARN_AVAILABLE:
                    st.error(L("Install scikit-learn to enable ML tools.", "ثبّت scikit-learn لتفعيل أدوات التعلّم الآلي."))
                else:
                    avail = list(dict.fromkeys([c for c in [gr_c, rt_c, rhob_c, nphi_c, dt_c] if c != "None" and c != depth_c]))
                    m1, m2 = st.columns(2)
                    with m1:
                        subsection(L("Random Forest synthetic log", "توقع منحنى اصطناعي (Random Forest)"))
                        if len(avail) >= 2:
                            tgt = st.selectbox(L("Target curve", "المنحنى المستهدف"), avail, index=len(avail) - 1, key="ml_tgt")
                            if st.button(L("Train & predict", "تدريب وتوقع"), key="ml_rf_btn", type="primary", width="stretch"):
                                feats = [c for c in avail if c != tgt]
                                tr = work[[depth_c] + avail].dropna().sort_values(depth_c).reset_index(drop=True)
                                if len(tr) > 25:
                                    # Blocked (depth-ordered) hold-out: log samples are strongly autocorrelated,
                                    # so a random split would give an over-optimistic R².
                                    cut = int(len(tr) * 0.8)
                                    Xtr, Xte = tr[feats].iloc[:cut], tr[feats].iloc[cut:]
                                    ytr, yte = tr[tgt].iloc[:cut], tr[tgt].iloc[cut:]
                                    rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(Xtr, ytr)
                                    st.success(L(f"Validation R² (deepest 20% blocked hold-out) = {r2_score(yte, rf.predict(Xte)):.3f}", f"R² للتحقق (أعمق 20% كمجموعة اختبار منفصلة) = {r2_score(yte, rf.predict(Xte)):.3f}"))
                                    fig_m = go.Figure()
                                    fig_m.add_trace(go.Scatter(x=tr[tgt], y=tr[depth_c], name=L("Measured", "المقاس"), line=dict(color=COLORS["blue"])))
                                    fig_m.add_trace(go.Scatter(x=rf.predict(tr[feats]), y=tr[depth_c], name=L("Predicted", "المتوقع"), line=dict(color=COLORS["rose"], dash="dash")))
                                    fig_m.add_hline(y=float(tr[depth_c].iloc[cut]), line_dash="dot", line_color="#8494aa", annotation_text=L("test zone ↓", "منطقة الاختبار ↓"))
                                    fig_m.update_yaxes(autorange="reversed", title_text=L("Depth", "العمق"))
                                    plotly_chart(fig_m, 460)
                    with m2:
                        subsection(L("K-Means electrofacies", "السحنات الكهربائية (K-Means)"))
                        nf = st.number_input(L("Clusters (2–8)", "عدد السحنات (2–8)"), value=4, min_value=2, max_value=8, step=1, key="ml_nf")
                        if st.button(L("Classify electrofacies", "تصنيف السحنات"), key="ml_km_btn", type="primary", width="stretch") and len(avail) >= 2:
                            z_ml = work[(work[depth_c] >= top) & (work[depth_c] <= base)][[depth_c] + avail].dropna().copy()
                            if len(z_ml) >= max(10, int(nf)):
                                Xk = z_ml[avail].copy()
                                if rt_c in Xk.columns:
                                    Xk[rt_c] = np.log10(Xk[rt_c].clip(lower=0.01))  # resistivity is log-normal
                                z_ml["Facies"] = KMeans(n_clusters=int(nf), random_state=42, n_init=10).fit_predict(StandardScaler().fit_transform(Xk)) + 1
                                fig_f = go.Figure(go.Scatter(x=z_ml["Facies"], y=z_ml[depth_c], mode="markers", marker=dict(size=7, color=z_ml["Facies"], colorscale="Turbo", cmin=1, cmax=int(nf))))
                                fig_f.update_yaxes(autorange="reversed", title_text=L("Depth", "العمق"))
                                fig_f.update_xaxes(dtick=1, title_text="Facies")
                                plotly_chart(fig_f, 460)

# =============================================================================
# WORKSPACE 03 — FLUID & ROCK DYNAMICS (PVTi & Petrel SCAL Scope)
# =============================================================================
elif active_ws == "ws_fluid":
    section_header(
        "03", L("Fluid & Rock Dynamics", "ديناميكا الموائع والصخور"),
        L("Black-oil PVT correlations, Corey relative permeability, Leverett J-Function capillary pressure, fractional flow, and ECLIPSE .INC exports.", "معادلات PVT للزيت والغاز، النفاذية النسبية والضغط الشعري، الجريان الكسري، وتصدير ملفات المحاكاة الجاهزة (.INC) لمحاكي ECLIPSE."),
        L("PVTi & Petrel SCAL Workspace", "نطاق الموائع والـ SCAL"),
        L("ECLIPSE .INC Ready", "تصدير ECLIPSE .INC"),
    )
    t_pvt, t_rp, t_ff = st.tabs([
        L("PVT Studio & PVTO/PVDG", "استوديو PVT وملف PVTO"),
        L("RelPerm, Pc (J-Function) & SWOF", "النفاذية النسبية وPc وملف SWOF"),
        L("Fractional Flow (Waterflood)", "الجريان الكسري للغمر المائي"),
    ])

    # --- Sub-tab 3.1: PVT Studio ---
    with t_pvt:
        ic, oc = st.columns([1, 3])
        with ic:
            subsection(L("Core field inputs", "المدخلات الحقلية"))
            p_res = st.number_input("Pr (psia)", value=None, min_value=15.0, step=100.0, placeholder="4200", key="pvt_p")
            t_res = st.number_input("Tr (°F)", value=None, min_value=32.0, step=10.0, placeholder="250", key="pvt_t")
            api = st.number_input("Oil API (°)", value=None, min_value=5.0, max_value=70.0, step=1.0, placeholder="32", key="pvt_api")
            rsi = st.number_input("Rsi (scf/STB)", value=None, min_value=1.0, step=10.0, placeholder="412", key="pvt_rsi")
            yg = st.number_input("Gas SG (air=1)", value=None, min_value=0.55, max_value=1.8, step=0.01, placeholder="0.85", key="pvt_yg")
            go_pvt = run_module("pvt", L("Calculate PVT properties", "حساب خواص PVT"))
        with oc:
            if not go_pvt:
                empty_state(L("Enter PVT inputs & click Calculate", "أدخل قيم PVT واضغط حساب"), L("Computes Standing Pb/Bo/Rs, Beggs-Robinson μo, Dranchuk–Abou-Kassem Z, Lee-Gonzalez μg, and ECLIPSE PVTO/PVDG.", "يحسب Pb وBo وRs وμo وZ وμg ويولّد ملفات PVTO وPVDG الجاهزة."))
            elif check_required({"Pr": p_res, "Tr": t_res, "API": api, "Rsi": rsi, "Gas SG": yg}):
                a_st = 0.00091 * t_res - 0.0125 * api
                pb = max(18.2 * (((rsi / yg) ** 0.83) * (10.0 ** a_st) - 1.4), 14.7)
                sg_o = 141.5 / (131.5 + api)
                bo_pb = 0.9759 + 0.00012 * ((rsi * ((yg / sg_o) ** 0.5) + 1.25 * t_res) ** 1.2)
                mu_od = max((10.0 ** ((t_res ** -1.163) * np.exp(6.9824 - 0.04658 * api))) - 1.0, 0.01)
                mu_ob = (10.715 * ((rsi + 100.0) ** -0.515)) * (mu_od ** (5.44 * ((rsi + 150.0) ** -0.338)))
                p_pc, t_pc = gas_pseudocritical_sutton(yg)
                t_pr = (t_res + 459.67) / t_pc
                z_res = dranchuk_abou_kassem_z(p_res / p_pc, t_pr)
                co_eff = float(np.clip((-1433.0 + 5.0 * rsi + 17.2 * t_res - 1180.0 * yg + 12.61 * api) / (1e5 * max(p_res, pb)), 3e-6, 5e-5))
                bo_res = bo_pb * np.exp(-co_eff * (p_res - pb)) if p_res > pb else bo_pb

                show_metrics([
                    ("Pb", f"{pb:,.1f}", "psia", COLORS["amber"]),
                    ("Bo @ Pb", f"{bo_pb:.3f}", "rb/STB", COLORS["teal"]),
                    ("μo @ Pb", f"{mu_ob:.4f}", "cP", COLORS["rose"]),
                    ("Z @ Pr", f"{z_res:.4f}", "", COLORS["blue"]),
                ])
                record_summary("03 · PVT Studio", {
                    "Pr / Tr": f"{p_res:,.0f} psia / {t_res:.0f} °F", "API / Rsi": f"{api:.1f}° / {rsi:.0f} scf/STB",
                    "Bubble Point Pb": f"{pb:,.1f} psia", "Bo / μo @ Pb": f"{bo_pb:.3f} rb/STB / {mu_ob:.4f} cP",
                })

                p_arr = np.sort(np.unique(np.concatenate([np.linspace(100.0, max(p_res, pb + 500.0), 22), [pb, p_res]])))
                rs_a, bo_a, mu_a, z_a, bg_a, mug_a = [], [], [], [], [], []
                for pr in p_arr:
                    if pr <= pb:
                        rs_c = min(yg * ((max((pr / 18.2) + 1.4, 1e-6) * (10.0 ** (-a_st))) ** (1.0 / 0.83)), rsi)
                        bo_c = 0.9759 + 0.00012 * ((rs_c * ((yg / sg_o) ** 0.5) + 1.25 * t_res) ** 1.2)
                        mu_c = (10.715 * ((rs_c + 100.0) ** -0.515)) * (mu_od ** (5.44 * ((rs_c + 150.0) ** -0.338)))
                    else:
                        rs_c = rsi
                        bo_c = bo_pb * np.exp(-co_eff * (pr - pb))
                        m_vb = 2.6 * (pr ** 1.187) * np.exp(-11.513 - 8.98e-5 * pr)
                        mu_c = mu_ob * ((pr / pb) ** m_vb)
                    zc = dranchuk_abou_kassem_z(pr / p_pc, t_pr)
                    bgc = 0.02827 * zc * (t_res + 459.67) / pr
                    rs_a.append(rs_c); bo_a.append(bo_c); mu_a.append(mu_c); z_a.append(zc); bg_a.append(bgc); mug_a.append(lee_gonzalez_gas_visc(pr, t_res, yg, zc))

                # Build ECLIPSE PVTO / PVDG .INC text
                inc_lines = ["-- Generated by Sirte Reservoir Atlas V2.0 (FIELD units)", "PVTO"]
                sat_idx = [i for i, pr in enumerate(p_arr) if pr <= pb + 1e-6]
                unsat_idx = [i for i, pr in enumerate(p_arr) if pr > pb + 1e-6]
                for i in sat_idx[:-1]:
                    inc_lines.append(f"  {rs_a[i]/1000.0:8.4f}  {p_arr[i]:8.1f}  {bo_a[i]:8.4f}  {mu_a[i]:8.4f} /")
                # Saturated bubble-point row + undersaturated tail
                i_pb = sat_idx[-1]
                inc_lines.append(f"  {rs_a[i_pb]/1000.0:8.4f}  {p_arr[i_pb]:8.1f}  {bo_a[i_pb]:8.4f}  {mu_a[i_pb]:8.4f}")
                for j in unsat_idx:
                    inc_lines.append(f"            {p_arr[j]:8.1f}  {bo_a[j]:8.4f}  {mu_a[j]:8.4f}")
                inc_lines[-1] += " /"
                inc_lines += ["/", "", "PVDG"]
                for i in range(len(p_arr)):
                    bg_rb_mscf = bg_a[i] * 1000.0 / 5.61458
                    inc_lines.append(f"  {p_arr[i]:8.1f}  {bg_rb_mscf:9.5f}  {mug_a[i]:8.5f}")
                inc_lines.append("/")
                pvt_inc_txt = "\n".join(inc_lines)

                b1, b2, b3 = st.columns(3)
                pvt_df = pd.DataFrame({"Pressure (psia)": np.round(p_arr, 1), "Rs (scf/STB)": np.round(rs_a, 1), "Bo (rb/STB)": np.round(bo_a, 4), "μo (cP)": np.round(mu_a, 4), "Z": np.round(z_a, 4), "Bg (rcf/scf)": np.round(bg_a, 5), "μg (cP)": np.round(mug_a, 5)}).sort_values("Pressure (psia)", ascending=False)
                with b1:
                    download_csv(L("Download PVT (CSV)", "تنزيل جدول PVT (CSV)"), pvt_df, f"PVT_{field_name or 'Field'}.csv", "pvt_csv")
                with b2:
                    download_text(L("Export ECLIPSE PVTO/PVDG (.INC)", "تصدير ملف ECLIPSE (.INC)"), pvt_inc_txt, f"PVT_{field_name or 'Field'}.INC", "pvt_inc")
                with b3:
                    if st.button(L("Sync PVT → Well Performance", "مزامنة PVT إلى أداء الآبار"), key="sync_pvt_btn", width="stretch"):
                        st.session_state["shared_pvt"] = {"pr": p_res, "pb": round(pb, 1), "bo": round(bo_res, 3), "mu": round(mu_ob, 4), "api": api, "yg": yg, "rsi": rsi}
                        st.session_state["pending_apply_pvt"] = True
                        st.success(L("PVT synced! Open Workspace 04 (Well Performance).", "تمت المزامنة! افتح الوحدة 04 (أداء الآبار)."))

                specs = [("Rs (scf/STB)", rs_a, COLORS["amber"]), ("Bo (rb/STB)", bo_a, COLORS["teal"]), ("Oil μo (cP)", mu_a, COLORS["rose"]), ("Gas Z-factor", z_a, COLORS["blue"])]
                for st_i in [0, 2]:
                    cols = st.columns(2)
                    for col, (ttl, vals, clr) in zip(cols, specs[st_i:st_i + 2]):
                        with col:
                            fig = go.Figure(go.Scatter(x=p_arr, y=vals, mode="lines+markers", line=dict(color=clr, width=2.5), marker=dict(size=4)))
                            fig.add_vline(x=pb, line_dash="dash", line_color="#8494aa", annotation_text="Pb")
                            fig.update_layout(title=ttl, showlegend=False)
                            fig.update_xaxes(title_text="Pressure (psia)")
                            plotly_chart(fig, 300)
                st.dataframe(pvt_df, width="stretch", height=260, hide_index=True)

    # --- Sub-tab 3.2: Corey RelPerm + Capillary Pressure + ECLIPSE SWOF .INC ---
    with t_rp:
        c1, c2, c3, c4 = st.columns(4)
        swc = c1.number_input("Swc", min_value=0.0, max_value=0.8, value=None, step=0.01, placeholder="0.20", key="rp_swc")
        sor = c2.number_input("Sorw", min_value=0.0, max_value=0.8, value=None, step=0.01, placeholder="0.25", key="rp_sor")
        krw_m = c3.number_input("Krw@Sorw", min_value=0.01, max_value=1.0, value=None, step=0.05, placeholder="0.30", key="rp_krw")
        kro_m = c4.number_input("Kro@Swc", min_value=0.01, max_value=1.0, value=None, step=0.05, placeholder="0.80", key="rp_kro")
        c5, c6, c7, c8 = st.columns(4)
        nw = c5.number_input("Corey nw", min_value=1.0, max_value=6.0, value=None, step=0.1, placeholder="2.0", key="rp_nw")
        no = c6.number_input("Corey no", min_value=1.0, max_value=6.0, value=None, step=0.1, placeholder="2.0", key="rp_no")
        pd_psi = c7.number_input(L("Entry Pc, Pd (psi) — optional", "ضغط الدخول الشعري Pd (اختياري)"), value=1.5, min_value=0.0, step=0.5, key="rp_pd")
        lam_pc = c8.number_input(L("Pore-size index λ", "معامل توزيع المسام λ"), value=2.0, min_value=0.3, max_value=5.0, step=0.1, key="rp_lam")

        with st.expander(L("Leverett J-Function rock parameters (optional)", "معاملات دالة Leverett J (اختياري)")):
            j1, j2, j3 = st.columns(3)
            k_j = j1.number_input("Permeability k (md)", value=100.0, min_value=0.01, key="rp_kj")
            phi_j = j2.number_input("Porosity φ (v/v)", value=0.18, min_value=0.01, max_value=0.5, key="rp_phij")
            ift_j = j3.number_input("σ·cos(θ) (dynes/cm)", value=25.0, min_value=1.0, key="rp_ift")

        if run_module("relperm", L("Calculate RelPerm, Pc & SWOF", "حساب النفاذية النسبية وPc وSWOF")):
            if check_required({"Swc": swc, "Sorw": sor, "Krw@Sorw": krw_m, "Kro@Swc": kro_m, "nw": nw, "no": no}):
                if swc + sor >= 1.0:
                    st.error(L("Swc + Sorw must be < 1.0.", "يجب أن يكون مجموع Swc وSorw أقل من 1.0."))
                else:
                    sw_a = np.linspace(swc, 1.0 - sor, 25)
                    sn = (sw_a - swc) / (1.0 - swc - sor)
                    krw_a = krw_m * (sn ** nw)
                    kro_a = kro_m * ((1.0 - sn) ** no)
                    s_pc = np.clip((sw_a - swc) / (1.0 - swc), 0.04, 1.0)
                    pc_a = pd_psi * (s_pc ** (-1.0 / lam_pc)) if pd_psi > 0 else np.zeros_like(sw_a)
                    j_a = 0.2166 * (pc_a / ift_j) * np.sqrt(k_j / phi_j)

                    swof = pd.DataFrame({"Sw": sw_a, "Krw": krw_a, "Krow": kro_a, "Pcow": pc_a, "J_func": j_a})
                    swof_lines = ["-- Generated by Sirte Reservoir Atlas V2.0 (ECLIPSE SWOF)", "SWOF"]
                    for _, r in swof.iterrows():
                        swof_lines.append(f"  {r['Sw']:8.4f}  {r['Krw']:8.4f}  {r['Krow']:8.4f}  {r['Pcow']:8.3f}")
                    swof_lines.append("/")

                    show_metrics([
                        (L("Mobile oil window", "نطاق الزيت المتحرك"), f"{(1 - swc - sor)*100:.1f}", "%", COLORS["blue"]),
                        ("Max Pcow @ Swc", f"{pc_a[0]:.1f}", "psi", COLORS["amber"]),
                        ("Max J-Function", f"{j_a[0]:.2f}", "", COLORS["violet"]),
                    ])
                    lcol, rcol = st.columns([2, 1])
                    with lcol:
                        fig = make_subplots(specs=[[{"secondary_y": True}]])
                        fig.add_trace(go.Scatter(x=sw_a, y=krw_a, mode="lines", name="Krw", line=dict(color=COLORS["blue"], width=2.8)), secondary_y=False)
                        fig.add_trace(go.Scatter(x=sw_a, y=kro_a, mode="lines", name="Krow", line=dict(color=COLORS["green"], width=2.8)), secondary_y=False)
                        if pd_psi > 0:
                            fig.add_trace(go.Scatter(x=sw_a, y=pc_a, mode="lines", name="Pcow (psi)", line=dict(color=COLORS["rose"], width=2.2, dash="dash")), secondary_y=True)
                        fig.update_xaxes(title_text="Sw", range=[0, 1])
                        fig.update_yaxes(title_text="Relative Permeability Kr", range=[0, 1], secondary_y=False)
                        fig.update_yaxes(title_text="Capillary Pressure Pcow (psi)", secondary_y=True)
                        plotly_chart(fig, 440)
                    with rcol:
                        download_text(L("Export ECLIPSE SWOF (.INC)", "تصدير ملف SWOF (.INC)"), "\n".join(swof_lines), "SWOF_Sirte.INC", "swof_inc")
                        download_csv(L("Download CSV", "تنزيل CSV"), swof, "SWOF_RelPerm.csv", "swof_csv")
                        st.dataframe(swof.style.format("{:.4f}"), width="stretch", height=350, hide_index=True)

    # --- Sub-tab 3.3: Fractional Flow ---
    with t_ff:
        c = st.columns(4)
        mu_o = c[0].number_input("μo (cP)", value=None, min_value=0.01, placeholder="2.5", key="ff_muo")
        mu_w = c[1].number_input("μw (cP)", value=None, min_value=0.01, placeholder="0.8", key="ff_muw")
        swc_f = c[2].number_input("Swc", value=None, min_value=0.0, max_value=0.7, placeholder="0.20", key="ff_swc")
        sor_f = c[3].number_input("Sor", value=None, min_value=0.0, max_value=0.7, placeholder="0.20", key="ff_sor")
        c2 = st.columns(4)
        kw_e = c2[0].number_input("Krw*", value=0.30, min_value=0.01, max_value=1.0, key="ff_kwe")
        ko_e = c2[1].number_input("Kro*", value=0.80, min_value=0.01, max_value=1.0, key="ff_koe")
        nw_e = c2[2].number_input("nw", value=2.0, min_value=1.0, max_value=6.0, key="ff_nwe")
        no_e = c2[3].number_input("no", value=2.0, min_value=1.0, max_value=6.0, key="ff_noe")
        if run_module("tool_fw", L("Calculate fractional flow", "حساب الجريان الكسري")):
            if check_required({"μo": mu_o, "μw": mu_w, "Swc": swc_f, "Sor": sor_f}):
                if swc_f + sor_f >= 1.0:
                    st.error(L("Swc + Sor must be < 1.0.", "مجموع Swc وSor يجب أن يكون أقل من 1.0."))
                else:
                    sw_f = np.linspace(swc_f, 1.0 - sor_f, 60)
                    ss = (sw_f - swc_f) / (1.0 - swc_f - sor_f)
                    krw_f, kro_f = kw_e * (ss ** nw_e), ko_e * ((1.0 - ss) ** no_e)
                    fw = 1.0 / (1.0 + (kro_f * mu_w) / (krw_f * mu_o + 1e-12))
                    m_rat = (kw_e / mu_w) / (ko_e / mu_o)
                    show_metrics([(L("End-point mobility ratio M", "نسبة الحركية M"), f"{m_rat:.2f}", L("Favorable" if m_rat <= 1 else "Unfavorable", "ملائمة" if m_rat <= 1 else "غير ملائمة"), COLORS["green"] if m_rat <= 1 else COLORS["amber"])])
                    fig = go.Figure(go.Scatter(x=sw_f, y=fw, mode="lines", name="fw", line=dict(color=COLORS["blue"], width=3)))
                    fig.update_xaxes(title_text="Sw"); fig.update_yaxes(title_text="fw", range=[0, 1])
                    plotly_chart(fig, 380)

# =============================================================================
# WORKSPACE 04 — WELL PERFORMANCE & PTA (PIPESIM & Saphir Scope)
# =============================================================================
elif active_ws == "ws_perf":
    section_header(
        "04", L("Well Performance & Pressure Transient Analysis", "أداء الآبار واختبارات الضغط"),
        L("Multi-sensitivity Nodal IPR/VLP, Vogel & PI, Joshi horizontal & Darcy radial flow, Gilbert choke, Turner gas unloading, water coning, and Horner PTA.", "تحليل عقدي متعدد الحساسية، منحنيات فوجل وجوشي ودارسي، معادلة الخانق لغيلبرت، تفريغ السوائل لآبار الغاز (Turner)، التكون المخروطي، واختبار هورنر."),
        L("PIPESIM & Saphir Workspace", "نطاق أداء الآبار واختبارات الضغط"),
        L("Multi-Sensitivity Nodal", "تحليل عقدي متقدم"),
    )
    if st.session_state.pop("pvt_applied_notice", False):
        st.success(L("Synced PVT properties (Pr, Pb, Bo, μo, API, SG) pre-filled into inputs below.", "تمت تعبئة خواص PVT المتزامنة تلقائياً في الحقول أدناه."))

    t_nod, t_ipr, t_hor, t_chk, t_pta = st.tabs([
        L("Nodal IPR / VLP", "التحليل العقدي IPR/VLP"),
        L("Vogel IPR & PI/AOF", "فوجل وPI/AOF"),
        L("Joshi & Darcy Flow", "جوشي ودارسي"),
        L("Choke & Turner Gas", "الخانق وTurner للغاز"),
        L("Coning & Horner PTA", "الكونينغ وهورنر PTA"),
    ])

    # --- Sub-tab 4.1: Multi-Sensitivity Nodal Analysis ---
    with t_nod:
        c = st.columns(4)
        pr_n = c[0].number_input("Pr (psi)", value=None, min_value=50.0, placeholder="3200", key="nd_pr")
        pb_n = c[1].number_input("Pb (psi)", value=None, min_value=50.0, placeholder="2200", key="nd_pb")
        pi_n = c[2].number_input("PI (STB/D/psi)", value=None, min_value=0.05, placeholder="2.5", key="nd_pi")
        tvd_n = c[3].number_input("TVD (ft)", value=None, min_value=100.0, placeholder="8500", key="nd_tvd")
        c2 = st.columns(5)
        whp_n = c2[0].number_input("Base WHP (psi)", value=200.0, min_value=15.0, key="nd_whp")
        id_n = c2[1].number_input("Tubing ID (in)", value=2.992, min_value=1.0, max_value=7.0, step=0.1, key="nd_id")
        wc_n = c2[2].number_input("Water Cut (%)", value=20.0, min_value=0.0, max_value=95.0, step=5.0, key="nd_wc")
        glr_n = c2[3].number_input("GLR (scf/STB)", value=500.0, min_value=0.0, step=50.0, key="nd_glr")
        api_n = c2[4].number_input("Oil API (°)", value=35.0, min_value=10.0, max_value=60.0, key="nd_api")
        yg_n = st.session_state.get("nd_yg", 0.75)
        sens_var = st.radio(L("Sensitivity variable", "متغير الحساسية"), ["Tubing ID (2.441 / 2.992 / 3.958 in)", "Water Cut (0 / 30 / 60 / 80%)", "Wellhead Pressure (100 / 250 / 450 psi)"], horizontal=True, key="nd_sens")
        st.caption(L("VLP is a simplified screening-level multiphase model (constant friction factor) — validate with a commercial simulator before design decisions.", "منحنى VLP نموذج مبسّط لتقدير أولي (معامل احتكاك ثابت) — تحقق منه ببرنامج تجاري قبل أي قرار تصميمي."))

        if run_module("nodal_v2", L("Run Nodal sensitivity analysis", "تشغيل التحليل العقدي المتعدد")):
            if check_required({"Pr": pr_n, "Pb": pb_n, "PI": pi_n, "TVD": tvd_n}):
                pb_eff = min(pb_n, pr_n)
                qb = pi_n * (pr_n - pb_eff)
                qmax = qb + (pi_n * pb_eff) / 1.8
                pwf_ipr = np.linspace(0.0, pr_n, 120)
                q_ipr = np.where(pwf_ipr >= pb_eff, pi_n * (pr_n - pwf_ipr), qb + (pi_n * pb_eff / 1.8) * (1.0 - 0.2 * (pwf_ipr / pb_eff) - 0.8 * ((pwf_ipr / pb_eff) ** 2)))
                q_grid = np.linspace(max(qmax * 0.02, 5.0), qmax * 0.99, 80)
                ipr_on_q = np.interp(q_grid, q_ipr[::-1], pwf_ipr[::-1])

                if sens_var.startswith("Tubing"):
                    cases = [(f"ID {v}\"", whp_n, v, wc_n) for v in [2.441, 2.992, 3.958]]
                elif sens_var.startswith("Water"):
                    cases = [(f"WC {v}%", whp_n, id_n, float(v)) for v in [0, 30, 60, 80]]
                else:
                    cases = [(f"WHP {v} psi", float(v), id_n, wc_n) for v in [100, 250, 450]]

                fig = go.Figure()
                fig.add_trace(go.Scatter(x=q_grid, y=ipr_on_q, mode="lines", name="Composite IPR", line=dict(color=COLORS["green"], width=3.2)))
                op_rows = []
                clrs = [COLORS["blue"], COLORS["amber"], COLORS["rose"], COLORS["violet"]]
                for idx_c, (lbl, c_whp, c_id, c_wc) in enumerate(cases):
                    vlp_p = compute_vlp_curve(q_grid, c_whp, tvd_n, c_id, c_wc, glr_n, api_n, yg_n)
                    fig.add_trace(go.Scatter(x=q_grid, y=vlp_p, mode="lines", name=f"VLP ({lbl})", line=dict(color=clrs[idx_c % len(clrs)], width=2.4)))
                    diff = ipr_on_q - vlp_p
                    cross = np.where(np.diff(np.sign(diff)))[0]
                    if len(cross) > 0:
                        k = cross[-1]
                        frac = diff[k] / (diff[k] - diff[k + 1] + 1e-12)
                        q_op = q_grid[k] + frac * (q_grid[k + 1] - q_grid[k])
                        p_op = ipr_on_q[k] + frac * (ipr_on_q[k + 1] - ipr_on_q[k])
                        fig.add_trace(go.Scatter(x=[q_op], y=[p_op], mode="markers", showlegend=False, marker=dict(color=clrs[idx_c % len(clrs)], size=11, line=dict(color="#fff", width=1.5))))
                        op_rows.append({"Case": lbl, "Operating Rate (STB/D)": round(q_op, 1), "Operating Pwf (psi)": round(p_op, 0), "Status": "Natural Flow"})
                    else:
                        op_rows.append({"Case": lbl, "Operating Rate (STB/D)": 0.0, "Operating Pwf (psi)": None, "Status": "Needs Artificial Lift"})

                fig.update_xaxes(title_text="Liquid Rate (STB/D)")
                fig.update_yaxes(title_text="Bottomhole Flowing Pressure Pwf (psi)", range=[0, pr_n * 1.1])
                fig.update_layout(title=L("Nodal Analysis — IPR vs. VLP Sensitivity", "التحليل العقدي — حساسية IPR مقابل VLP"))
                plotly_chart(fig, 440)
                st.dataframe(pd.DataFrame(op_rows), width="stretch", hide_index=True)
                record_summary("04 · Nodal Analysis", {"AOF": f"{qmax:,.0f} STB/D", "Best Operating Point": f"{max(r['Operating Rate (STB/D)'] for r in op_rows):,.0f} STB/D"})

    # --- Sub-tab 4.2: Composite Vogel IPR & Quick PI/AOF ---
    with t_ipr:
        c = st.columns(4)
        pr_v = c[0].number_input("Pr (psi)", value=None, min_value=1.0, placeholder="3000", key="v_pr")
        qt_v = c[1].number_input("Test rate (STB/D)", value=None, min_value=0.01, placeholder="1000", key="v_q")
        pwf_v = c[2].number_input("Test Pwf (psi)", value=None, min_value=0.0, placeholder="2000", key="v_pwf")
        pb_v = c[3].number_input("Pb (optional)", value=None, min_value=1.0, placeholder="= Pr", key="v_pb")
        if run_module("vogel_v2", L("Calculate Composite Vogel IPR", "حساب منحنى فوجل")):
            if pr_v is not None and pwf_v is not None and pwf_v >= pr_v:
                st.error(L("Test Pwf must be below Pr.", "يجب أن يكون Pwf الاختباري أقل من Pr."))
            if check_required({"Pr": pr_v, "q_test": qt_v, "Pwf": pwf_v}) and pwf_v < pr_v:
                pbe = pb_v if pb_v is not None else pr_v
                pwfa = np.linspace(0.0, pr_v, 60)
                if pr_v <= pbe:
                    qmax = qt_v / (1.0 - 0.2 * (pwf_v / pr_v) - 0.8 * ((pwf_v / pr_v) ** 2))
                    qa = qmax * (1.0 - 0.2 * (pwfa / pr_v) - 0.8 * ((pwfa / pr_v) ** 2))
                    jv = 1.8 * qmax / pr_v
                else:
                    jv = qt_v / (pr_v - pwf_v) if pwf_v >= pbe else qt_v / ((pr_v - pbe) + (pbe / 1.8) * (1.0 - 0.2 * (pwf_v / pbe) - 0.8 * ((pwf_v / pbe) ** 2)))
                    qb = jv * (pr_v - pbe)
                    qmax = qb + jv * pbe / 1.8
                    qa = np.where(pwfa >= pbe, jv * (pr_v - pwfa), qb + (jv * pbe / 1.8) * (1.0 - 0.2 * (pwfa / pbe) - 0.8 * ((pwfa / pbe) ** 2)))
                show_metrics([("AOF", f"{qmax:,.0f}", "STB/D", COLORS["green"]), ("PI (J)", f"{jv:.2f}", "STB/D/psi", COLORS["blue"])])
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=qa, y=pwfa, mode="lines", name="IPR", line=dict(color=COLORS["green"], width=3)))
                fig.add_trace(go.Scatter(x=[qt_v], y=[pwf_v], mode="markers", name="Test", marker=dict(color=COLORS["rose"], size=11)))
                fig.update_xaxes(title_text="Rate (STB/D)"); fig.update_yaxes(title_text="Pwf (psi)")
                plotly_chart(fig, 350)

    # --- Sub-tab 4.3: Joshi Horizontal & Radial Darcy ---
    with t_hor:
        with st.expander(L("Horizontal-well productivity · Joshi (rw = 0.328 ft)", "إنتاجية البئر الأفقي · جوشي"), expanded=True):
            c = st.columns(4)
            kh_j = c[0].number_input("kh (md)", value=None, min_value=0.001, placeholder="50", key="j_kh")
            kv_j = c[1].number_input("kv (md)", value=None, min_value=0.001, placeholder="5", key="j_kv")
            h_j = c[2].number_input("h (ft)", value=None, min_value=1.0, placeholder="40", key="j_h")
            L_j = c[3].number_input("L (ft)", value=None, min_value=10.0, placeholder="2000", key="j_l")
            c2 = st.columns(4)
            re_j = c2[0].number_input("re (ft)", value=None, min_value=10.0, placeholder="1500", key="j_re")
            mu_j = c2[1].number_input("μo (cP)", value=None, min_value=0.01, placeholder="1.2", key="j_mu")
            bo_j = c2[2].number_input("Bo (rb/STB)", value=None, min_value=0.5, placeholder="1.15", key="j_bo")
            dp_j = c2[3].number_input("ΔP (psi)", value=None, min_value=1.0, placeholder="500", key="j_dp")
            if run_module("joshi_v2", L("Calculate Joshi horizontal rate", "حساب إنتاجية جوشي")):
                if check_required({"kh": kh_j, "kv": kv_j, "h": h_j, "L": L_j, "re": re_j, "μo": mu_j, "Bo": bo_j, "ΔP": dp_j}):
                    if L_j >= 2.0 * re_j:
                        st.error(L("Horizontal length L must be < 2 × re.", "يجب أن يكون L أقل من 2 × re."))
                    else:
                        rw_j = 0.328
                        beta = np.sqrt(kh_j / kv_j)
                        aj = (L_j / 2.0) * ((0.5 + np.sqrt(0.25 + (2.0 * re_j / L_j) ** 4)) ** 0.5)
                        # Joshi (1988): ln[(a+sqrt(a²-(L/2)²))/(L/2)] + (β·h/L)·ln[β·h / (rw·(β+1))]
                        den = np.log((aj + np.sqrt(aj ** 2 - (L_j / 2.0) ** 2)) / (L_j / 2.0)) + (beta * h_j / L_j) * np.log((beta * h_j) / (rw_j * (beta + 1.0)))
                        qh = (7.08e-3 * kh_j * h_j * dp_j) / (mu_j * bo_j * den)
                        qv = (7.08e-3 * kh_j * h_j * dp_j) / (mu_j * bo_j * np.log(re_j / rw_j))
                        show_metrics([(L("Horizontal Qh", "الأفقي Qh"), f"{qh:,.0f}", "STB/D", COLORS["blue"]), (L("Vertical Qv", "الرأسي Qv"), f"{qv:,.0f}", "STB/D", COLORS["violet"]), (L("Gain", "المضاعفة"), f"{qh/qv:.2f}×", "", COLORS["green"])])

        with st.expander(L("Radial flow · Darcy (PSS, rw = 0.328 ft)", "الجريان الشعاعي · دارسي")):
            c = st.columns(4)
            k_d = c[0].number_input("k (md)", value=None, min_value=0.001, placeholder="50", key="d_k")
            h_d = c[1].number_input("h (ft)", value=None, min_value=0.5, placeholder="30", key="d_h")
            pr_d = c[2].number_input("Pr (psi)", value=None, min_value=1.0, placeholder="2500", key="d_pr")
            pwf_d = c[3].number_input("Pwf (psi)", value=None, min_value=0.0, placeholder="1500", key="d_pwf")
            c2 = st.columns(4)
            mu_d = c2[0].number_input("μo (cP)", value=None, min_value=0.01, placeholder="1.2", key="d_mu")
            bo_d = c2[1].number_input("Bo (rb/STB)", value=None, min_value=0.5, placeholder="1.15", key="d_bo")
            re_d = c2[2].number_input("re (ft)", value=None, min_value=10.0, placeholder="1490", key="d_re")
            sk_d = c2[3].number_input("Skin s", value=None, placeholder="2.0", key="d_skin")
            if run_module("darcy_v2", L("Calculate Darcy rate", "حساب معدل دارسي")):
                if check_required({"k": k_d, "h": h_d, "Pr": pr_d, "Pwf": pwf_d, "μo": mu_d, "Bo": bo_d, "re": re_d, "s": sk_d}):
                    den = np.log(re_d / 0.328) - 0.75 + sk_d
                    if not (pr_d > pwf_d and den > 0):
                        st.error(L("Check inputs: need Pr > Pwf and ln(re/rw) − 0.75 + s > 0.", "تحقق من المدخلات: يلزم Pr > Pwf وأن يكون ln(re/rw) − 0.75 + s موجباً."))
                    if pr_d > pwf_d and den > 0:
                        show_metrics([(L("Darcy oil rate", "معدل دارسي"), f"{(7.08e-3 * k_d * h_d * (pr_d - pwf_d)) / (mu_d * bo_d * den):,.1f}", "STB/D", COLORS["blue"])])

    # --- Sub-tab 4.4: Gilbert Choke & Turner Gas Unloading ---
    with t_chk:
        with st.expander(L("Wellhead choke · Gilbert / Baxendell / Ros / Achong", "حساب الخانق السطحي · معادلة غيلبرت وأخواتها"), expanded=True):
            c = st.columns(4)
            corr = c[0].selectbox(L("Correlation", "المعادلة"), ["Gilbert (1954)", "Baxendell (1958)", "Ros (1960)", "Achong (1961)"], key="chk_c")
            pwh_k = c[1].number_input("Pwh (psi)", value=None, min_value=1.0, placeholder="500", key="chk_p")
            s_k = c[2].number_input("Choke S (1/64\")", value=None, min_value=1.0, max_value=256.0, placeholder="32", key="chk_s")
            glr_k = c[3].number_input("GLR (scf/STB)", value=None, min_value=1.0, placeholder="500", key="chk_g")
            if run_module("choke_v2", L("Calculate choke rate", "حساب معدل الخانق")):
                if check_required({"Pwh": pwh_k, "S": s_k, "GLR": glr_k}):
                    cc_v, aa_v, bb_v = {"Gilbert (1954)": (10.0, 0.546, 1.89), "Baxendell (1958)": (9.56, 0.546, 1.93), "Ros (1960)": (17.4, 0.500, 2.00), "Achong (1961)": (3.82, 0.650, 1.88)}[corr]
                    ql = (pwh_k * (s_k ** bb_v)) / (cc_v * (glr_k ** aa_v))
                    show_metrics([("Liquid rate qL", f"{ql:,.1f}", "STB/D", COLORS["green"]), ("Choke ID", f"{s_k / 64.0:.3f}", "in", COLORS["blue"])])
                    sr = np.linspace(max(4.0, s_k * 0.4), min(128.0, s_k * 1.6), 35)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=sr, y=(pwh_k * (sr ** bb_v)) / (cc_v * (glr_k ** aa_v)), mode="lines", name=corr, line=dict(color=COLORS["green"], width=2.8)))
                    fig.add_trace(go.Scatter(x=[s_k], y=[ql], mode="markers", name="Current", marker=dict(color=COLORS["rose"], size=11)))
                    fig.update_xaxes(title_text="Choke (1/64\")"); fig.update_yaxes(title_text="qL (STB/D)")
                    plotly_chart(fig, 320)

        with st.expander(L("Gas-well liquid loading · Turner (1969) critical velocity", "تفريغ السوائل في آبار الغاز · معادلة Turner الحرجة"), expanded=True):
            c = st.columns(5)
            p_tu = c[0].number_input("Wellhead / Bottom P (psia)", value=None, min_value=20.0, placeholder="800", key="tu_p")
            t_tu = c[1].number_input("Temperature (°F)", value=None, min_value=40.0, placeholder="120", key="tu_t")
            id_tu = c[2].number_input("Tubing ID (in)", value=None, min_value=1.0, max_value=7.0, placeholder="2.441", key="tu_id")
            yg_tu = c[3].number_input("Gas SG", value=0.65, min_value=0.55, max_value=1.2, key="tu_yg")
            liq_tu = c[4].selectbox(L("Liquid phase", "نوع السائل"), ["Water (σ=60, ρ=67)", "Condensate (σ=20, ρ=45)"], key="tu_liq")
            if run_module("turner_v2", L("Calculate Turner critical gas rate", "حساب معدل الغاز الحرج (Turner)")):
                if check_required({"P": p_tu, "T": t_tu, "Tubing ID": id_tu}):
                    ppc, tpc = gas_pseudocritical_sutton(yg_tu)
                    tr_tu = t_tu + 459.67
                    z_tu = dranchuk_abou_kassem_z(p_tu / ppc, tr_tu / tpc)
                    rho_g = (2.7 * p_tu * yg_tu) / (z_tu * tr_tu)
                    sig_l, rho_l = (60.0, 67.0) if liq_tu.startswith("Water") else (20.0, 45.0)
                    vc = 1.912 * ((sig_l ** 0.25) * (max(rho_l - rho_g, 1.0) ** 0.25)) / (rho_g ** 0.5)
                    area = np.pi * ((id_tu / 12.0) ** 2) / 4.0
                    q_crit = (3.06 * p_tu * vc * area) / (tr_tu * z_tu)
                    show_metrics([
                        (L("Critical velocity vc", "السرعة الحرجة vc"), f"{vc:.2f}", "ft/s", COLORS["amber"]),
                        (L("Min unloading gas rate", "أدنى معدل غاز لتفريغ السائل"), f"{q_crit:.2f}", "MMscf/D", COLORS["green"]),
                        ("Gas Z-factor", f"{z_tu:.3f}", "", COLORS["blue"]),
                    ])

    # --- Sub-tab 4.5: Water Coning & Horner PTA ---
    with t_pta:
        with st.expander(L("Horner pressure build-up test (k & Skin)", "اختبار تراكم الضغط بطريقة هورنر"), expanded=True):
            c = st.columns(5)
            qh = c[0].number_input("q (STB/D)", value=None, min_value=0.1, placeholder="500", key="h_q")
            boh = c[1].number_input("Bo (rb/STB)", value=None, min_value=0.5, placeholder="1.2", key="h_bo")
            muh = c[2].number_input("μ (cP)", value=None, min_value=0.01, placeholder="1.5", key="h_mu")
            hh = c[3].number_input("h (ft)", value=None, min_value=0.5, placeholder="40", key="h_h")
            mh = c[4].number_input("Slope m (psi/cycle)", value=None, min_value=0.01, placeholder="50", key="h_m")
            do_sk = st.checkbox(L("Also calculate Skin (s)", "حساب معامل القشرة Skin أيضاً"), key="h_sk_chk")
            p1h = pw0 = phh = cth = rwh = None
            if do_sk:
                c2 = st.columns(5)
                p1h = c2[0].number_input("P1hr (psi)", value=None, placeholder="2500", key="h_p1")
                pw0 = c2[1].number_input("Pwf@shut-in (psi)", value=None, placeholder="2100", key="h_pw0")
                phh = c2[2].number_input("φ (v/v)", value=None, min_value=0.01, max_value=0.5, placeholder="0.15", key="h_phi")
                cth = c2[3].number_input("ct (1/psi)", value=None, min_value=1e-7, format="%.2e", placeholder="1.5e-5", key="h_ct")
                rwh = c2[4].number_input("rw (ft)", value=0.328, min_value=0.05, key="h_rw")
            if run_module("horner_v2", L("Calculate Horner PTA", "حساب هورنر")):
                req = {"q": qh, "Bo": boh, "μ": muh, "h": hh, "m": mh}
                if do_sk: req.update({"P1hr": p1h, "Pwf": pw0, "φ": phh, "ct": cth, "rw": rwh})
                if check_required(req):
                    kv = (162.6 * qh * boh * muh) / (abs(mh) * hh)
                    ms = [(L("Permeability k", "النفاذية k"), f"{kv:.2f}", "md", COLORS["green"])]
                    if do_sk:
                        skv = 1.151 * (((p1h - pw0) / abs(mh)) - np.log10(kv / (phh * muh * cth * (rwh ** 2))) + 3.23)
                        ms += [("Skin s", f"{skv:.2f}", "", COLORS["amber"]), ("ΔP skin", f"{0.869 * abs(mh) * skv:.1f}", "psi", COLORS["rose"])]
                    show_metrics(ms)

        with st.expander(L("Water coning · Meyer & Garder critical rate", "التكوّن المخروطي للماء · معدل الإنتاج الحرج")):
            c = st.columns(3)
            kw = c[0].number_input("ko (md)", value=None, min_value=0.01, placeholder="50", key="c_kh")
            hw = c[1].number_input("h (ft)", value=None, min_value=1.0, placeholder="50", key="c_h")
            hpw = c[2].number_input("hp (ft)", value=None, min_value=0.5, placeholder="20", key="c_hp")
            c2 = st.columns(4)
            dr = c2[0].number_input("Δρ (g/cc)", value=None, min_value=0.01, placeholder="0.25", key="c_sg")
            muw = c2[1].number_input("μo (cP)", value=None, min_value=0.01, placeholder="1.2", key="c_mu")
            bow = c2[2].number_input("Bo (rb/STB)", value=None, min_value=0.5, placeholder="1.15", key="c_bo")
            re_cn = c2[3].number_input("re (ft)", value=1000.0, min_value=10.0, key="c_re")
            if run_module("coning_v2", L("Calculate critical rate", "حساب المعدل الحرج")):
                if hpw is not None and hw is not None and hpw >= hw:
                    st.error(L("Perforated interval hp must be less than h.", "يجب أن يكون hp (الفترة المثقبة) أقل من h."))
                if check_required({"ko": kw, "h": hw, "hp": hpw, "Δρ": dr, "μo": muw, "Bo": bow}) and hpw < hw:
                    qc = (0.001535 * kw * dr * (hw ** 2 - hpw ** 2)) / (muw * bow * np.log(re_cn / 0.328))
                    show_metrics([(L("Critical oil rate Qc", "المعدل الحرج Qc"), f"{qc:,.1f}", "STB/D", COLORS["amber"])])

# =============================================================================
# WORKSPACE 05 — RESERVES & MATERIAL BALANCE (MBAL & Volumetrics Scope)
# =============================================================================
elif active_ws == "ws_res":
    section_header(
        "05", L("Reserves & Material Balance", "تقدير الاحتياطي والموازنة المادية"),
        L("Monte Carlo volumetric OOIP, Havlena–Odeh oil material balance with drive indices, gas P/Z material balance, GIIP, and API/SG conversions.", "محاكاة مونت كارلو للزيت الأصلي، الموازنة المادية للزيت (Havlena–Odeh) ومؤشرات آلية الدفع، موازنة الغاز P/Z، وGIIP."),
        L("MBAL & Volumetrics Workspace", "نطاق الاحتياطي والموازنة المادية"),
        L("Dynamic + Static OOIP", "تقدير ديناميكي وستاتيكي"),
    )
    if st.session_state.pop("petro_applied_notice", False):
        st.success(L("Synced Petrophysics Pay (Net Pay, PHIE, Sw) pre-filled into Monte Carlo!", "تمت تعبئة متوسطات Pay من البتروفيزياء في مونت كارلو بنجاح!"))

    t_mc, t_mbal, t_gas, t_api = st.tabs([
        L("Monte Carlo OOIP", "مونت كارلو OOIP"),
        L("Oil Material Balance (Havlena–Odeh)", "الموازنة المادية للزيت (Havlena–Odeh)"),
        L("Gas P/Z & GIIP", "موازنة الغاز P/Z وGIIP"),
        L("API ↔ Specific Gravity", "تحويل API ↔ SG"),
    ])

    # --- Sub-tab 5.1: Monte Carlo OOIP ---
    with t_mc:
        groups = [
            ("area", L("Drainage area (acres)", "المساحة (فدان)"), ("100", "250", "400")),
            ("thick", L("Net pay (ft)", "صافي السماكة (قدم)"), ("30", "50", "80")),
            ("poro", L("Porosity (%)", "المسامية (%)"), ("10", "15", "20")),
            ("sw", L("Water sat. (%)", "التشبع المائي (%)"), ("15", "20", "25")),
            ("boi", L("Initial Boi (rb/STB)", "Boi الابتدائي"), ("1.15", "1.20", "1.25")),
        ]
        dists = {}
        for rs in range(0, 5, 3):
            cols = st.columns(3)
            for col, (k, lbl, ph) in zip(cols, groups[rs:rs + 3]):
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{escape(lbl)}**")
                        lo = st.number_input(L("Min", "الأدنى"), value=None, min_value=0.0, step=0.01 if k == "boi" else 1.0, placeholder=ph[0], key=f"mc_{k}_min")
                        md = st.number_input(L("Most likely", "الأرجح"), value=None, min_value=0.0, step=0.01 if k == "boi" else 1.0, placeholder=ph[1], key=f"mc_{k}_mode")
                        hi = st.number_input(L("Max", "الأعلى"), value=None, min_value=0.0, step=0.01 if k == "boi" else 1.0, placeholder=ph[2], key=f"mc_{k}_max")
                        dists[k] = (lo, md, hi)
        if run_module("mc_v2", L("Run 10,000-iteration Monte Carlo", "تشغيل محاكاة مونت كارلو (10,000 دورة)")):
            req = {f"{k}({t})": v for k, vs in dists.items() for t, v in zip(["Min", "Mode", "Max"], vs)}
            if check_required(req):
                if not all(a <= b <= c for a, b, c in dists.values()) or dists["boi"][0] <= 0 or dists["sw"][2] >= 100 or dists["poro"][2] > 100:
                    st.error(L("Verify Min ≤ Mode ≤ Max and physical bounds (Boi > 0, φ ≤ 100%, Sw < 100%).", "تحقق من Min ≤ Mode ≤ Max والحدود الفيزيائية."))
                else:
                    ooip = run_mc_simulation(dists["area"], dists["thick"], dists["poro"], dists["sw"], dists["boi"])
                    p90, p50, p10 = np.percentile(ooip, [10, 50, 90])
                    show_metrics([
                        (L("P90 · Low case", "P90 · الحالة المتحفظة"), f"{p90/1e6:.2f}", "MMSTB", COLORS["amber"]),
                        (L("P50 · Mid case", "P50 · الحالة الوسطى"), f"{p50/1e6:.2f}", "MMSTB", COLORS["green"]),
                        (L("P10 · High case", "P10 · الحالة المتفائلة"), f"{p10/1e6:.2f}", "MMSTB", COLORS["blue"]),
                        (L("Mean", "المتوسط"), f"{np.mean(ooip)/1e6:.2f}", "MMSTB", COLORS["violet"]),
                    ])
                    st.caption(L("Results are OOIP (in-place volumes), not reserves. P90 = value exceeded with 90% probability.", "النتائج هي OOIP (حجم في المكان) وليست احتياطياً. P90 = القيمة التي يتم تجاوزها باحتمال 90%."))
                    record_summary("05 · Monte Carlo OOIP", {"P90 (low)": f"{p90/1e6:.2f} MMSTB", "P50 (mid)": f"{p50/1e6:.2f} MMSTB", "P10 (high)": f"{p10/1e6:.2f} MMSTB"})
                    fig = go.Figure(go.Histogram(x=ooip / 1e6, nbinsx=50, marker_color=COLORS["teal"], opacity=0.82))
                    for val, nm, cl in [(p90, "P90", COLORS["amber"]), (p50, "P50", COLORS["green"]), (p10, "P10", COLORS["blue"])]:
                        fig.add_vline(x=val / 1e6, line_dash="dash", line_color=cl, annotation_text=nm)
                    fig.update_xaxes(title_text="OOIP (MMSTB)"); fig.update_yaxes(title_text=L("Frequency", "التكرار"))
                    plotly_chart(fig, 410)

    # --- Sub-tab 5.2: Oil Material Balance (Havlena–Odeh + Drive Indices) ---
    with t_mbal:
        st.caption(L("Straight-line Havlena–Odeh plot (F vs. Et). Slope = Dynamic OOIP (N). Upward curvature indicates active aquifer support.", "مخطط Havlena–Odeh الخطي (F مقابل Et). الميل = OOIP الديناميكي، والانحناء للأعلى يشير إلى دفع مائي نشط."))
        i1, i2, i3, i4, i5 = st.columns(5)
        pi_mb = i1.number_input("Pi (psia)", value=3500.0, min_value=50.0, key="mb_pi")
        boi_mb = i2.number_input("Boi (rb/STB)", value=1.250, min_value=0.8, format="%.3f", key="mb_boi")
        rsi_mb = i3.number_input("Rsi (scf/STB)", value=600.0, min_value=0.0, key="mb_rsi")
        bgi_mb = i4.number_input("Bgi (rb/scf)", value=0.00085, min_value=1e-5, format="%.5f", key="mb_bgi")
        m_mb = i5.number_input("Gas cap m", value=0.0, min_value=0.0, step=0.1, key="mb_m")
        j1, j2, j3, j4 = st.columns(4)
        cw_mb = j1.number_input("cw (1/psi)", value=3.0e-6, format="%.1e", key="mb_cw")
        cf_mb = j2.number_input("cf (1/psi)", value=4.0e-6, format="%.1e", key="mb_cf")
        swi_mb = j3.number_input("Swi (v/v)", value=0.22, min_value=0.01, max_value=0.8, key="mb_swi")
        bw_mb = j4.number_input("Bw (rb/STB)", value=1.02, min_value=0.9, max_value=1.3, step=0.01, key="mb_bw")

        mb_init = pd.DataFrame({
            "P (psia)": [3100.0, 2700.0, 2300.0, 1950.0],
            "Np (MMSTB)": [2.1, 4.8, 8.2, 11.6],
            "Rp (scf/STB)": [620.0, 740.0, 920.0, 1180.0],
            "Wp (MMSTB)": [0.05, 0.25, 0.80, 1.75],
            "Bo (rb/STB)": [1.235, 1.210, 1.182, 1.155],
            "Rs (scf/STB)": [545.0, 465.0, 385.0, 315.0],
            "Bg (rb/scf)": [0.00095, 0.00110, 0.00130, 0.00155],
        })
        mb_ed = st.data_editor(mb_init, num_rows="dynamic", key="mb_tbl", width="stretch")
        if run_module("mbal_v2", L("Run Havlena–Odeh Material Balance", "تشغيل الموازنة المادية (Havlena–Odeh)")):
            mb = mb_ed.apply(pd.to_numeric, errors="coerce").dropna()
            if len(mb) < 2:
                st.warning(L("Enter at least 2 complete pressure-production rows.", "أدخل صفين مكتملين على الأقل."))
            else:
                dp = np.maximum(pi_mb - mb["P (psia)"].values, 0.0)
                F = mb["Np (MMSTB)"].values * (mb["Bo (rb/STB)"].values + (mb["Rp (scf/STB)"].values - mb["Rs (scf/STB)"].values) * mb["Bg (rb/scf)"].values) + mb["Wp (MMSTB)"].values * bw_mb
                Eo = (mb["Bo (rb/STB)"].values - boi_mb) + (rsi_mb - mb["Rs (scf/STB)"].values) * mb["Bg (rb/scf)"].values
                Eg = boi_mb * ((mb["Bg (rb/scf)"].values / bgi_mb) - 1.0)
                Efw = (1.0 + m_mb) * boi_mb * ((cw_mb * swi_mb + cf_mb) / (1.0 - swi_mb)) * dp
                Et = Eo + m_mb * Eg + Efw
                valid_mb = Et > 1e-9
                if valid_mb.sum() < 2:
                    st.error(L("Total expansion Et must be positive.", "يجب أن يكون التمدد الكلي Et موجباً."))
                else:
                    # Origin-forced slope N = sum(F*Et)/sum(Et^2)
                    N_dyn = float(np.sum(F[valid_mb] * Et[valid_mb]) / np.sum(Et[valid_mb] ** 2))
                    ddi = float(np.clip((N_dyn * Eo[-1]) / F[-1], 0.0, 1.0))
                    sdi = float(np.clip((N_dyn * m_mb * Eg[-1]) / F[-1], 0.0, 1.0))
                    cdi = float(np.clip((N_dyn * Efw[-1]) / F[-1], 0.0, 1.0))
                    wdi = max(0.0, 1.0 - (ddi + sdi + cdi))
                    tot_i = ddi + sdi + cdi + wdi
                    ddi, sdi, cdi, wdi = ddi / tot_i, sdi / tot_i, cdi / tot_i, wdi / tot_i

                    show_metrics([
                        (L("Dynamic OOIP (N)", "الزيت الأصلي الديناميكي N"), f"{N_dyn:,.2f}", "MMSTB", COLORS["green"]),
                        ("Depletion (DDI)", f"{ddi*100:.1f}", "%", COLORS["amber"]),
                        ("Gas Cap (SDI)", f"{sdi*100:.1f}", "%", COLORS["rose"]),
                        ("Compaction (CDI)", f"{cdi*100:.1f}", "%", COLORS["violet"]),
                        ("Water Drive (WDI, residual)", f"{wdi*100:.1f}", "%", COLORS["blue"]),
                    ])
                    st.caption(L("N is fitted assuming no aquifer, so WDI is the residual (1 − DDI − SDI − CDI), not an independent aquifer calculation.", "قيمة N محسوبة بافتراض عدم وجود aquifer، لذلك WDI هو الباقي (1 − DDI − SDI − CDI) وليس حساباً مستقلاً للدفع المائي."))
                    record_summary("05 · Oil Material Balance", {"Dynamic OOIP (N)": f"{N_dyn:,.2f} MMSTB", "Dominant Drive": max([("Depletion", ddi), ("Gas Cap", sdi), ("Compaction", cdi), ("Water", wdi)], key=lambda x: x[1])[0]})
                    c_l, c_r = st.columns([3, 2])
                    with c_l:
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=Et[valid_mb], y=F[valid_mb], mode="markers+lines", name="Data (F vs Et)", marker=dict(size=9, color=COLORS["blue"])))
                        x_et = np.linspace(0, float(np.max(Et[valid_mb])) * 1.05, 25)
                        fig.add_trace(go.Scatter(x=x_et, y=N_dyn * x_et, mode="lines", name=f"Slope N = {N_dyn:.2f} MMSTB", line=dict(dash="dash", color=COLORS["green"], width=2.5)))
                        fig.update_xaxes(title_text="Total Expansion Et (rb/STB)")
                        fig.update_yaxes(title_text="Underground Withdrawal F (MMrb)")
                        fig.update_layout(title="Havlena–Odeh Straight-Line Plot")
                        plotly_chart(fig, 390)
                    with c_r:
                        fig_di = go.Figure(go.Bar(x=["DDI", "SDI", "CDI", "WDI"], y=[ddi * 100, sdi * 100, cdi * 100, wdi * 100], marker_color=[COLORS["amber"], COLORS["rose"], COLORS["violet"], COLORS["blue"]]))
                        fig_di.update_yaxes(title_text="Drive Index (%)", range=[0, 105])
                        fig_di.update_layout(title=L("Reservoir Drive Indices", "مؤشرات آلية الدفع المكمني"))
                        plotly_chart(fig_di, 390)

    # --- Sub-tab 5.3: Gas P/Z & GIIP ---
    with t_gas:
        with st.expander(L("Gas material balance · P/Z", "الموازنة الحجمية للغاز · P/Z"), expanded=True):
            pz_ed = st.data_editor(pd.DataFrame({"Pressure (psi)": pd.Series([None, None, None], dtype="float64"), "Z-factor": pd.Series([None, None, None], dtype="float64"), "Gp (BSCF)": pd.Series([None, None, None], dtype="float64")}), num_rows="dynamic", key="pz_v2", width="stretch")
            if run_module("pz_v2", L("Calculate OGIP (P/Z)", "حساب OGIP بطريقة P/Z")):
                pz = pz_ed.apply(pd.to_numeric, errors="coerce").dropna()
                if len(pz) >= 2 and pz["Gp (BSCF)"].nunique() >= 2 and (pz["Z-factor"] > 0).all():
                    sl, ic = np.polyfit(pz["Gp (BSCF)"].values, pz["Pressure (psi)"].values / pz["Z-factor"].values, 1)
                    if sl < 0:
                        ogip = -ic / sl
                        show_metrics([("OGIP", f"{ogip:,.2f}", "BSCF", COLORS["green"])])
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=pz["Gp (BSCF)"], y=pz["Pressure (psi)"] / pz["Z-factor"], mode="markers", name="P/Z", marker=dict(size=10, color=COLORS["rose"])))
                        xl = np.linspace(0, ogip, 25)
                        fig.add_trace(go.Scatter(x=xl, y=sl * xl + ic, mode="lines", name="Trend", line=dict(dash="dash", color=COLORS["blue"])))
                        fig.update_xaxes(title_text="Gp (BSCF)"); fig.update_yaxes(title_text="P/Z (psi)")
                        plotly_chart(fig, 360)
                    else:
                        st.error(L("P/Z slope must be negative.", "يجب أن يكون ميل P/Z سالباً."))
                else:
                    st.warning(L("Enter at least 2 valid rows with positive Z and distinct Gp.", "أدخل صفين صالحين على الأقل."))

        with st.expander(L("Volumetric Gas Initially In Place (GIIP)", "حساب الغاز الأصلي الحجمي (GIIP)")):
            c = st.columns(5)
            ag = c[0].number_input("Area (acres)", value=None, min_value=0.1, placeholder="640", key="g_a")
            hg = c[1].number_input("h (ft)", value=None, min_value=0.1, placeholder="50", key="g_h")
            pg = c[2].number_input("φ (%)", value=None, min_value=0.1, max_value=50.0, placeholder="15", key="g_p")
            swg = c[3].number_input("Sw (%)", value=None, min_value=0.0, max_value=99.0, placeholder="20", key="g_sw")
            bgi = c[4].number_input("Bgi (rcf/scf)", value=None, min_value=0.0001, format="%.5f", placeholder="0.00500", key="g_bgi")
            if run_module("giip_v2", L("Calculate GIIP", "حساب GIIP")):
                if check_required({"Area": ag, "h": hg, "φ": pg, "Sw": swg, "Bgi": bgi}):
                    show_metrics([("GIIP", f"{43560.0 * ag * hg * (pg / 100.0) * (1.0 - swg / 100.0) / bgi / 1e9:,.2f}", "BSCF", COLORS["violet"])])

    # --- Sub-tab 5.4: API <-> Specific Gravity ---
    with t_api:
        dr = st.radio(L("Direction", "الاتجاه"), ["API → SG", "SG → API"], horizontal=True, key="api_dir_v2")
        if dr == "API → SG":
            av = st.number_input("°API", value=None, min_value=1.0, max_value=100.0, placeholder="35.0", key="api_v2")
            if run_module("api1_v2", L("Convert", "تحويل")) and check_required({"API": av}):
                sg = 141.5 / (131.5 + av)
                show_metrics([("Specific Gravity", f"{sg:.4f}", "", COLORS["blue"]), ("Density", f"{sg * 62.4:.2f}", "lb/ft³", COLORS["amber"])])
        else:
            sv = st.number_input("SG (water=1)", value=None, min_value=0.5, max_value=1.1, step=0.01, placeholder="0.85", key="sg_v2")
            if run_module("api2_v2", L("Convert", "تحويل")) and check_required({"SG": sv}):
                show_metrics([("°API", f"{(141.5 / sv) - 131.5:.2f}", "°API", COLORS["green"]), ("Density", f"{sv * 62.4:.2f}", "lb/ft³", COLORS["amber"])])

# =============================================================================
# WORKSPACE 06 — EXECUTIVE SUMMARY & PRINTABLE REPORT
# =============================================================================
elif active_ws == "ws_summary":
    section_header(
        "06", L("Executive Engineering Summary", "الملخص الهندسي التنفيذي"),
        L("Live consolidated summary of all calculations performed during this session. Download as printable HTML (Save as PDF from browser).", "ملخص موحّد ومباشر لجميع النتائج التي حسبتها خلال هذه الجلسة، قابل للتنزيل والطباعة كملف PDF."),
        L("Consolidated Field / Well Report", "تقرير الحقل / البئر الموحّد"),
        L("Print Ready", "جاهز للطباعة"),
    )
    summary = st.session_state.get("exec_summary", {})
    if not summary:
        empty_state(L("No calculations recorded yet", "لم تُسجَّل نتائج بعد"), L("Run any module in Workspaces 01–05 and its key metrics will automatically populate here.", "شغّل أي أداة في الوحدات 01–05 وستظهر خلاصة نتائجها تلقائياً هنا."))
    else:
        html_blocks = []
        for sec, kv in summary.items():
            subsection(sec)
            df_s = pd.DataFrame([{"Parameter": k, "Value": v} for k, v in kv.items()])
            st.dataframe(df_s, width="stretch", hide_index=True)
            rows_h = "".join(f"<tr><td>{escape(k)}</td><td><strong>{escape(str(v))}</strong></td></tr>" for k, v in kv.items())
            html_blocks.append(f"<h2>{escape(sec)}</h2><table>{rows_h}</table>")

        report_html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Sirte Reservoir Atlas Report</title>
<style>body{{font-family:Inter,Arial,sans-serif;max-width:900px;margin:32px auto;color:#14243a;padding:0 20px;}}
h1{{border-bottom:2px solid #2458b8;padding-bottom:10px;}}h2{{color:#2458b8;margin-top:26px;font-size:16px;}}
table{{width:100%;border-collapse:collapse;margin-top:8px;}}td{{border:1px solid #d5dfec;padding:8px 12px;font-size:13px;}}
td:first-child{{width:42%;background:#f4f7fb;color:#42556e;}}footer{{margin-top:40px;font-size:12px;color:#6e8097;text-align:center;border-top:1px solid #d5dfec;padding-top:14px;}}</style></head>
<body><h1>Sirte Reservoir Atlas V2.0 — Engineering Summary</h1>
<p><strong>{escape(report_tag)}</strong> · Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}</p>
{''.join(html_blocks)}
<footer>Sirte Oil Company · Reservoir Engineering Department · Developed by NASR BALASH · Technical Review: Mohsen Ali</footer></body></html>"""

        c1, c2 = st.columns(2)
        with c1:
            download_text(L("Download Printable Report (HTML → PDF)", "تنزيل التقرير القابل للطباعة (HTML → PDF)"), report_html, f"Sirte_Report_{field_name or 'Project'}.html", "rep_html", mime="text/html")
        with c2:
            if st.button(L("Clear session summary", "مسح الملخص الحالي"), key="clr_sum", width="stretch"):
                st.session_state["exec_summary"] = {}
                st.rerun()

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
