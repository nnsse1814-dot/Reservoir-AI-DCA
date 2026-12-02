import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image
import base64
import os

# Optional petrophysics libraries
try:
    from petrolib.workflow import Quanti  # noqa: F401
    import lasio
    PETROLIB_AVAILABLE = True
except ImportError:
    PETROLIB_AVAILABLE = False

# Optional OpenAI client for live LLM assistant if API key is supplied
try:
    from openai import OpenAI
    OPENAI_SDK_AVAILABLE = True
except ImportError:
    OPENAI_SDK_AVAILABLE = False

# ================= 1. PAGE CONFIG & MODERN AI UI =================
st.set_page_config(
    page_title="Sirte Reservoir Platform | AI Suite",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded"
)

def get_base64_image(image_path):
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except Exception:
        return ""

logo_b64 = get_base64_image("logo.png")
header_logo_html = (
    f'<img src="data:image/png;base64,{logo_b64}" width="44" '
    f'style="border-radius:10px;vertical-align:middle;margin-right:12px;'
    f'box-shadow:0 4px 14px rgba(14,165,233,0.35);">'
    if logo_b64 else '<span style="font-size:30px;margin-right:10px;">🛢️</span>'
)
footer_logo_html = (
    f'<img src="data:image/png;base64,{logo_b64}" width="18" '
    f'style="vertical-align:middle;margin-right:6px;border-radius:4px;">'
    if logo_b64 else "🛢️"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

code, pre, .mono-val {
    font-family: 'JetBrains Mono', monospace;
}

footer { visibility: hidden; }

.ai-hero {
    background: radial-gradient(circle at 15% 20%, rgba(14, 165, 233, 0.24), transparent 45%),
                radial-gradient(circle at 85% 80%, rgba(16, 185, 129, 0.18), transparent 45%),
                linear-gradient(135deg, #070d19 0%, #0f1c2e 55%, #132942 100%);
    border: 1px solid rgba(125, 211, 252, 0.22);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 20px;
    box-shadow: 0 14px 34px rgba(0, 0, 0, 0.35);
}

.ai-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(14, 165, 233, 0.16);
    border: 1px solid rgba(56, 189, 248, 0.45);
    color: #7dd3fc;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.6px;
    padding: 4px 12px;
    border-radius: 999px;
    margin-bottom: 10px;
}

.kpi-card {
    background: linear-gradient(180deg, rgba(30, 41, 59, 0.72) 0%, rgba(15, 23, 42, 0.85) 100%);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-top: 3px solid var(--accent, #38bdf8);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 12px;
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.kpi-card:hover {
    transform: translateY(-2px);
    border-color: rgba(148, 163, 184, 0.38);
}

.kpi-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.7px;
    text-transform: uppercase;
    color: #94a3b8;
    margin: 0 0 6px 0;
}

.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 24px;
    font-weight: 700;
    color: #f8fafc;
    margin: 0;
}

.kpi-unit {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 12px;
    font-weight: 600;
    color: var(--accent, #38bdf8);
    margin-left: 4px;
}

.ai-insight-box {
    background: linear-gradient(90deg, rgba(14, 165, 233, 0.12) 0%, rgba(16, 185, 129, 0.08) 100%);
    border-left: 4px solid #38bdf8;
    border-radius: 10px;
    padding: 14px 18px;
    margin: 12px 0 18px 0;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: rgba(15, 23, 42, 0.55);
    padding: 6px;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.15);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 10px 16px;
    font-weight: 600;
    font-size: 13px;
}

.stButton > button {
    background: linear-gradient(90deg, #0284c7 0%, #2563eb 100%);
    color: #ffffff;
    border: none;
    border-radius: 9px;
    padding: 10px 18px;
    font-weight: 700;
    width: 100%;
    box-shadow: 0 6px 16px rgba(2, 132, 199, 0.28);
    transition: all 0.2s ease;
}

.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 22px rgba(37, 99, 235, 0.42);
    color: #ffffff;
}
</style>
""", unsafe_allow_html=True)

def metric_card(title, value, unit="", border_color="#38bdf8"):
    return f"""
    <div class="kpi-card" style="--accent:{border_color};">
        <p class="kpi-label">{title}</p>
        <p class="kpi-value">{value}<span class="kpi-unit">{unit}</span></p>
    </div>
    """

def top_metric_pvt(title, value, unit=""):
    return f"""
    <div class="kpi-card" style="--accent:#f59e0b;">
        <p class="kpi-label">{title}</p>
        <p class="kpi-value" style="color:#fbbf24;">{value}<span class="kpi-unit">{unit}</span></p>
    </div>
    """

def format_plot_pvt(fig, title, y_title):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#f1f5f9")),
        xaxis_title="Pressure, psi",
        yaxis_title=y_title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
        margin=dict(l=45, r=20, t=42, b=38),
        height=310,
        font=dict(color="#cbd5e1"),
        xaxis=dict(gridcolor="rgba(148,163,184,0.14)", zeroline=False),
        yaxis=dict(gridcolor="rgba(148,163,184,0.14)", zeroline=False)
    )
    return fig

# ================= 2. EXACT RESERVOIR EQUATIONS =================
def arps_equation(t, qi, b, di):
    b = max(b, 0.001)
    return qi / ((1 + b * di * t) ** (1 / b))

def compute_standing_pvt(p_res, t_res, api, rsi, yg, p_max_plot=None):
    a = 0.00091 * t_res - 0.0125 * api
    pb = 18.2 * (((rsi / yg) ** 0.83) * (10 ** a) - 1.4)

    sg_o = 141.5 / (131.5 + api)
    bo_pb = 0.9759 + 0.00012 * (rsi * ((yg / sg_o) ** 0.5) + 1.25 * t_res) ** 1.2

    x_vis = (t_res ** -1.163) * np.exp(6.9824 - 0.04658 * api)
    mu_od = (10 ** x_vis) - 1
    A_vis = 10.715 * (rsi + 100) ** -0.515
    B_vis = 5.44 * (rsi + 150) ** -0.338
    mu_ob = A_vis * (mu_od ** B_vis)

    p_pr_res = p_res / (709.6 - 58.7 * yg)
    t_pr = (t_res + 460) / (170.5 + 307.3 * yg)
    z_res = 1 - (3.53 * p_pr_res) / (10 ** (0.9813 * t_pr)) + (0.274 * p_pr_res ** 2) / (10 ** (0.8157 * t_pr))

    upper_p = p_max_plot if p_max_plot is not None else max(p_res, pb + 500, 100.0)
    p_arr = np.linspace(15, upper_p, 40)
    rs_arr, bo_arr, mu_arr, z_arr, bg_arr = [], [], [], [], []
    co = 1.5e-5

    for p in p_arr:
        if p <= pb:
            inner = max(((p / 18.2) + 1.4) * (10 ** (-a)), 1e-9)
            rs_calc = yg * (inner ** (1 / 0.83))
            bo_calc = 0.9759 + 0.00012 * (rs_calc * ((yg / sg_o) ** 0.5) + 1.25 * t_res) ** 1.2
            mu_calc = A_vis * (mu_od ** B_vis)
        else:
            rs_calc = rsi
            bo_calc = bo_pb * np.exp(-co * (p - pb))
            mu_calc = mu_ob * ((p / max(pb, 1e-6)) ** (1.118 * (max(rs_calc, 1e-6) ** 0.028)))

        p_pr = p / (709.6 - 58.7 * yg)
        z_calc = abs(1 - (3.53 * p_pr) / (10 ** (0.9813 * t_pr)) + (0.274 * p_pr ** 2) / (10 ** (0.8157 * t_pr)))
        bg_calc = 0.02827 * z_calc * (t_res + 460) / p

        rs_arr.append(rs_calc)
        bo_arr.append(bo_calc)
        mu_arr.append(mu_calc)
        z_arr.append(z_calc)
        bg_arr.append(bg_calc)

    summary = {
        "pb": pb,
        "bo_pb": bo_pb,
        "mu_ob": mu_ob,
        "z_res": abs(z_res),
        "sg_o": sg_o
    }
    curves = {
        "p": p_arr,
        "rs": np.array(rs_arr),
        "bo": np.array(bo_arr),
        "mu": np.array(mu_arr),
        "z": np.array(z_arr),
        "bg": np.array(bg_arr)
    }
    return summary, curves

def compute_corey_relperm(swc, sor, nw, no, n_pts=30):
    sw_array = np.linspace(swc, 1 - sor, n_pts)
    denom = 1 - swc - sor
    krw_array = 0.3 * (((sw_array - swc) / denom) ** nw)
    kro_array = 0.8 * (((1 - sw_array - sor) / denom) ** no)
    pc_array = np.zeros_like(sw_array)
    return sw_array, krw_array, kro_array, pc_array

# ================= 3. AI ADVISOR ENGINE =================
def ai_reservoir_advisor(context_summary, user_prompt=None, api_key=""):
    """محرك توصيات ذكي يقرأ الحالة الهندسية الحالية ويولّد تشخيصاً فورياً أو يستدعي LLM عند توفر المفتاح."""
    if api_key and OPENAI_SDK_AVAILABLE:
        try:
            client = OpenAI(api_key=api_key)
            sys_msg = (
                "You are a senior reservoir engineer AI advisor at Sirte Oil Company. "
                "Provide concise, technically sharp reservoir engineering diagnostics and actionable recommendations "
                "matching the user's language (Arabic if prompted in Arabic)."
            )
            content = f"Current Engineering State:\n{context_summary}\n\nRequest: {user_prompt or 'Provide an executive technical review and optimization check.'}"
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": content}],
                temperature=0.3,
                max_tokens=450
            )
            return resp.choices[0].message.content
        except Exception as e:
            fallback_note = f"*(تنبيه: تعذر الاتصال بـ OpenAI API ({e}) — تم عرض التشخيص التحليلي الفوري)*\n\n"
            return fallback_note + _rule_based_ai_diagnostic(context_summary)
    return _rule_based_ai_diagnostic(context_summary)

def _rule_based_ai_diagnostic(ctx):
    notes = []
    if "pb" in ctx and "p_res" in ctx:
        if ctx["p_res"] > ctx["pb"]:
            margin = ctx["p_res"] - ctx["pb"]
            notes.append(f"• **حالة المكمن (Undersaturated):** الضغط المكمني ({ctx['p_res']:.0f} psi) أعلى من ضغط التشبع ({ctx['pb']:.0f} psi) بهامش **{margin:.0f} psi**؛ راقب انخفاض الضغط لتجنب تحرير الغاز داخل المكمن مبكراً.")
        else:
            notes.append(f"• **حالة المكمن (Two-Phase / Saturated):** الضغط المكمني ({ctx['p_res']:.0f} psi) عند أو دون ضغط التشبع ({ctx['pb']:.0f} psi)، ما يعني بدء تشكل طور غازي حر وزيادة لزوجة النفط مع هبوط الضغط.")
    if "p90" in ctx and "p50" in ctx and "p10" in ctx:
        spread = ((ctx["p10"] - ctx["p90"]) / max(ctx["p50"], 1e-6)) * 100
        notes.append(f"• **تشتت الحجوم الاحتمالية:** نسبة المدى (`P10 - P90`) إلى `P50` تبلغ **{spread:.1f}%**؛ أي زيادة في دقة المسامية أو السمك المؤثر ستقلص عدم اليقين في تقدير `OOIP`.")
    if "b_opt" in ctx and "di_opt" in ctx:
        regime = "Exponential (b ≈ 0)" if ctx["b_opt"] < 0.05 else ("Hyperbolic (0 < b < 1)" if ctx["b_opt"] < 1 else "Harmonic / High-b (b ≥ 1)")
        notes.append(f"• **نمط التناقص (Arps):** التوافق يشير إلى سلوك **{regime}** (`b = {ctx['b_opt']:.2f}`, `di = {ctx['di_opt']:.3f}/m`)؛ قارن الحد الاقتصادي ({ctx.get('econ_limit', 0):.1f} STB/D) مع معدل الإنتاج الحالي لتقييم جدوى الاستمرار أو التحفيز.")
    if not notes:
        notes.append("• غيّر أي متغير إدخال في التبويبات لمشاهدة التحديث اللحظي للمنحنيات، ثم اطلب من المساعد الذكي تقييم الحالة الهندسية.")
    return "\n".join(notes)

# ================= 4. SMART DATA READERS & QC =================
def smart_read_ofm(uploaded_file):
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        df.dropna(how="all", inplace=True)
        df.dropna(how="all", axis=1, inplace=True)
        df.reset_index(drop=True, inplace=True)

        header_idx = -1
        for i in range(min(15, len(df))):
            row_vals = [str(val).lower() for val in df.iloc[i].values]
            if any(key in val for val in row_vals for key in ["date", "oil", "rate", "qo", "time", "stb"]):
                header_idx = i
                break

        if header_idx != -1:
            df.columns = df.iloc[header_idx]
            df = df.iloc[header_idx + 1:]
            df.reset_index(drop=True, inplace=True)

        df = df.loc[:, df.columns.notna()]
        return df
    except Exception:
        return None

def read_log_data(uploaded_file):
    try:
        file_name = uploaded_file.name.lower()
        if file_name.endswith(".las"):
            bytes_data = uploaded_file.read().decode("utf-8", errors="replace")
            las = lasio.read(bytes_data)
            df = las.df()
            df.reset_index(inplace=True)
            return df
        elif file_name.endswith(".csv"):
            return pd.read_csv(uploaded_file)
        elif file_name.endswith((".xls", ".xlsx")):
            return pd.read_excel(uploaded_file)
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
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df = df.sort_values(date_col).set_index(date_col, drop=False)

    total_days = len(df)
    df["shut_in"] = df[hrs_col] == 0
    df["partial_lt_min"] = (df[hrs_col] > 0) & (df[hrs_col] < min_hrs)
    df["hrs_gt_24"] = df[hrs_col] > max_hrs
    df["neg_volume"] = (df[[oil_col, water_col, gas_col]] < 0).any(axis=1)

    valid_mask = (df[hrs_col] > min_hrs) & (df[oil_col] > 0) & (~df["neg_volume"])
    df_valid = df[valid_mask].copy()

    qc_summary = {
        "Total Calendar Days": total_days,
        "Shut-in Days": int(df["shut_in"].sum()),
        "Partial Days (< 2 hrs)": int(df["partial_lt_min"].sum()),
        "Negative Volumes": int(df["neg_volume"].sum()),
        "Valid Producing Days": len(df_valid)
    }
    return df_valid, qc_summary

def calculate_surveillance_metrics(df, hrs_col, oil_col, water_col, gas_col, roll_window="30D"):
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
    sm = p[["q_o", "q_w", "WC", "WOR", "GOR"]].rolling(roll_window, center=True, min_periods=5).median()
    return p, sm

def create_surveillance_dashboard(p, sm):
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Oil Rate (Normalized)", "Water Cut & WOR", "Gas Oil Ratio (GOR)", "Cumulative Oil (Np)"),
        vertical_spacing=0.15, horizontal_spacing=0.1,
        specs=[[{"secondary_y": False}, {"secondary_y": True}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    fig.add_trace(go.Scatter(x=p.index, y=p["q_o"], mode="markers", name="Daily Oil", marker=dict(color="gray", size=4, opacity=0.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm["q_o"], mode="lines", name="Oil Trend (30d)", line=dict(color="#10b981", width=2.2)), row=1, col=1)
    fig.update_yaxes(type="log", title_text="Oil Rate (STB/D)", row=1, col=1)

    fig.add_trace(go.Scatter(x=p.index, y=p["WC"] * 100, mode="markers", name="Daily WC", marker=dict(color="gray", size=4, opacity=0.5)), row=1, col=2, secondary_y=False)
    fig.add_trace(go.Scatter(x=sm.index, y=sm["WC"] * 100, mode="lines", name="WC Trend (30d)", line=dict(color="#38bdf8", width=2.2)), row=1, col=2, secondary_y=False)
    fig.add_trace(go.Scatter(x=sm.index, y=sm["WOR"], mode="lines", name="WOR Trend", line=dict(color="#f472b6", width=1.6, dash="dash")), row=1, col=2, secondary_y=True)
    fig.update_yaxes(title_text="Water Cut (%)", range=[0, 105], row=1, col=2, secondary_y=False)
    fig.update_yaxes(type="log", title_text="WOR (bbl/STB)", range=[-2, 2], row=1, col=2, secondary_y=True)

    fig.add_trace(go.Scatter(x=p.index, y=p["GOR"], mode="markers", name="Daily GOR", marker=dict(color="gray", size=4, opacity=0.5)), row=2, col=1)
    fig.add_trace(go.Scatter(x=sm.index, y=sm["GOR"], mode="lines", name="GOR Trend (30d)", line=dict(color="#f59e0b", width=2.2)), row=2, col=1)
    outliers = p[p["out_GOR"]]
    fig.add_trace(go.Scatter(x=outliers.index, y=outliers["GOR"], mode="markers", name="GOR Outliers", marker=dict(color="#ef4444", symbol="x", size=6)), row=2, col=1)
    fig.update_yaxes(title_text="GOR (scf/STB)", row=2, col=1)

    fig.add_trace(go.Scatter(x=p.index, y=p["Np"], mode="lines", name="Cumulative Oil", line=dict(color="#38bdf8", width=2.2), fill="tozeroy"), row=2, col=2)
    fig.update_yaxes(title_text="Np (STB)", row=2, col=2)

    fig.update_layout(height=700, template="plotly_dark", hovermode="x unified", title_text="Performance Diagnostics", showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.35)")
    return fig

# ================= 5. HEADER & SIDEBAR =================
st.markdown(f"""
<div class="ai-hero">
    <div class="ai-badge">⚡ REAL-TIME REACTIVE ENGINE + AI RESERVOIR ADVISOR</div>
    <h1 style="color:#f8fafc;margin:0;font-size:32px;font-weight:800;display:flex;align-items:center;">
        {header_logo_html} SIRTE RESERVOIR PLATFORM
    </h1>
    <p style="color:#94a3b8;margin:8px 0 0 0;font-size:15px;">
        Integrated Reservoir Engineering Suite V2.1 — Instant Curve Reactivity, Exact Equations & AI Diagnostics
    </p>
</div>
""", unsafe_allow_html=True)

try:
    logo = Image.open("logo.png")
    st.sidebar.image(logo, width=140)
except Exception:
    pass

st.sidebar.markdown("### 🗂️ Project Explorer")

with st.sidebar.expander("📂 1. Project Setup", expanded=True):
    field_name = st.text_input("Field Name", value="", placeholder="e.g. Al-Khair")
    well_name = st.text_input("Well Name", value="", placeholder="e.g. A7H-LP3D")
    report_tag = (
        f"Field: {field_name} | Well: {well_name}"
        if field_name and well_name else f"{field_name}{well_name}"
        if field_name or well_name else "Project Data"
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
    return df_temp.to_csv(index=False).encode("utf-8")

@st.cache_data
def get_log_template_csv():
    df_temp = pd.DataFrame({
        "DEPTH": [3000.0, 3000.5, 3001.0],
        "GR": [45.2, 46.1, 44.8],
        "RT": [10.5, 11.2, 10.8],
        "RHOB": [2.25, 2.26, 2.24],
        "NPHI": [0.15, 0.14, 0.16]
    })
    return df_temp.to_csv(index=False).encode("utf-8")

with st.sidebar.expander("📂 2. Data Upload", expanded=False):
    st.markdown("<p style='font-size:13px;font-weight:600;'>A. Production Data (OFM)</p>", unsafe_allow_html=True)
    st.download_button("📥 Production Template", data=get_template_csv(), file_name="Production_Template.csv", mime="text/csv")
    prod_file = st.file_uploader("Upload Production CSV/Excel", type=["csv", "xlsx"], key="prod_upload")

    st.markdown("<hr style='margin:10px 0;'>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:13px;font-weight:600;'>B. Well Log Data (LAS/CSV)</p>", unsafe_allow_html=True)
    st.download_button("📥 Log CSV Template", data=get_log_template_csv(), file_name="WellLog_Template.csv", mime="text/csv")
    log_file = st.file_uploader("Upload Well Log File (.las, .csv, .xlsx)", type=["las", "csv", "xlsx"], key="log_upload")

with st.sidebar.expander("📂 3. Economics & Live Reactivity", expanded=True):
    oil_price = st.number_input("Oil Price ($/bbl)", value=65.0, min_value=1.0)
    opex_monthly = st.number_input("Well OPEX ($/month)", value=15000.0, min_value=0.0)
    economic_limit = (opex_monthly / oil_price) / 30.4 if oil_price > 0 else 0.0
    st.markdown(
        f"<p style='color:#fbbf24;font-weight:700;text-align:center;"
        f"background:rgba(245,158,11,0.12);padding:6px;border-radius:6px;'>"
        f"Cut-off: {economic_limit:.1f} STB/D</p>",
        unsafe_allow_html=True
    )

with st.sidebar.expander("🤖 4. AI Copilot Settings", expanded=False):
    env_api = os.getenv("OPENAI_API_KEY", "")
    user_api_key = st.text_input("OpenAI API Key (Optional)", value=env_api, type="password", help="Leave blank for instant built-in AI reservoir diagnostics.")

# Store live engineering state for AI Copilot
if "ai_state" not in st.session_state:
    st.session_state["ai_state"] = {"econ_limit": economic_limit}
else:
    st.session_state["ai_state"]["econ_limit"] = economic_limit

# ================= 6. TABS CONFIGURATION (8 TABS INCLUDING AI COPILOT) =================
tab_qc, tab_petro, tab1, tab2, tab3, tab4, tab5, tab_ai = st.tabs([
    "🔎 Data QC",
    "📑 Petrophysics",
    "📉 AI-DCA",
    "📊 Monte Carlo",
    "🧪 PVT Calculator",
    "〰️ RelPerm",
    "🧮 RE Toolkit",
    "🤖 AI Advisor"
])

# ================= TAB QC =================
with tab_qc:
    if prod_file:
        df_qc = smart_read_ofm(prod_file)
        if df_qc is not None and not df_qc.empty:
            st.markdown(f"#### 🔎 Production Data QC & Surveillance [{report_tag}]")
            st.markdown("<h5 style='color:#38bdf8;font-weight:600;margin-top:10px;'>1. Map OFM Data Columns</h5>", unsafe_allow_html=True)

            cols = ["None"] + list(df_qc.columns)
            t_idx, h_idx, o_idx, w_idx, g_idx = 0, 0, 0, 0, 0
            for i, col in enumerate(df_qc.columns, start=1):
                c_str = str(col).lower()
                if t_idx == 0 and any(x in c_str for x in ["date", "time", "month", "year"]): t_idx = i
                elif h_idx == 0 and any(x in c_str for x in ["hour", "hrs", "on_stream", "uptime", "days"]): h_idx = i
                elif o_idx == 0 and any(x in c_str for x in ["oil", "qo", "bbl", "stb"]): o_idx = i
                elif w_idx == 0 and any(x in c_str for x in ["water", "qw", "wat"]): w_idx = i
                elif g_idx == 0 and any(x in c_str for x in ["gas", "qg", "mcf"]): g_idx = i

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
                            df_process["Assumed_Hrs"] = 24
                            hrs_col = "Assumed_Hrs"
                        if water_col == "None":
                            df_process["Assumed_Water"] = 0
                            water_col = "Assumed_Water"
                        if gas_col == "None":
                            df_process["Assumed_Gas"] = 0
                            gas_col = "Assumed_Gas"

                        df_valid, qc_audit = perform_data_qc(df_process, date_col, hrs_col, oil_col, water_col, gas_col)

                        m1, m2, m3, m4 = st.columns(4)
                        m1.markdown(metric_card("Calendar Days", f"{qc_audit['Total Calendar Days']:,}", "", "#94a3b8"), unsafe_allow_html=True)
                        m2.markdown(metric_card("Shut-in Days", f"{qc_audit['Shut-in Days']:,}", "", "#ef4444"), unsafe_allow_html=True)
                        m3.markdown(metric_card("Filtered Errors", f"{qc_audit['Negative Volumes'] + qc_audit['Partial Days (< 2 hrs)']:,}", "", "#f59e0b"), unsafe_allow_html=True)
                        m4.markdown(metric_card("Valid Days", f"{qc_audit['Valid Producing Days']:,}", "", "#10b981"), unsafe_allow_html=True)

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
    st.markdown(f"#### 📑 Advanced Petrophysics & ML Log Analysis [{report_tag}]")
    if not PETROLIB_AVAILABLE:
        st.error("⚠️ Requirements missing. Please ensure `petrolib`, `lasio`, and `scikit-learn` are installed via requirements.txt.")
    else:
        if log_file:
            las_header_info = {}
            try:
                if log_file.name.lower().endswith(".las"):
                    log_file.seek(0)
                    raw_las = lasio.read(log_file.read().decode("utf-8", errors="replace"))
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
                    with st.expander("📋 Well Header & Curve Metadata (LAS Info)", expanded=False):
                        h_cols = st.columns(3)
                        for idx, (k, v) in enumerate(list(las_header_info.items())[:9]):
                            h_cols[idx % 3].markdown(f"**{k}:** `{v}`")

                st.markdown("<h5 style='color:#38bdf8;font-weight:600;'>1. Curve Mapping</h5>", unsafe_allow_html=True)
                cols_log = ["None"] + list(df_log.columns)
                d_idx, gr_idx, rt_idx, rhob_idx, nphi_idx, dt_idx = 0, 0, 0, 0, 0, 0
                for i, col in enumerate(df_log.columns, start=1):
                    c = str(col).lower()
                    if d_idx == 0 and any(x in c for x in ["dept", "depth", "md", "tvd"]): d_idx = i
                    elif gr_idx == 0 and any(x in c for x in ["gr", "gamma", "sgr", "cgr"]): gr_idx = i
                    elif rt_idx == 0 and any(x in c for x in ["rt", "res", "lld", "ild", "rd", "atr", "deep"]): rt_idx = i
                    elif rhob_idx == 0 and any(x in c for x in ["rhob", "rhoz", "den", "zden", "bden"]): rhob_idx = i
                    elif nphi_idx == 0 and any(x in c for x in ["nphi", "tnph", "neu", "cnc", "npor", "cnl"]): nphi_idx = i
                    elif dt_idx == 0 and any(x in c for x in ["dt", "ac", "sonic", "dtc"]): dt_idx = i

                c1, c2, c3, c4, c5, c6 = st.columns(6)
                depth_col = c1.selectbox("Depth *", cols_log, index=d_idx, key="p_dept")
                gr_col = c2.selectbox("Gamma Ray *", cols_log, index=gr_idx, key="p_gr")
                rt_col = c3.selectbox("Resistivity *", cols_log, index=rt_idx, key="p_rt")
                rhob_col = c4.selectbox("Density (RHOB)", cols_log, index=rhob_idx, key="p_rhob")
                nphi_col = c5.selectbox("Neutron (NPHI)", cols_log, index=nphi_idx, key="p_nphi")
                dt_col = c6.selectbox("Sonic (DT)", cols_log, index=dt_idx, key="p_dt")

                with st.expander("⚙️ 2. Petrophysical Parameters, Archie Constants & Net Pay Cut-offs", expanded=True):
                    p1, p2, p3, p4 = st.columns(4)
                    vsh_method = p1.selectbox("Vshale Method", ["Larionov (Tertiary)", "Larionov (Older Rocks)", "Linear", "Clavier", "Steiber"])
                    por_method = p2.selectbox("Porosity Method", ["Density", "Neutron-Density (RMS)", "Sonic (Wyllie)"])
                    rho_ma = p3.number_input("Matrix Density (g/cc)", value=2.65, step=0.01)
                    rho_fl = p4.number_input("Fluid Density (g/cc)", value=1.00, step=0.05)

                    a1, a2, a3, a4 = st.columns(4)
                    rw_val = a1.number_input("Water Resistivity Rw (ohm.m)", value=0.05, step=0.01, format="%.3f")
                    archie_a = a2.number_input("Tortuosity Factor (a)", value=1.0, step=0.1)
                    archie_m = a3.number_input("Cementation Exponent (m)", value=2.0, step=0.1)
                    archie_n = a4.number_input("Saturation Exponent (n)", value=2.0, step=0.1)

                    cut1, cut2, cut3 = st.columns(3)
                    vsh_cut = cut1.slider("Max Vshale Cut-off", 0.10, 0.80, 0.40, 0.05)
                    por_cut = cut2.slider("Min Porosity Cut-off", 0.03, 0.30, 0.10, 0.01)
                    sw_cut = cut3.slider("Max Sw Cut-off", 0.20, 0.90, 0.50, 0.05)

                sub_eval, sub_xplot, sub_ml = st.tabs([
                    "📊 Formation Evaluation & 5-Track Log",
                    "💠 Lithology Crossplots",
                    "🤖 Machine Learning (Log Prediction & Electrofacies)"
                ])

                df_work = df_log.copy()
                df_work.replace([-999.25, -999, -9999], np.nan, inplace=True)
                if depth_col != "None" and gr_col != "None" and rt_col != "None":
                    for col in [depth_col, gr_col, rt_col, rhob_col, nphi_col, dt_col]:
                        if col != "None" and col in df_work.columns:
                            df_work[col] = pd.to_numeric(df_work[col], errors="coerce")
                    df_work = df_work.dropna(subset=[depth_col, gr_col, rt_col]).sort_values(depth_col).reset_index(drop=True)

                    min_d, max_d = float(df_work[depth_col].min()), float(df_work[depth_col].max())
                    z_range = st.slider("🎯 Target Zone Depth Interval", min_d, max_d, (min_d, max_d))
                    df_zone = df_work[(df_work[depth_col] >= z_range[0]) & (df_work[depth_col] <= z_range[1])].copy()

                    with sub_eval:
                        if st.button("🚀 Run Comprehensive Petrophysical Evaluation"):
                            if df_zone.empty:
                                st.error("⚠️ Selected depth interval has no valid data.")
                            else:
                                gr_min, gr_max = df_zone[gr_col].quantile(0.05), df_zone[gr_col].quantile(0.95)
                                igr = np.clip((df_zone[gr_col] - gr_min) / (gr_max - gr_min + 1e-9), 0, 1)
                                if vsh_method == "Larionov (Tertiary)":
                                    df_zone["VSH"] = 0.083 * (2 ** (3.7 * igr) - 1)
                                elif vsh_method == "Larionov (Older Rocks)":
                                    df_zone["VSH"] = 0.33 * (2 ** (2 * igr) - 1)
                                elif vsh_method == "Clavier":
                                    df_zone["VSH"] = 1.7 - np.sqrt(np.maximum(3.38 - (igr + 0.7) ** 2, 0.0))
                                elif vsh_method == "Steiber":
                                    df_zone["VSH"] = igr / (3 - 2 * igr)
                                else:
                                    df_zone["VSH"] = igr
                                df_zone["VSH"] = np.clip(df_zone["VSH"], 0, 1)

                                has_rhob = rhob_col != "None" and df_zone[rhob_col].notna().sum() > 5
                                has_nphi = nphi_col != "None" and df_zone[nphi_col].notna().sum() > 5
                                has_dt = dt_col != "None" and df_zone[dt_col].notna().sum() > 5

                                if por_method == "Density" and has_rhob:
                                    df_zone["PHIT"] = np.clip((rho_ma - df_zone[rhob_col]) / (rho_ma - rho_fl), 0.001, 0.45)
                                elif por_method == "Neutron-Density (RMS)" and has_rhob and has_nphi:
                                    phid = np.clip((rho_ma - df_zone[rhob_col]) / (rho_ma - rho_fl), 0.001, 0.45)
                                    phin = np.clip(df_zone[nphi_col], 0.001, 0.45)
                                    df_zone["PHIT"] = np.sqrt((phid ** 2 + phin ** 2) / 2)
                                elif por_method == "Sonic (Wyllie)" and has_dt:
                                    df_zone["PHIT"] = np.clip((df_zone[dt_col] - 55.5) / (189.0 - 55.5), 0.001, 0.45)
                                elif has_rhob:
                                    df_zone["PHIT"] = np.clip((rho_ma - df_zone[rhob_col]) / (rho_ma - rho_fl), 0.001, 0.45)
                                else:
                                    df_zone["PHIT"] = np.clip(0.22 * (1 - df_zone["VSH"]), 0.01, 0.35)
                                    st.info("ℹ️ No porosity log (RHOB/NPHI/DT) found; estimated PHIT from clean sand baseline.")

                                phish = 0.08
                                df_zone["PHIE"] = np.clip(df_zone["PHIT"] - (df_zone["VSH"] * phish), 0.001, 0.45)

                                rt_clean = df_zone[rt_col].clip(lower=0.01)
                                sw_archie = ((archie_a * rw_val) / ((df_zone["PHIE"] ** archie_m) * rt_clean)) ** (1 / archie_n)
                                df_zone["SW"] = np.clip(sw_archie, 0.0, 1.0)

                                df_zone["NET_RES"] = ((df_zone["VSH"] <= vsh_cut) & (df_zone["PHIE"] >= por_cut)).astype(int)
                                df_zone["NET_PAY"] = ((df_zone["NET_RES"] == 1) & (df_zone["SW"] <= sw_cut)).astype(int)

                                step = np.median(np.diff(df_zone[depth_col])) if len(df_zone) > 1 else 0.5
                                gross_thick = z_range[1] - z_range[0]
                                net_res_thick = df_zone["NET_RES"].sum() * step
                                net_pay_thick = df_zone["NET_PAY"].sum() * step
                                ntg = (net_pay_thick / gross_thick * 100) if gross_thick > 0 else 0

                                pay_df = df_zone[df_zone["NET_PAY"] == 1]
                                avg_por = pay_df["PHIE"].mean() * 100 if not pay_df.empty else 0
                                avg_sw = pay_df["SW"].mean() * 100 if not pay_df.empty else 0

                                st.markdown("##### 📊 Reservoir & Net Pay Summary")
                                m1, m2, m3, m4, m5, m6 = st.columns(6)
                                m1.markdown(metric_card("Gross Thickness", f"{gross_thick:.1f}", "ft/m", "#94a3b8"), unsafe_allow_html=True)
                                m2.markdown(metric_card("Net Reservoir", f"{net_res_thick:.1f}", "ft/m", "#38bdf8"), unsafe_allow_html=True)
                                m3.markdown(metric_card("Net Pay", f"{net_pay_thick:.1f}", "ft/m", "#10b981"), unsafe_allow_html=True)
                                m4.markdown(metric_card("Net-to-Gross", f"{ntg:.1f}", "%", "#f59e0b"), unsafe_allow_html=True)
                                m5.markdown(metric_card("Pay Avg Porosity", f"{avg_por:.1f}", "%", "#10b981"), unsafe_allow_html=True)
                                m6.markdown(metric_card("Pay Avg Sw", f"{avg_sw:.1f}", "%", "#ef4444"), unsafe_allow_html=True)

                                export_cols = [depth_col, gr_col, rt_col, "VSH", "PHIT", "PHIE", "SW", "NET_RES", "NET_PAY"]
                                st.download_button(
                                    label="📥 Download Interpreted Log Results (CSV)",
                                    data=df_zone[export_cols].to_csv(index=False).encode("utf-8"),
                                    file_name=f"Petrophysics_Eval_{well_name if well_name else 'Well'}.csv",
                                    mime="text/csv"
                                )

                                fig_5 = make_subplots(
                                    rows=1, cols=5, shared_yaxes=True, horizontal_spacing=0.02,
                                    column_widths=[0.20, 0.18, 0.22, 0.22, 0.18],
                                    subplot_titles=("GR", "Vshale", "Resistivity (RT)", "Porosity (PHIE)", "Sw & Net Pay")
                                )
                                fig_5.add_trace(go.Scatter(x=df_zone[gr_col], y=df_zone[depth_col], name="GR", line=dict(color="#10b981", width=1.5)), row=1, col=1)
                                fig_5.add_vline(x=gr_min, line_dash="dot", line_color="yellow", row=1, col=1)
                                fig_5.add_vline(x=gr_max, line_dash="dot", line_color="gray", row=1, col=1)

                                fig_5.add_trace(go.Scatter(x=df_zone["VSH"], y=df_zone[depth_col], name="Vshale", fill="tozerox", fillcolor="rgba(245, 158, 11, 0.3)", line=dict(color="#f59e0b", width=1.5)), row=1, col=2)
                                fig_5.add_vline(x=vsh_cut, line_dash="dash", line_color="#ef4444", row=1, col=2)
                                fig_5.update_xaxes(range=[0, 1], row=1, col=2)

                                fig_5.add_trace(go.Scatter(x=df_zone[rt_col], y=df_zone[depth_col], name="RT", line=dict(color="#ef4444", width=1.5)), row=1, col=3)
                                fig_5.update_xaxes(type="log", row=1, col=3)

                                fig_5.add_trace(go.Scatter(x=df_zone["PHIT"], y=df_zone[depth_col], name="PHIT", line=dict(color="#94a3b8", width=1, dash="dot")), row=1, col=4)
                                fig_5.add_trace(go.Scatter(x=df_zone["PHIE"], y=df_zone[depth_col], name="PHIE", fill="tozerox", fillcolor="rgba(56, 189, 248, 0.3)", line=dict(color="#38bdf8", width=1.5)), row=1, col=4)
                                fig_5.add_vline(x=por_cut, line_dash="dash", line_color="#ef4444", row=1, col=4)
                                fig_5.update_xaxes(range=[0.4, 0], row=1, col=4)

                                fig_5.add_trace(go.Scatter(x=df_zone["SW"], y=df_zone[depth_col], name="Sw", fill="tozerox", fillcolor="rgba(56, 189, 248, 0.35)", line=dict(color="#38bdf8", width=1.5)), row=1, col=5)
                                fig_5.add_trace(go.Scatter(x=df_zone["NET_PAY"], y=df_zone[depth_col], name="Net Pay Flag", fill="tozerox", fillcolor="rgba(16, 185, 129, 0.45)", line=dict(color="#10b981", width=0.5)), row=1, col=5)
                                fig_5.add_vline(x=sw_cut, line_dash="dash", line_color="#ef4444", row=1, col=5)
                                fig_5.update_xaxes(range=[1, 0], row=1, col=5)

                                fig_5.update_yaxes(autorange="reversed", title_text="Depth")
                                fig_5.update_layout(height=820, template="plotly_dark", hovermode="y unified", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.35)", legend=dict(orientation="h", y=1.05))
                                st.plotly_chart(fig_5, use_container_width=True)

                    with sub_xplot:
                        xp1, xp2 = st.columns(2)
                        with xp1:
                            if rhob_col != "None" and nphi_col != "None":
                                fig_nd = go.Figure(data=go.Scatter(
                                    x=df_zone[nphi_col], y=df_zone[rhob_col], mode="markers",
                                    marker=dict(size=6, color=df_zone[gr_col], colorscale="Viridis", showscale=True, colorbar=dict(title="GR")),
                                    text=df_zone[depth_col], hovertemplate="NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<br>Depth: %{text}"
                                ))
                                fig_nd.update_yaxes(autorange="reversed", title_text="Bulk Density RHOB (g/cc)")
                                fig_nd.update_xaxes(title_text="Neutron Porosity NPHI (v/v)")
                                fig_nd.update_layout(title="Neutron-Density Crossplot (Colored by GR)", height=450, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.35)")
                                st.plotly_chart(fig_nd, use_container_width=True)
                            else:
                                st.info("ℹ️ Map both Density (RHOB) and Neutron (NPHI) to view the Neutron-Density Crossplot.")

                        with xp2:
                            fig_gr_rt = go.Figure(data=go.Scatter(
                                x=df_zone[gr_col], y=df_zone[rt_col], mode="markers",
                                marker=dict(size=6, color=df_zone[depth_col], colorscale="Plasma", showscale=True, colorbar=dict(title="Depth"))
                            ))
                            fig_gr_rt.update_yaxes(type="log", title_text="Resistivity RT (ohm.m)")
                            fig_gr_rt.update_xaxes(title_text="Gamma Ray GR (API)")
                            fig_gr_rt.update_layout(title="GR vs Resistivity Diagnostic Plot", height=450, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.35)")
                            st.plotly_chart(fig_gr_rt, use_container_width=True)

                    with sub_ml:
                        from sklearn.ensemble import RandomForestRegressor
                        from sklearn.cluster import KMeans
                        from sklearn.preprocessing import StandardScaler
                        from sklearn.metrics import r2_score

                        ml_col1, ml_col2 = st.columns(2)
                        avail_curves = [c for c in [gr_col, rt_col, rhob_col, nphi_col, dt_col] if c != "None" and c in df_work.columns]

                        with ml_col1:
                            st.markdown("**1️⃣ Synthetic Log Prediction (Random Forest AI)**")
                            if len(avail_curves) >= 2:
                                target_curve = st.selectbox("Select Target Curve to Predict / Fill Gaps", avail_curves, index=len(avail_curves) - 1)
                                feature_curves = [c for c in avail_curves if c != target_curve]
                                if st.button("🧠 Train AI & Predict Curve"):
                                    df_ml = df_work[[depth_col] + avail_curves].copy()
                                    train_df = df_ml.dropna(subset=avail_curves)
                                    if len(train_df) > 20:
                                        rf = RandomForestRegressor(n_estimators=100, random_state=42)
                                        rf.fit(train_df[feature_curves], train_df[target_curve])
                                        r2 = r2_score(train_df[target_curve], rf.predict(train_df[feature_curves]))
                                        valid_pred_rows = df_ml.dropna(subset=feature_curves).copy()
                                        valid_pred_rows["Predicted"] = rf.predict(valid_pred_rows[feature_curves])
                                        st.success(f"✅ Model Trained! Training Accuracy (R²): **{r2:.3f}**")
                                        fig_ml = go.Figure()
                                        fig_ml.add_trace(go.Scatter(x=train_df[target_curve], y=train_df[depth_col], name=f"Actual {target_curve}", line=dict(color="#38bdf8", width=1.5)))
                                        fig_ml.add_trace(go.Scatter(x=valid_pred_rows["Predicted"], y=valid_pred_rows[depth_col], name=f"AI Predicted {target_curve}", line=dict(color="#ef4444", width=1.5, dash="dash")))
                                        fig_ml.update_yaxes(autorange="reversed", title_text="Depth")
                                        fig_ml.update_layout(title=f"AI Synthetic Log: {target_curve}", height=480, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.35)")
                                        st.plotly_chart(fig_ml, use_container_width=True)
                                    else:
                                        st.warning("⚠️ Not enough overlapping valid rows to train the ML model.")
                            else:
                                st.info("Upload at least 2 valid curves to use ML Log Prediction.")

                        with ml_col2:
                            st.markdown("**2️⃣ Unsupervised Electrofacies Clustering (K-Means)**")
                            n_facies = st.slider("Number of Electrofacies (Clusters)", 2, 6, 4)
                            if st.button("🔬 Classify Rock Electrofacies"):
                                cluster_df = df_zone[[depth_col] + avail_curves].dropna().copy()
                                if len(cluster_df) > 10:
                                    scaler = StandardScaler()
                                    X_scaled = scaler.fit_transform(cluster_df[avail_curves])
                                    kmeans = KMeans(n_clusters=n_facies, random_state=42, n_init=10)
                                    cluster_df["Facies"] = kmeans.fit_predict(X_scaled) + 1
                                    st.success(f"✅ Classified {len(cluster_df)} depth points into {n_facies} Electrofacies!")
                                    fig_fac = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.6, 0.4], subplot_titles=("GR Response", "AI Electrofacies"))
                                    fig_fac.add_trace(go.Scatter(x=cluster_df[gr_col], y=cluster_df[depth_col], name="GR", line=dict(color="#10b981")), row=1, col=1)
                                    fig_fac.add_trace(go.Bar(x=np.ones(len(cluster_df)), y=cluster_df[depth_col], orientation="h", marker=dict(color=cluster_df["Facies"], colorscale="Turbo"), name="Facies"), row=1, col=2)
                                    fig_fac.update_yaxes(autorange="reversed", title_text="Depth")
                                    fig_fac.update_layout(height=480, template="plotly_dark", showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.35)")
                                    st.plotly_chart(fig_fac, use_container_width=True)
                                else:
                                    st.warning("⚠️ Insufficient data points for clustering.")
                else:
                    st.warning("⚠️ Please map Depth, Gamma Ray, and Resistivity columns above.")
        else:
            st.info("👈 Please upload a Well Log file (.las/.csv/.xlsx) from the sidebar to start petrophysical analysis.")

# ================= TAB 1: AI-DCA =================
with tab1:
    st.markdown(f"#### 📉 AI Decline Curve Analysis & Economic Forecast [{report_tag}]")
    if prod_file:
        df = smart_read_ofm(prod_file)
        if df is not None and not df.empty:
            time_idx, rate_idx = 0, min(1, len(df.columns) - 1)
            for i, col in enumerate(df.columns):
                c_str = str(col).lower()
                if any(x in c_str for x in ["date", "time", "month", "year"]): time_idx = i
                if any(x in c_str for x in ["oil", "rate", "qo", "stb", "prod"]): rate_idx = i

            c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.0, 1.2])
            _ = c1.selectbox("Time/Date Column", df.columns, index=time_idx, key="dca_time")
            rate_col = c2.selectbox("Oil Rate Column (STB/D)", df.columns, index=rate_idx, key="dca_rate")
            plot_type = c3.selectbox("Y-Axis Scale", ["Logarithmic", "Linear"], key="dca_scale")
            forecast_months = c4.slider("Forecast Horizon (Months)", 24, 240, 120, step=12, key="dca_horizon")

            q_data_raw = pd.to_numeric(df[rate_col], errors="coerce").fillna(0).values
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

                    t_forecast = np.arange(1, max(t_valid) + forecast_months)
                    q_forecast = arps_equation(t_forecast, qi_opt, b_opt, di_opt)

                    eco_mask = q_forecast >= economic_limit
                    t_eco = t_forecast[eco_mask]
                    q_eco = q_forecast[eco_mask]
                    eur_eco = np.trapezoid(q_eco, t_eco) * 30.4 if len(t_eco) > 0 else 0.0

                    st.session_state["ai_state"].update({
                        "qi_opt": float(qi_opt),
                        "b_opt": float(b_opt),
                        "di_opt": float(di_opt),
                        "eur_mstb": float(eur_eco / 1000.0)
                    })

                    m1, m2, m3, m4 = st.columns(4)
                    m1.markdown(metric_card("Initial Rate (qi)", f"{qi_opt:,.0f}", "STB/D", "#38bdf8"), unsafe_allow_html=True)
                    m2.markdown(metric_card("Decline (b-factor)", f"{b_opt:.2f}", "", "#10b981"), unsafe_allow_html=True)
                    m3.markdown(metric_card("Decline Rate (di)", f"{di_opt:.3f}", "/m", "#f59e0b"), unsafe_allow_html=True)
                    m4.markdown(metric_card("Economic EUR", f"{eur_eco / 1000:,.1f}", "MSTB", "#ef4444"), unsafe_allow_html=True)

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=t_valid, y=q_valid, mode="markers", name="History", marker=dict(color="#94a3b8", size=6)))
                    fig.add_trace(go.Scatter(x=t_eco, y=q_eco, mode="lines", name="AI Forecast (Above Cut-off)", line=dict(color="#38bdf8", width=3)))
                    fig.add_hline(y=economic_limit, line_dash="dot", line_color="#ef4444", annotation_text=f"Economic Limit ({economic_limit:.1f} STB/D)")

                    yaxis_type = "log" if plot_type == "Logarithmic" else "linear"
                    fig.update_layout(
                        title=f"Decline Curve Analysis — {report_tag}",
                        yaxis_type=yaxis_type,
                        xaxis_title="Producing Months",
                        yaxis_title="Oil Rate (STB/D)",
                        height=440,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(15,23,42,0.35)",
                        font=dict(color="#e2e8f0"),
                        xaxis=dict(gridcolor="rgba(148,163,184,0.14)"),
                        yaxis=dict(gridcolor="rgba(148,163,184,0.14)")
                    )
                    st.plotly_chart(fig, use_container_width=True, theme="streamlit")
                except RuntimeError:
                    st.error("⚠️ AI Failed to converge on the production series.")
            else:
                st.warning("⚠️ Insufficient valid production data.")
        else:
            st.error("⚠️ Could not read data.")
    else:
        st.info("👈 Upload production data from the Project Explorer to run live AI-DCA history matching and forecasting.")

# ================= TAB 2: MONTE CARLO VOLUMETRICS (LIVE REACTIVE) =================
with tab2:
    st.markdown(f"#### 📊 Live Probabilistic OOIP Assessment [{report_tag}]")
    st.caption("Any change to Min / Most Likely / Max or simulation count updates P90, P50, P10 and the histogram automatically.")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Area (Acres)**")
        area_min = st.number_input("Min", value=100.0, key="a_min")
        area_ml = st.number_input("Most Likely", value=250.0, key="a_ml")
        area_max = st.number_input("Max", value=400.0, key="a_max")
    with c2:
        st.markdown("**Net Pay Thickness (ft)**")
        thick_min = st.number_input("Min", value=30.0, key="h_min")
        thick_ml = st.number_input("Most Likely", value=50.0, key="h_ml")
        thick_max = st.number_input("Max", value=80.0, key="h_max")
    with c3:
        st.markdown("**Porosity (%)**")
        poro_min = st.number_input("Min", value=10.0, key="p_min")
        poro_ml = st.number_input("Most Likely", value=15.0, key="p_ml")
        poro_max = st.number_input("Max", value=20.0, key="p_max")

    c4, c5, c6 = st.columns(3)
    with c4:
        st.markdown("**Water Saturation, Sw (%)**")
        sw_min = st.number_input("Min", value=15.0, key="sw_min")
        sw_ml = st.number_input("Most Likely", value=20.0, key="sw_ml")
        sw_max = st.number_input("Max", value=25.0, key="sw_max")
    with c5:
        st.markdown("**Formation Volume Factor, Boi**")
        boi_min = st.number_input("Min", value=1.15, key="b_min")
        boi_ml = st.number_input("Most Likely", value=1.20, key="b_ml")
        boi_max = st.number_input("Max", value=1.25, key="b_max")
    with c6:
        st.markdown("**Simulation Controls**")
        n_trials = st.select_slider("Iterations (N)", options=[2000, 5000, 10000, 25000], value=10000, key="mc_n")
        seed_val = st.number_input("Random Seed", value=42, step=1, key="mc_seed")

    valid_tri = (
        (area_min <= area_ml <= area_max)
        and (thick_min <= thick_ml <= thick_max)
        and (poro_min <= poro_ml <= poro_max)
        and (sw_min <= sw_ml <= sw_max)
        and (boi_min <= boi_ml <= boi_max)
    )

    if valid_tri:
        rng = np.random.default_rng(int(seed_val))
        area_dist = rng.triangular(area_min, area_ml, area_max, int(n_trials))
        thick_dist = rng.triangular(thick_min, thick_ml, thick_max, int(n_trials))
        poro_dist = rng.triangular(poro_min / 100.0, poro_ml / 100.0, poro_max / 100.0, int(n_trials))
        sw_dist = rng.triangular(sw_min / 100.0, sw_ml / 100.0, sw_max / 100.0, int(n_trials))
        boi_dist = rng.triangular(boi_min, boi_ml, boi_max, int(n_trials))

        ooip_dist = 7758.0 * area_dist * thick_dist * poro_dist * (1.0 - sw_dist) / boi_dist
        p90, p50, p10 = np.percentile(ooip_dist, [10, 50, 90])

        st.session_state["ai_state"].update({
            "p90": float(p90 / 1e6),
            "p50": float(p50 / 1e6),
            "p10": float(p10 / 1e6)
        })

        m1, m2, m3 = st.columns(3)
        m1.markdown(metric_card("P90 (Proven)", f"{p90 / 1e6:.2f}", "MMSTB", "#f59e0b"), unsafe_allow_html=True)
        m2.markdown(metric_card("P50 (Probable)", f"{p50 / 1e6:.2f}", "MMSTB", "#10b981"), unsafe_allow_html=True)
        m3.markdown(metric_card("P10 (Possible)", f"{p10 / 1e6:.2f}", "MMSTB", "#38bdf8"), unsafe_allow_html=True)

        fig2 = go.Figure(data=[go.Histogram(x=ooip_dist / 1e6, nbinsx=55, marker_color="#10b981", opacity=0.85)])
        fig2.add_vline(x=p90 / 1e6, line_dash="dash", line_color="#f59e0b", annotation_text=f"P90: {p90/1e6:.2f}")
        fig2.add_vline(x=p50 / 1e6, line_dash="solid", line_color="#38bdf8", annotation_text=f"P50: {p50/1e6:.2f}")
        fig2.add_vline(x=p10 / 1e6, line_dash="dash", line_color="#a855f7", annotation_text=f"P10: {p10/1e6:.2f}")
        fig2.update_layout(
            title=f"OOIP Probability Distribution — {report_tag}",
            xaxis_title="OOIP (MMSTB)",
            yaxis_title="Frequency",
            height=390,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.35)",
            font=dict(color="#e2e8f0"),
            xaxis=dict(gridcolor="rgba(148,163,184,0.14)"),
            yaxis=dict(gridcolor="rgba(148,163,184,0.14)")
        )
        st.plotly_chart(fig2, use_container_width=True, theme="streamlit")
    else:
        st.error("⚠️ Ensure Min <= Most Likely <= Max for all input variables.")

# ================= TAB 3: PVT CALCULATOR (LIVE REACTIVE) =================
with tab3:
    st.markdown(f"#### 🧪 Live PVT Calculator (Standing Correlations) [{report_tag}]")
    st.caption("Every chart, metric card, and table updates instantaneously as you adjust reservoir, oil, or gas inputs.")

    col_input, col_output = st.columns([1.05, 2.95])

    with col_input:
        st.markdown("<h5 style='color:#38bdf8;font-weight:700;margin-bottom:6px;'>Reservoir</h5>", unsafe_allow_html=True)
        p_res = st.number_input("Reservoir pressure (psi)", value=4200.0, step=100.0, min_value=50.0)
        t_res = st.number_input("Reservoir temperature (°F)", value=250.0, step=10.0, min_value=50.0)

        st.markdown("<h5 style='color:#38bdf8;font-weight:700;margin-top:12px;margin-bottom:6px;'>Oil</h5>", unsafe_allow_html=True)
        api = st.number_input("Oil gravity (°API)", value=32.0, step=1.0, min_value=5.0, max_value=75.0)
        rsi = st.number_input("Initial GOR, Rsi (scf/STB)", value=412.0, step=10.0, min_value=1.0)

        st.markdown("<h5 style='color:#38bdf8;font-weight:700;margin-top:12px;margin-bottom:6px;'>Gas & Water</h5>", unsafe_allow_html=True)
        yg = st.number_input("Gas gravity (air = 1)", value=0.85, step=0.01, min_value=0.50, max_value=2.0)
        co2 = st.number_input("CO₂ (%)", value=2.0, step=0.1)
        n2 = st.number_input("N₂ (%)", value=1.0, step=0.1)
        h2s = st.number_input("H₂S (ppm)", value=8.0, step=1.0)
        water_cut = st.number_input("Water cut (%)", value=0.0, step=1.0)

    with col_output:
        pvt_sum, pvt_curves = compute_standing_pvt(p_res, t_res, api, rsi, yg)
        pb = pvt_sum["pb"]
        bo_pb = pvt_sum["bo_pb"]
        mu_ob = pvt_sum["mu_ob"]
        z_res = pvt_sum["z_res"]

        st.session_state["ai_state"].update({
            "p_res": float(p_res),
            "pb": float(pb),
            "bo_pb": float(bo_pb),
            "mu_ob": float(mu_ob)
        })

        t1, t2, t3, t4 = st.columns(4)
        t1.markdown(top_metric_pvt("Bubble point, Pb", f"{pb:,.0f}", "psi"), unsafe_allow_html=True)
        t2.markdown(top_metric_pvt("Bo at Pb", f"{bo_pb:.3f}", "bbl/STB"), unsafe_allow_html=True)
        t3.markdown(top_metric_pvt("Oil viscosity at Pb", f"{mu_ob:.4f}", "cP"), unsafe_allow_html=True)
        t4.markdown(top_metric_pvt("z at reservoir P", f"{z_res:.4f}", ""), unsafe_allow_html=True)

        p_arr = pvt_curves["p"]
        st.markdown("**Oil Properties**")
        c_oil1, c_oil2 = st.columns(2)
        with c_oil1:
            fig_rs = go.Figure()
            fig_rs.add_trace(go.Scatter(x=p_arr, y=pvt_curves["rs"], mode="lines+markers", line=dict(color="#f97316", width=2.5), name="Rs"))
            fig_rs.add_vline(x=pb, line_dash="dash", line_color="#94a3b8", annotation_text="Pb")
            st.plotly_chart(format_plot_pvt(fig_rs, "Solution gas-oil ratio, Rs (scf/STB)", "Rs (scf/STB)"), use_container_width=True, theme="streamlit")
        with c_oil2:
            fig_bo = go.Figure()
            fig_bo.add_trace(go.Scatter(x=p_arr, y=pvt_curves["bo"], mode="lines+markers", line=dict(color="#eab308", width=2.5), name="Bo"))
            fig_bo.add_vline(x=pb, line_dash="dash", line_color="#94a3b8", annotation_text="Pb")
            st.plotly_chart(format_plot_pvt(fig_bo, "Oil formation volume factor, Bo (bbl/STB)", "Bo (bbl/STB)"), use_container_width=True, theme="streamlit")

        st.markdown("**Gas Properties**")
        c_gas1, c_gas2 = st.columns(2)
        with c_gas1:
            fig_z = go.Figure()
            fig_z.add_trace(go.Scatter(x=p_arr, y=pvt_curves["z"], mode="lines+markers", line=dict(color="#38bdf8", width=2.5), name="z"))
            fig_z.add_vline(x=pb, line_dash="dash", line_color="#94a3b8", annotation_text="Pb")
            st.plotly_chart(format_plot_pvt(fig_z, "Gas z-factor", "z-factor"), use_container_width=True, theme="streamlit")
        with c_gas2:
            fig_bg = go.Figure()
            fig_bg.add_trace(go.Scatter(x=p_arr, y=pvt_curves["bg"], mode="lines+markers", line=dict(color="#10b981", width=2.5), name="Bg"))
            fig_bg.add_vline(x=pb, line_dash="dash", line_color="#94a3b8", annotation_text="Pb")
            st.plotly_chart(format_plot_pvt(fig_bg, "Gas formation volume factor, Bg (rcf/scf)", "Bg (rcf/scf)"), use_container_width=True, theme="streamlit")

        st.markdown("**PVT Table & Export**")
        df_results = pd.DataFrame({
            "Pressure (psi)": np.round(p_arr, 1),
            "z-factor": np.round(pvt_curves["z"], 4),
            "Bg (rcf/scf)": np.round(pvt_curves["bg"], 5),
            "Rs (scf/STB)": np.round(pvt_curves["rs"], 0),
            "Bo (bbl/STB)": np.round(pvt_curves["bo"], 3),
            "Oil visc. (cP)": np.round(pvt_curves["mu"], 4)
        }).sort_values(by="Pressure (psi)", ascending=False).reset_index(drop=True)

        st.download_button(
            label="📥 Download PVT CSV",
            data=df_results.to_csv(index=False).encode("utf-8"),
            file_name=f"PVT_Export_{field_name}_{well_name}.csv" if field_name else "PVT_Export.csv",
            mime="text/csv"
        )
        st.dataframe(df_results, use_container_width=True, height=240)

# ================= TAB 4: RELPERM (LIVE REACTIVE ECLIPSE SWOF) =================
with tab4:
    st.markdown(f"#### 〰️ Live Corey Relative Permeability Generator [{report_tag}]")
    c1, c2, c3, c4 = st.columns(4)
    swc = c1.number_input("Connate Water (Swc)", min_value=0.01, max_value=0.50, value=0.20, step=0.01)
    sor = c2.number_input("Residual Oil (Sorw)", min_value=0.01, max_value=0.50, value=0.25, step=0.01)
    nw = c3.number_input("Water Exponent (nw)", min_value=1.0, max_value=6.0, value=2.0, step=0.1)
    no = c4.number_input("Oil Exponent (no)", min_value=1.0, max_value=6.0, value=2.0, step=0.1)

    if swc + sor < 1.0:
        sw_array, krw_array, kro_array, pc_array = compute_corey_relperm(swc, sor, nw, no)
        col_plot, col_data = st.columns([2, 1])
        with col_plot:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=sw_array, y=krw_array, mode="lines+markers", name="Krw (Water)", line=dict(color="#38bdf8", width=3), marker=dict(size=5)))
            fig3.add_trace(go.Scatter(x=sw_array, y=kro_array, mode="lines+markers", name="Krow (Oil)", line=dict(color="#10b981", width=3), marker=dict(size=5)))
            fig3.update_layout(
                title=f"Relative Permeability Curves — {report_tag}",
                xaxis_title="Sw",
                yaxis_title="Kr",
                xaxis=dict(range=[0, 1], gridcolor="rgba(148,163,184,0.14)"),
                yaxis=dict(range=[0, 1], gridcolor="rgba(148,163,184,0.14)"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.35)",
                font=dict(color="#e2e8f0"),
                height=430
            )
            st.plotly_chart(fig3, use_container_width=True, theme="streamlit")

        with col_data:
            swof_df = pd.DataFrame({"Sw": sw_array, "Krw": krw_array, "Krow": kro_array, "Pcow": pc_array})
            st.markdown("**ECLIPSE SWOF FORMAT**")
            st.download_button(
                label="📥 Download SWOF CSV",
                data=swof_df.to_csv(index=False).encode("utf-8"),
                file_name=f"SWOF_RelPerm_{field_name}_{well_name}.csv" if field_name else "SWOF_RelPerm.csv",
                mime="text/csv"
            )
            st.dataframe(swof_df.style.format("{:.4f}"), height=340, use_container_width=True)
    else:
        st.error("⚠️ Invalid saturations! (Swc + Sorw) must be less than 1.0.")

# ================= TAB 5: RE TOOLKIT (LIVE REACTIVE CHARTS) =================
with tab5:
    st.markdown(f"#### 🧮 Comprehensive Reservoir Engineering Toolkit [{report_tag}]")

    with st.expander("1️⃣ Two-Phase IPR (Vogel's Equation) — Live", expanded=True):
        v1, v2, v3, v4 = st.columns(4)
        pr_v = v1.number_input("Reservoir Pres (Pr)", value=3000.0, key="v_pr")
        pb_v = v2.number_input("Bubble Point (Pb)", value=3000.0, key="v_pb")
        q_test = v3.number_input("Test Rate (STB/D)", value=1000.0, key="v_q")
        pwf_test = v4.number_input("Test Pwf (psi)", value=2000.0, key="v_pwf")
        if pwf_test < pr_v and pr_v > 0:
            qmax = q_test / (1 - 0.2 * (pwf_test / pr_v) - 0.8 * ((pwf_test / pr_v) ** 2))
            pwf_arr = np.linspace(0, pr_v, 25)
            q_arr = qmax * (1 - 0.2 * (pwf_arr / pr_v) - 0.8 * ((pwf_arr / pr_v) ** 2))
            fig_ipr = go.Figure()
            fig_ipr.add_trace(go.Scatter(x=q_arr, y=pwf_arr, mode="lines", name="Vogel IPR", line=dict(color="#10b981", width=3.5)))
            fig_ipr.add_trace(go.Scatter(x=[q_test], y=[pwf_test], mode="markers", name="Test Point", marker=dict(color="#ef4444", size=11)))
            fig_ipr.update_layout(
                title=f"AOF (Qmax): {qmax:,.0f} STB/D | {report_tag}",
                xaxis_title="Rate (STB/D)",
                yaxis_title="Pwf (psi)",
                height=350,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.35)",
                font=dict(color="#e2e8f0"),
                xaxis=dict(gridcolor="rgba(148,163,184,0.14)"),
                yaxis=dict(gridcolor="rgba(148,163,184,0.14)")
            )
            st.plotly_chart(fig_ipr, use_container_width=True, theme="streamlit")

    with st.expander("2️⃣ Horizontal Well Productivity (Joshi's Equation) — Live"):
        j1, j2, j3, j4 = st.columns(4)
        kh_j = j1.number_input("Horizontal Perm (md)", value=50.0, key="j_kh")
        kv_j = j2.number_input("Vertical Perm (md)", value=5.0, key="j_kv")
        h_j = j3.number_input("Reservoir Height (ft)", value=40.0, key="j_h")
        L_j = j4.number_input("Horizontal Length (ft)", value=2000.0, key="j_l")
        j5, j6, j7, j8 = st.columns(4)
        re_j = j5.number_input("Drainage Radius (ft)", value=1500.0, key="j_re")
        rw_j = j6.number_input("Wellbore Radius (ft)", value=0.328, key="j_rw")
        mu_j = j7.number_input("Viscosity (cp)", value=1.2, key="j_mu")
        dP_j = j8.number_input("Drawdown dP (psi)", value=500.0, key="j_dp")

        beta = np.sqrt(kh_j / max(kv_j, 1e-6))
        a_j = (L_j / 2.0) * (0.5 + np.sqrt(0.25 + ((2.0 * re_j / max(L_j, 1e-6)) ** 2)))
        denom_h = np.log((a_j + np.sqrt(max(a_j ** 2 - ((L_j / 2.0) ** 2), 1e-9))) / max(L_j / 2.0, 1e-6)) + (beta * h_j / max(L_j, 1e-6)) * np.log(max(beta * h_j / (2.0 * rw_j), 1.0001))
        Qh = (7.08e-3 * kh_j * h_j * dP_j) / (mu_j * 1.15 * denom_h)
        Qv = (7.08e-3 * kh_j * h_j * dP_j) / (mu_j * 1.15 * np.log(max(re_j / rw_j, 1.0001)))

        r1, r2, r3 = st.columns(3)
        r1.markdown(metric_card("Horizontal Rate", f"{Qh:,.0f}", "STB/D", "#38bdf8"), unsafe_allow_html=True)
        r2.markdown(metric_card("Vertical Rate", f"{Qv:,.0f}", "STB/D", "#94a3b8"), unsafe_allow_html=True)
        r3.markdown(metric_card("Productivity Multiplier", f"{Qh / max(Qv, 1e-6):.1f}x", "", "#10b981"), unsafe_allow_html=True)

    with st.expander("3️⃣ Nodal Analysis (IPR vs VLP Intersection) — Live"):
        n1, n2, n3, n4 = st.columns(4)
        pr_n = n1.number_input("Reservoir Pres (Pr)", value=2500.0, key="n_pr")
        pi_n = n2.number_input("PI (J)", value=2.5, key="n_pi")
        pwh_n = n3.number_input("THP (psi)", value=200.0, key="n_pwh")
        tvd_n = n4.number_input("TVD (ft)", value=5000.0, key="n_tvd")

        q_arr_n = np.linspace(0, max(pr_n * pi_n * 1.2, 10.0), 50)
        ipr_p = np.where(pr_n - (q_arr_n / max(pi_n, 1e-6)) < 0, 0, pr_n - (q_arr_n / max(pi_n, 1e-6)))
        vlp_p = pwh_n + (0.433 * 0.85 * tvd_n) + 0.0001 * (q_arr_n ** 1.8)

        fig_nodal = go.Figure()
        fig_nodal.add_trace(go.Scatter(x=q_arr_n, y=ipr_p, mode="lines", name="IPR", line=dict(color="#10b981", width=3.5)))
        fig_nodal.add_trace(go.Scatter(x=q_arr_n, y=vlp_p, mode="lines", name="VLP", line=dict(color="#f59e0b", width=3.5)))
        fig_nodal.update_layout(
            title=f"Nodal Analysis — {report_tag}",
            xaxis_title="Rate (STB/D)",
            yaxis_title="Pressure (psi)",
            yaxis_range=[0, pr_n + 500],
            height=350,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.35)",
            font=dict(color="#e2e8f0"),
            xaxis=dict(gridcolor="rgba(148,163,184,0.14)"),
            yaxis=dict(gridcolor="rgba(148,163,184,0.14)")
        )
        st.plotly_chart(fig_nodal, use_container_width=True, theme="streamlit")

    with st.expander("4️⃣ Water Coning Critical Rate (Schols)"):
        w1, w2, w3, w4 = st.columns(4)
        kh_w = w1.number_input("Permeability (md)", value=50.0, key="c_kh")
        h_w = w2.number_input("Oil Thickness (ft)", value=50.0, key="c_h")
        hp_w = w3.number_input("Perf Interval (ft)", value=20.0, key="c_hp")
        sg_w = w4.number_input("Density Diff g/cc", value=0.25, key="c_sg")
        if st.button("Calculate Critical Rate", key="btn_cone"):
            Qc = (0.00708 * kh_w * (sg_w * 0.433) * (h_w ** 2 - hp_w ** 2)) / (1.2 * 1.15 * np.log(1000.0 / 0.328))
            st.error(f"🚨 **Critical Oil Rate (Qc) for {report_tag}:** {Qc:.0f} STB/D")

    with st.expander("5️⃣ Gas Material Balance (P/Z Plot)"):
        pz_df = pd.DataFrame({"Pressure (psi)": [4000, 3500, 3000], "Z-factor": [0.85, 0.82, 0.80], "Gp (BSCF)": [0, 15, 32]})
        edited_pz = st.data_editor(pz_df, num_rows="dynamic", key="pz_data")
        if st.button("Calculate OGIP", key="btn_pz"):
            try:
                p_arr_pz, z_arr_pz, gp_arr_pz = edited_pz["Pressure (psi)"].values, edited_pz["Z-factor"].values, edited_pz["Gp (BSCF)"].values
                slope, intercept = np.polyfit(gp_arr_pz, p_arr_pz / z_arr_pz, 1)
                ogip = -intercept / slope
                fig_pz = go.Figure()
                fig_pz.add_trace(go.Scatter(x=gp_arr_pz, y=p_arr_pz / z_arr_pz, mode="markers", name="Data", marker=dict(size=11, color="#ef4444")))
                fig_pz.add_trace(go.Scatter(x=np.linspace(0, ogip, 20), y=slope * np.linspace(0, ogip, 20) + intercept, mode="lines", name="Trend", line=dict(dash="dash", color="#38bdf8")))
                fig_pz.update_layout(title=f"Estimated OGIP: {ogip:.1f} BSCF | {report_tag}", xaxis_title="Gp (BSCF)", yaxis_title="P/Z (psi)", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.35)", font=dict(color="#e2e8f0"))
                st.plotly_chart(fig_pz, use_container_width=True, theme="streamlit")
            except Exception:
                st.error("Invalid data.")

    with st.expander("6️⃣ Horner Well Test Analysis (Build-up)"):
        h1, h2, h3, h4 = st.columns(4)
        q_h = h1.number_input("Rate (STB/D)", value=500.0, key="h_q")
        bo_h = h2.number_input("Bo", value=1.2, key="h_bo")
        mu_h = h3.number_input("Viscosity (cp)", value=1.5, key="h_mu")
        h_h = h4.number_input("Net Pay (ft)", value=40.0, key="h_h")
        s1, s2 = st.columns(2)
        slope_h = s1.number_input("Horner Slope m (psi/cycle)", value=50.0, key="h_m")
        _ = s2.number_input("P at 1 hr (psi)", value=2500.0, key="h_p1")
        if st.button("Calculate Permeability", key="btn_horner"):
            k_val = (162.6 * q_h * bo_h * mu_h) / (abs(slope_h) * h_h)
            st.success(f"**Calculated Permeability (k) for {report_tag}:** {k_val:.1f} md")

    with st.expander("7️⃣ Fractional Flow Curve (Waterflood) — Live"):
        f1, f2 = st.columns(2)
        mu_oil = f1.number_input("Oil Viscosity (cp)", value=2.5, key="f_muo")
        mu_wat = f2.number_input("Water Viscosity (cp)", value=0.8, key="f_muw")
        sw_f = np.linspace(0.2, 0.8, 50)
        krw_f = 0.3 * (((sw_f - 0.2) / 0.6) ** 2)
        kro_f = 0.8 * (((0.8 - sw_f) / 0.6) ** 2)
        fw = 1 / (1 + (kro_f * mu_wat) / (krw_f * mu_oil + 1e-9))
        fig_fw = go.Figure()
        fig_fw.add_trace(go.Scatter(x=sw_f, y=fw, mode="lines", name="Fractional Flow", line=dict(color="#38bdf8", width=3.5)))
        fig_fw.update_layout(title=f"Water Fractional Flow — {report_tag}", xaxis_title="Sw", yaxis_title="Water Cut (fw)", height=330, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.35)", font=dict(color="#e2e8f0"))
        st.plotly_chart(fig_fw, use_container_width=True, theme="streamlit")

    with st.expander("8️⃣ Darcy's Radial Flow (Inflow Performance)"):
        d1, d2, d3, d4 = st.columns(4)
        k_d = d1.number_input("Permeability (md)", value=50.0, key="d_k")
        h_d = d2.number_input("Net Pay (ft)", value=30.0, key="d_h")
        pr_d = d3.number_input("Reservoir Pres (psi)", value=2500.0, key="d_pr")
        pwf_d = d4.number_input("Bottomhole Pres (psi)", value=1500.0, key="d_pwf")
        d5, d6, d7, d8 = st.columns(4)
        mu_d = d5.number_input("Viscosity (cp)", value=1.2, key="d_mu")
        bo_d = d6.number_input("Bo (rb/stb)", value=1.15, key="d_bo")
        re_d = d7.number_input("Drainage Radius (ft)", value=1490.0, key="d_re")
        skin_d = d8.number_input("Skin Factor", value=2.0, key="d_skin")
        if st.button("Calculate Flow Rate", key="btn_darcy"):
            q_darcy = (7.08e-3 * k_d * h_d * (pr_d - pwf_d)) / (mu_d * bo_d * (np.log(re_d / 0.328) - 0.75 + skin_d))
            st.success(f"**Theoretical Rate (Q) for {report_tag}:** {q_darcy:.1f} STB/D")

    with st.expander("9️⃣ Productivity Index (PI) & AOF"):
        pi1, pi2, pi3 = st.columns(3)
        q_pi = pi1.number_input("Test Rate (STB/D)", value=1200.0, key="pi_q")
        pr_pi = pi2.number_input("Res. Pressure (psi)", value=2800.0, key="pi_pr")
        pwf_pi = pi3.number_input("FBHP (psi)", value=1800.0, key="pi_pwf")
        if st.button("Calculate PI", key="btn_pi"):
            if pr_pi > pwf_pi:
                j_pi = q_pi / (pr_pi - pwf_pi)
                st.info(f"**PI:** {j_pi:.2f} STB/D/psi &nbsp;&nbsp;|&nbsp;&nbsp; **AOF:** {j_pi * pr_pi:.0f} STB/D")

    with st.expander("🔟 Gas Initially In Place (GIIP) - Volumetric"):
        g1, g2, g3, g4, g5 = st.columns(5)
        a_g = g1.number_input("Area (Acres)", value=640.0, key="g_a")
        h_g = g2.number_input("Thickness (ft)", value=50.0, key="g_h")
        p_g = g3.number_input("Porosity (%)", value=15.0, key="g_p")
        sw_g = g4.number_input("Sw (%)", value=20.0, key="g_sw")
        bgi_g = g5.number_input("Bgi (rcf/scf)", value=0.005, key="g_bgi")
        if st.button("Calculate GIIP", key="btn_giip"):
            giip = 43560 * a_g * h_g * (p_g / 100.0) * (1 - sw_g / 100.0) / bgi_g
            st.success(f"**Calculated GIIP for {report_tag}:** {giip / 1e9:.2f} BSCF")

    with st.expander("1️⃣1️⃣ Oil Gravity Converter (API ↔ Specific Gravity) — Live"):
        a1, a2 = st.columns(2)
        api_conv = a1.number_input("Oil API Gravity", value=35.0, key="api_val")
        sg_conv = 141.5 / (131.5 + api_conv)
        a2.info(f"**Specific Gravity (SG):** {sg_conv:.3f} &nbsp;&nbsp;|&nbsp;&nbsp; **Density:** {sg_conv * 62.4:.1f} lb/ft³")

# ================= TAB 8: AI RESERVOIR ADVISOR =================
with tab_ai:
    st.markdown(f"#### 🤖 AI Reservoir Engineering Advisor [{report_tag}]")
    st.caption("Reads live values across PVT, Monte Carlo, AI-DCA, and Economics to deliver immediate engineering diagnostics.")

    st.markdown('<div class="ai-insight-box">', unsafe_allow_html=True)
    st.markdown(ai_reservoir_advisor(st.session_state["ai_state"], api_key=user_api_key))
    st.markdown("</div>", unsafe_allow_html=True)

    ai_q = st.text_area(
        "Ask a specific engineering question about your current parameters or curves:",
        placeholder="مثال: كيف يؤثر خفض ضغط القاع أو رفع حقن الماء على أداء هذا المكمن؟"
    )
    if st.button("✨ Generate AI Engineering Assessment", key="btn_ai_ask"):
        st.markdown(ai_reservoir_advisor(st.session_state["ai_state"], user_prompt=ai_q, api_key=user_api_key))

# ================= FOOTER =================
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    f"""
    <div style="text-align:center;padding:22px;border-top:1px solid rgba(148,163,184,0.18);margin-top:28px;">
        <p style="margin-bottom:8px;font-weight:800;letter-spacing:1px;">
            ⚡ POWERED BY <b style="color:#38bdf8;">NASR BALASH</b>
        </p>
        <p style="font-size:14px;opacity:0.85;margin-bottom:12px;">
            Engineering Equations Reviewed by <b style="color:#38bdf8;">MOHSEN ALI</b>
        </p>
        <div style="font-size:14px;opacity:0.85;display:flex;align-items:center;justify-content:center;">
            Reservoir Engineers &nbsp;|&nbsp; {footer_logo_html} <span style="font-weight:600;">Sirte Oil Company</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
