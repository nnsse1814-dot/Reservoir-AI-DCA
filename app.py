import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import plotly.graph_objects as go
from PIL import Image
import base64

# 1. إعدادات الصفحة
st.set_page_config(page_title="Advanced RE Suite", layout="wide", initial_sidebar_state="expanded")

# 2. القاموس (تم تبسيطه للتركيز على واجهة مهندسي المكامن القياسية)
lang = st.sidebar.selectbox("Language / اللغة", ["English", "العربية"])
is_arabic = lang == "العربية"

theme_choice = st.sidebar.selectbox("Theme / المظهر", ["Dark", "Light"])
plot_template = "plotly_dark" if theme_choice == "Dark" else "plotly_white"
st.sidebar.markdown("---")

# 3. محاولة إضافة الشعار (بحجم مصغر واحترافي)
try:
    logo = Image.open('logo.png')
    st.sidebar.image(logo, width=150) # تصغير الشعار هنا
except:
    pass

st.title("🛢️ Advanced Reservoir Engineering Suite" if not is_arabic else "🛢️ حزمة هندسة المكامن المتقدمة")
st.markdown("##### AI-DCA | Volumetrics | PVT Correlations" if not is_arabic else "##### التنبؤ الذكي | الحسابات الحجمية | خصائص الموائع")
st.markdown("---")

def arps_equation(time, qi, b, di):
    b = max(b, 0.001)
    return qi / ((1 + b * di * time)**(1/b))

# 4. الواجهة الجانبية للإدخال
st.sidebar.header("1. Well & Field Info" if not is_arabic else "1. بيانات الحقل والبئر")
# تفريغ الخانات وجعلها Placeholders فقط
field_name = st.sidebar.text_input("Field Name" if not is_arabic else "اسم الحقل", value="", placeholder="e.g., Al-Khair")
well_name = st.sidebar.text_input("Well Name" if not is_arabic else "اسم البئر", value="", placeholder="e.g., A7H-LP3D")

st.sidebar.header("2. Economic Cut-off" if not is_arabic else "2. الحد الاقتصادي")
oil_price = st.sidebar.number_input("Oil Price ($/bbl)" if not is_arabic else "سعر البرميل", value=65.0, step=1.0)
opex_monthly = st.sidebar.number_input("Well OPEX ($/month)" if not is_arabic else "تكلفة التشغيل", value=15000.0, step=500.0)

economic_limit_rate = (opex_monthly / oil_price) / 30.4 if oil_price > 0 else 0
st.sidebar.markdown(f"**Cut-off:** `{economic_limit_rate:.1f} STB/D`")

# المتغير العام للاحتياطي لربطه بين التبويبات
eur_eco_global = 0

# 5. التبويبات العلوية (Tabs) تشبه برامج PVTi / OFM
tab1, tab2, tab3 = st.tabs(["📈 AI-DCA & Economics", "🌍 Volumetrics (OOIP)", "🧪 PVT Tools (Standing)"])

# ================= TAB 1: DCA =================
with tab1:
    st.subheader("Automated Decline Curve Analysis" if not is_arabic else "التحليل الذكي لمنحنيات الهبوط")
    uploaded_file = st.file_uploader("Upload Production Data (Excel/CSV)" if not is_arabic else "رفع ملف بيانات الإنتاج", type=['csv', 'xlsx'])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
        
        with st.expander("🔍 View Raw Data" if not is_arabic else "🔍 معاينة البيانات الخام"):
            st.dataframe(df.head())
        
        c1, c2, c3 = st.columns(3)
        time_col = c1.selectbox("Time/Date Column", df.columns, index=0)
        rate_col = c2.selectbox("Oil Rate Column (STB/D)", df.columns, index=1 if len(df.columns)>1 else 0)
        plot_type = c3.selectbox("Y-Axis Scale", ["Logarithmic", "Linear"])

        if st.button("Run AI DCA Forecast 🚀" if not is_arabic else "تشغيل التنبؤ 🚀"):
            q_data = pd.to_numeric(df[rate_col], errors='coerce').fillna(0).values
            q_data = q_data[q_data > 0] 
            t_data = np.arange(1, len(q_data) + 1) 

            if len(q_data) > 3:
                try:
                    bounds = ([q_data[0]*0.2, 0, 0.001], [q_data[0]*1.5, 1, 0.8])
                    popt, _ = curve_fit(arps_equation, t_data, q_data, bounds=bounds)
                    qi_opt, b_opt, di_opt = popt

                    t_forecast = np.arange(1, max(t_data) + 120)
                    q_forecast = arps_equation(t_forecast, qi_opt, b_opt, di_opt)

                    economic_indices = q_forecast >= economic_limit_rate
                    t_eco = t_forecast[economic_indices]
                    q_eco = q_forecast[economic_indices]

                    if len(t_eco) > 0:
                        eur_eco_global = np.trapz(q_eco, t_eco) * 30.4
                        life_years = (max(t_eco) - max(t_data)) / 12
                    else:
                        eur_eco_global, life_years = 0, 0

                    st.markdown("---")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Initial Rate (qi)", f"{qi_opt:.0f} STB/D")
                    m2.metric("b-factor & di", f"b={b_opt:.2f} | di={di_opt:.3f}")
                    m3.metric("Remaining Life", f"{life_years:.1f} Years")
                    m4.metric("Economic EUR", f"{eur_eco_global/1000:.1f} MSTB")

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=t_data, y=q_data, mode='markers', name='Actual', marker=dict(color='gray', size=5)))
                    fig.add_trace(go.Scatter(x=t_eco, y=q_eco, mode='lines', name='AI Forecast', line=dict(color='red', width=3)))
                    fig.add_hline(y=economic_limit_rate, line_dash="dot", line_color="orange", annotation_text="Economic Limit")

                    fig.update_layout(title=f"Production Forecast: {well_name}",
                                      xaxis_title="Months", yaxis_title="Rate (STB/D)",
                                      yaxis_type="log" if plot_type == "Logarithmic" else "linear", 
                                      template=plot_template)
                    st.plotly_chart(fig, use_container_width=True)

                except Exception as e:
                    st.error("Data error. Cannot fit curve.")
            else:
                st.warning("Not enough data.")
    else:
        st.info("Upload data to run DCA." if not is_arabic else "قم برفع البيانات للبدء بالتحليل.")

# ================= TAB 2: VOLUMETRICS =================
with tab2:
    st.subheader("Volumetrics & Recovery Factor" if not is_arabic else "الحسابات الحجمية ومعامل الاستخلاص")
    v1, v2, v3, v4, v5 = st.columns(5)
    area = v1.number_input("Area (Acres)", value=100.0)
    thickness = v2.number_input("Thickness (ft)", value=50.0)
    poro = v3.number_input("Porosity (%)", value=15.0)
    sw = v4.number_input("Sw (%)", value=25.0)
    boi = v5.number_input("Boi (rb/stb)", value=1.2)
    
    ooip = 7758 * area * thickness * (poro/100) * (1 - sw/100) / boi
    
    st.markdown("---")
    col_o, col_r = st.columns(2)
    col_o.metric("Calculated OOIP", f"{ooip/1_000_000:.2f} MMSTB")
    
    if eur_eco_global > 0:
        rf = (eur_eco_global / ooip) * 100
        col_r.metric("Estimated Recovery Factor (RF)", f"{rf:.1f} %", "Based on AI-DCA EUR")
    else:
        col_r.info("Run DCA in Tab 1 to calculate Recovery Factor automatically.")

# ================= TAB 3: PVT TOOLS =================
with tab3:
    st.subheader("Fluid Properties (Standing Correlation)" if not is_arabic else "خصائص الموائع (معادلة ستاندينق)")
    p1, p2, p3, p4 = st.columns(4)
    api = p1.number_input("Oil Gravity (API)", value=35.0)
    yg = p2.number_input("Gas Gravity (γg)", value=0.75)
    temp = p3.number_input("Res. Temp (°F)", value=180.0)
    rs = p4.number_input("Solution GOR (scf/stb)", value=500.0)
    
    # Standing Bubble Point Calculation
    a = 0.00091 * temp - 0.0125 * api
    pb = 18.2 * (((rs / yg)**0.83) * (10**a) - 1.4)
    
    st.markdown("---")
    st.metric("Estimated Bubble Point (Pb)", f"{pb:.0f} psi")
    st.caption("Calculated using Standing's Correlation for Black Oil systems.")

# 6. حقوق الملكية في الأسفل
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #888888; padding: 10px; font-family: Arial, sans-serif;">
        <p>Engineered & Developed by <b style="color: #2e6c80; font-size: 16px;">NASR MIFTAH BALASH</b><br>
        <span style="font-size: 13px;">Reservoir Engineer | Sirte Oil Company</span></p>
    </div>
    """,
    unsafe_allow_html=True
)
