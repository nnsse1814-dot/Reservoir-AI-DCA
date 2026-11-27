import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import plotly.graph_objects as go
from PIL import Image
import base64

# 1. إعدادات الصفحة الأولية
st.set_page_config(page_title="Sirte Smart DCA", layout="wide", initial_sidebar_state="expanded")

# 2. قاموس اللغات (الترجمة المدمجة)
translations = {
    "English": {
        "title": "🛢️ Universal Smart DCA & Economics",
        "subtitle": "Automated Decline Curve Analysis for Any Oil Field",
        "field_info": "1. Well & Field Info",
        "field_name": "Field Name (e.g., Al-Khair)",
        "well_name": "Well Name (e.g., A7H-LP3D)",
        "data_input": "2. Data Input",
        "upload_msg": "Upload Production Data (Excel/CSV)",
        "economics": "3. Economics (Cut-off)",
        "oil_price": "Oil Price ($/bbl)",
        "opex": "Well OPEX ($/month)",
        "cut_off": "Cut-off Rate:",
        "data_preview": "Data Preview",
        "time_col": "Select Time/Date Column",
        "rate_col": "Select Oil Rate Column",
        "run_btn": "Run AI DCA Forecast 🚀",
        "results": "Results for Well",
        "qi": "Optimal Initial Rate (qi)",
        "b_di": "Decline (di) & b-factor",
        "life": "Remaining Economic Life",
        "eur": "Estimated Economic EUR",
        "years": "Years",
        "chart_title": "Production Forecast",
        "time_axis": "Producing Months",
        "rate_axis": "Oil Rate (STB/D)",
        "actual": "Actual Production",
        "forecast": "AI DCA Forecast",
        "limit": "Economic Limit",
        "no_data": "Not enough data points to run DCA.",
        "error": "Error fitting the curve. Data might be too erratic.",
        "start_msg": "👈 Please upload a production data file from the sidebar to begin."
    },
    "العربية": {
        "title": "🛢️ التحليل الذكي لمنحنيات الهبوط (DCA) والاقتصاديات",
        "subtitle": "تنبؤ آلي بالإنتاج لأي حقل نفطي",
        "field_info": "1. بيانات الحقل والبئر",
        "field_name": "اسم الحقل (مثال: الخير)",
        "well_name": "اسم البئر (مثال: A7H-LP3D)",
        "data_input": "2. إدخال البيانات",
        "upload_msg": "ارفع ملف بيانات الإنتاج (Excel/CSV)",
        "economics": "3. الاقتصاديات (الحد الاقتصادي)",
        "oil_price": "سعر برميل النفط ($/bbl)",
        "opex": "تكلفة التشغيل الشهرية ($/month)",
        "cut_off": "حد الإنتاج الاقتصادي:",
        "data_preview": "معاينة البيانات",
        "time_col": "اختر عمود الوقت/التاريخ",
        "rate_col": "اختر عمود معدل الإنتاج",
        "run_btn": "تشغيل التنبؤ الذكي 🚀",
        "results": "النتائج الخاصة بالبئر",
        "qi": "معدل الإنتاج الأولي (qi)",
        "b_di": "معامل الانحدار (di) و (b)",
        "life": "العمر الاقتصادي المتبقي",
        "eur": "الاحتياطي المسترد المتوقع (EUR)",
        "years": "سنوات",
        "chart_title": "توقعات الإنتاج",
        "time_axis": "أشهر الإنتاج",
        "rate_axis": "معدل الإنتاج (برميل/يوم)",
        "actual": "الإنتاج الفعلي",
        "forecast": "تنبؤ الذكاء الاصطناعي",
        "limit": "الحد الاقتصادي",
        "no_data": "لا توجد بيانات كافية لإجراء التحليل.",
        "error": "حدث خطأ أثناء المطابقة. تأكد من جودة البيانات.",
        "start_msg": "👈 يرجى رفع ملف بيانات الإنتاج من القائمة الجانبية للبدء."
    }
}

# 3. إعدادات اللغة والوضع (Theme)
st.sidebar.markdown("### Settings / الإعدادات")
col_lang, col_theme = st.sidebar.columns(2)
lang = col_lang.selectbox("Language / اللغة", ["English", "العربية"])
t = translations[lang]

theme_choice = col_theme.selectbox("Theme / المظهر", ["Dark", "Light"])
plot_template = "plotly_dark" if theme_choice == "Dark" else "plotly_white"

st.sidebar.markdown("---")

# 4. محاولة إضافة الشعار
try:
    logo = Image.open('logo.png')
    st.sidebar.image(logo, use_container_width=True)
except:
    pass

st.title(t["title"])
st.markdown(f"### {t['subtitle']}")
st.markdown("---")

# 5. معادلة Arps
def arps_equation(time, qi, b, di):
    b = max(b, 0.001)
    return qi / ((1 + b * di * time)**(1/b))

# 6. الواجهة الجانبية للإدخال
st.sidebar.header(t["field_info"])
field_name = st.sidebar.text_input(t["field_name"], "Al-Khair" if lang=="English" else "الخير")
well_name = st.sidebar.text_input(t["well_name"], "A7H-LP3D")

st.sidebar.header(t["data_input"])
uploaded_file = st.sidebar.file_uploader(t["upload_msg"], type=['csv', 'xlsx'])

st.sidebar.header(t["economics"])
oil_price = st.sidebar.number_input(t["oil_price"], value=65.0, step=1.0)
opex_monthly = st.sidebar.number_input(t["opex"], value=15000.0, step=500.0)

if oil_price > 0:
    economic_limit_rate = (opex_monthly / oil_price) / 30.4
else:
    economic_limit_rate = 0

st.sidebar.markdown(f"**{t['cut_off']}** `{economic_limit_rate:.1f} STB/D`")

# 7. معالجة البيانات والمحاكاة
if uploaded_file:
    if uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
    
    st.write(f"### {t['data_preview']}")
    st.dataframe(df.head(3))
    
    c1, c2 = st.columns(2)
    time_col = c1.selectbox(t["time_col"], df.columns, index=0)
    rate_col = c2.selectbox(t["rate_col"], df.columns, index=1 if len(df.columns)>1 else 0)

    if st.button(t["run_btn"]):
        q_data = pd.to_numeric(df[rate_col], errors='coerce').fillna(0).values
        q_data = q_data[q_data > 0] 
        t_data = np.arange(1, len(q_data) + 1) 

        if len(q_data) > 3:
            try:
                # الذكاء الاصطناعي للمطابقة
                bounds = ([q_data[0]*0.2, 0, 0.001], [q_data[0]*1.5, 1, 0.8])
                popt, _ = curve_fit(arps_equation, t_data, q_data, bounds=bounds)
                qi_opt, b_opt, di_opt = popt

                t_forecast = np.arange(1, max(t_data) + 120)
                q_forecast = arps_equation(t_forecast, qi_opt, b_opt, di_opt)

                economic_indices = q_forecast >= economic_limit_rate
                t_eco = t_forecast[economic_indices]
                q_eco = q_forecast[economic_indices]

                if len(t_eco) > 0:
                    eur_eco = np.trapz(q_eco, t_eco) * 30.4
                    life_years = (max(t_eco) - max(t_data)) / 12
                else:
                    eur_eco, life_years = 0, 0

                st.markdown("---")
                st.markdown(f"### {t['results']}: {well_name} | Field: {field_name}")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric(t["qi"], f"{qi_opt:.0f} STB/D")
                m2.metric(t["b_di"], f"{di_opt:.3f} | b={b_opt:.2f}")
                m3.metric(t["life"], f"{life_years:.1f} {t['years']}")
                m4.metric(t["eur"], f"{eur_eco/1000:.1f} MSTB")

                # رسم المخطط التفاعلي
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=t_data, y=q_data, mode='markers', name=t['actual'], marker=dict(color='gray', size=5)))
                fig.add_trace(go.Scatter(x=t_eco, y=q_eco, mode='lines', name=t['forecast'], line=dict(color='red', width=3)))
                fig.add_hline(y=economic_limit_rate, line_dash="dot", line_color="orange", annotation_text=t['limit'])

                fig.update_layout(title=f"{t['chart_title']} - {well_name}",
                                  xaxis_title=t['time_axis'], yaxis_title=t['rate_axis'],
                                  yaxis_type="log", template=plot_template)
                st.plotly_chart(fig, use_container_width=True)

                # 8. توليد تقرير الطباعة (PDF)
                st.markdown("---")
                st.markdown("### Export Report")
                
                html_report = f"""
                <html dir="ltr">
                <head>
                <style>
                    body {{ font-family: Arial, sans-serif; padding: 20px; }}
                    h1 {{ color: #2e6c80; }}
                    .summary-box {{ background-color: #f2f2f2; padding: 15px; border-radius: 5px; }}
                    table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
                    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                    th {{ background-color: #2e6c80; color: white; }}
                </style>
                </head>
                <body>
                    <h1>Reservoir Engineering Report: AI-DCA</h1>
                    <div class="summary-box">
                        <p><strong>Field:</strong> {field_name}</p>
                        <p><strong>Well:</strong> {well_name}</p>
                        <p><strong>Analysis Date:</strong> Generated via Smart DCA Engine</p>
                    </div>
                    <h3>Economic Parameters</h3>
                    <table>
                        <tr><th>Oil Price</th><th>Well OPEX</th><th>Economic Limit</th></tr>
                        <tr><td>${oil_price}/bbl</td><td>${opex_monthly}/month</td><td>{economic_limit_rate:.1f} STB/D</td></tr>
                    </table>
                    <h3>Forecast Results</h3>
                    <table>
                        <tr><th>Initial Rate (qi)</th><th>Decline Rate (di)</th><th>b-factor</th><th>Remaining Life</th><th>Estimated EUR</th></tr>
                        <tr><td>{qi_opt:.0f} STB/D</td><td>{di_opt:.3f}/month</td><td>{b_opt:.2f}</td><td>{life_years:.1f} Years</td><td>{eur_eco/1000:.1f} MSTB</td></tr>
                    </table>
                    <br>
                    <p style="text-align: center; color: gray; font-size: 12px; margin-top: 50px;">
                        Report Generated by AI-DCA Software<br>Developed by: NASR MIFTAH BALASH
                    </p>
                </body>
                </html>
                """
                
                b64 = base64.b64encode(html_report.encode('utf-8')).decode()
                href = f'<a href="data:text/html;base64,{b64}" download="DCA_Report_{well_name}.html" target="_blank">📄 Download Report for PDF Printing (Click here, then press Ctrl+P)</a>'
                st.markdown(href, unsafe_allow_html=True)

            except Exception as e:
                st.error(t["error"])
        else:
            st.warning(t["no_data"])
else:
    st.info(t["start_msg"])

# 9. حقوق الملكية للمهندس نصر بلاش
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #888888; padding: 20px; font-family: Arial, sans-serif;">
        <p>Developed & Engineered by <b style="color: #2e6c80; font-size: 16px;">NASR MIFTAH BALASH</b><br>
        <span style="font-size: 14px;">Reservoir Engineer | Sirte Oil Company</span></p>
    </div>
    """,
    unsafe_allow_html=True
)
