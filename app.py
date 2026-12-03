import os
import base64
import json
import re
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import requests

# ============================================================
# AQUAGUARD AI | Pakistan Flood Prediction & Response System
# ============================================================
st.set_page_config(
    page_title="AquaGuard AI",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "flood_risk_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "pakistan_flood_unified.csv")
BG_PATH = os.path.join(BASE_DIR, "bg.png")

# ------------------------- Load files -------------------------
@st.cache_resource
def load_model():
    saved = joblib.load(MODEL_PATH)
    return saved["model"], saved["feature_columns"]

@st.cache_data
def load_dataset():
    data = pd.read_csv(DATA_PATH)
    data["District"] = data["District"].astype(str).str.strip()
    data["Province"] = data["Province"].astype(str).str.strip()
    return data

try:
    model, feature_columns = load_model()
    df = load_dataset()
except Exception as exc:
    st.error(f"Project files could not be loaded: {exc}")
    st.info("Ensure app.py, flood_risk_model.pkl and pakistan_flood_unified.csv are in the same GitHub repository folder.")
    st.stop()

# ------------------------- Session state -------------------------
defaults = {
    "page": "Dashboard",
    "last_result": None,
    "rainfall": 50.0,
    "weather_condition": "Cloudy",
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ------------------------- Background -------------------------
if os.path.exists(BG_PATH):
    with open(BG_PATH, "rb") as f:
        bg64 = base64.b64encode(f.read()).decode("utf-8")
    background = f'url("data:image/png;base64,{bg64}")'
else:
    background = "linear-gradient(135deg,#031b19,#073b34)"

# ------------------------- Theme / CSS -------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {{
  --aqua:#35e0bd; --aqua2:#8af5df; --white:#f4fffc;
  --muted:#c6e2da; --panel:rgba(3,31,29,.88);
}}
html, body, [class*="css"] {{font-family:'Inter',sans-serif;}}
.stApp {{
  background-image:linear-gradient(115deg,rgba(1,15,16,.88),rgba(1,35,32,.77)),{background};
  background-size:cover;background-position:center;background-attachment:fixed;
}}
[data-testid="stHeader"] {{background:rgba(0,0,0,0);}}
[data-testid="stToolbar"] {{right:1rem;}}
.block-container {{max-width:1500px;padding-top: 2rem;;padding-bottom:2.4rem;}}
h1,h2,h3,h4,p,label,span,li {{color:var(--white);}}
p,li {{line-height:1.65;}}
small {{color:var(--muted)!important;}}

/* Header */
.brand-wrap {{display:flex;align-items:center;gap:10px;white-space:nowrap;padding:5px 0;}}
.brand-mark {{
  display:inline-flex;align-items:center;justify-content:center;width:42px;height:42px;
  border-radius:13px;background:linear-gradient(135deg,#8af5df,#14b994);
  color:#03241f;font-size:23px;box-shadow:0 0 22px rgba(53,224,189,.30);
}}
.brand-name {{font-size:24px;font-weight:900;letter-spacing:-1px;color:#f4fffc;}}
.brand-name em {{font-style:normal;color:var(--aqua);}}
header-nav {{min-width:0;}}
div[data-testid="stRadio"] {
    padding-top: 18px;
}
div[data-testid="stRadio"] div[role="radiogroup"] {{
  display:flex;flex-wrap:nowrap!important;gap:5px;justify-content:center;align-items:center;
  overflow:visible;width:100%;
}}
div[data-testid="stRadio"] div[role="radiogroup"] label {{
  flex:0 0 auto!important;display:flex;align-items:center;justify-content:center;
  min-height:39px;padding:7px 9px!important;margin:0!important;
  border:1px solid rgba(87,215,188,.30)!important;border-radius:11px!important;
  background:rgba(2,35,32,.76)!important;transition:all .18s ease;
}}
div[data-testid="stRadio"] div[role="radiogroup"] label:hover {{
  border-color:var(--aqua)!important;background:rgba(18,111,94,.65)!important;
}}
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {{
  background:linear-gradient(110deg,#16b994,#48e3c1)!important;
  border-color:#79f5dc!important;box-shadow:0 0 16px rgba(53,224,189,.25);
}}
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {{
  color:#03251f!important;font-weight:800!important;
}}
div[data-testid="stRadio"] div[role="radiogroup"] label p {{
  font-size:11px!important;font-weight:700!important;white-space:nowrap!important;
  margin:0!important;color:#eafff9!important;
}}
div[data-testid="stRadio"] div[role="radiogroup"] label > div:first-child {{
  display:none!important;
}}
/* Selects and inputs */
[data-testid="stSelectbox"] label,[data-testid="stNumberInput"] label,
[data-testid="stTextInput"] label,[data-testid="stSlider"] label {{
  color:#d9fff5!important;font-weight:700!important;
}}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
div[data-testid="stNumberInput"] input {{
  background:rgba(4,37,34,.94)!important;color:#f4fffc!important;
  border:1px solid rgba(72,220,190,.48)!important;border-radius:11px!important;
}}
div[data-baseweb="select"] *,div[data-baseweb="input"] * {{color:#f4fffc!important;}}
div[data-testid="stRadio"] {{color:#f4fffc;}}
/* Buttons */
div.stButton > button,div.stFormSubmitButton > button {{
  background:linear-gradient(105deg,#13b993,#50e5c5)!important;color:#03251f!important;
  border:1px solid rgba(138,245,223,.8)!important;border-radius:11px!important;
  font-weight:800!important;min-height:44px;box-shadow:0 5px 20px rgba(25,205,168,.20);
}}
div.stButton > button:hover,div.stFormSubmitButton > button:hover {{
  background:linear-gradient(105deg,#70f0d6,#a0f9e7)!important;color:#03251f!important;
  transform:translateY(-1px);
}}
/* Panels */
.hero {{padding:62px 24px 34px;max-width:900px;}}
.hero-tag {{display:inline-block;padding:9px 17px;border-radius:30px;color:#8af5df;
  background:rgba(16,190,157,.15);border:1px solid rgba(63,230,194,.60);
  font-size:12px;font-weight:800;letter-spacing:1.4px;}}
.hero-title {{font-size:clamp(48px,6vw,78px);line-height:1.05;font-weight:900;
  letter-spacing:-3px;margin:22px 0 12px;color:#f4fffc;}}
.hero-title em {{font-style:normal;color:var(--aqua);}}
.hero-subtitle {{font-size:24px;font-weight:750;margin:0 0 12px;color:#e8fff8;}}
.hero-copy {{color:#d0e9e2;font-size:16px;line-height:1.8;max-width:700px;}}
.glass-card,.section-card,.metric-card {{
  border:1px solid rgba(103,232,204,.30);border-radius:17px;
  background:rgba(2,29,27,.86);box-shadow:0 10px 35px rgba(0,0,0,.22);
  backdrop-filter:blur(12px);
}}
.glass-card {{min-height:155px;padding:21px 18px;}}
.glass-card .emoji {{font-size:28px;margin-bottom:10px;}}
.glass-card h3 {{font-size:16px;font-weight:800;margin:0 0 7px;}}
.glass-card p {{font-size:12px;color:#c7e5dc;margin:0;line-height:1.55;}}
.section-card {{margin-top:22px;padding:23px 26px;}}
.section-card p {{color:#cfe6df;}}
.section-kicker {{color:#65ebcf;font-size:11px;font-weight:900;letter-spacing:1.5px;text-transform:uppercase;}}
.metric-card {{padding:15px 17px;}}
[data-testid="stMetric"] {{background:rgba(2,35,32,.86);border:1px solid rgba(103,232,204,.25);padding:14px;border-radius:14px;}}
[data-testid="stMetricLabel"] p {{color:#c7e5dc!important;}}
[data-testid="stMetricValue"] {{color:#79f2d8!important;}}
[data-testid="stAlert"] {{border-radius:12px;border:1px solid rgba(90,220,190,.30);}}
[data-testid="stDataFrame"] {{border:1px solid rgba(103,232,204,.3);border-radius:12px;}}
hr {{border-color:rgba(72,220,190,.3);}}
.footer {{text-align:center;padding:27px 10px 8px;color:#c0ded5;font-size:12px;}}
.footer strong {{color:#65ebcf;font-size:15px;}}
.caption-note {{color:#c1ddd5;font-size:12px;}}
@media(max-width:1100px) {{
  div[data-testid="stRadio"] div[role="radiogroup"] {{flex-wrap:wrap!important;}}
  .brand-name {{font-size:20px;}}
}}
</style>
""", unsafe_allow_html=True)

# ------------------------- Navigation -------------------------
pages = [
    "🏠 Home", "🌊 Predict", "🗺️ Pakistan Map", "🌧️ Weather",
    "📊 Analytics", "🤖 AI Agents", "📦 Resources", "🔔 Alerts", "ℹ️ About"
]
page_lookup = {
    "🏠 Home":"Dashboard", "🌊 Predict":"Flood Prediction",
    "🗺️ Pakistan Map":"Pakistan Map", "🌧️ Weather":"Weather",
    "📊 Analytics":"Analytics", "🤖 AI Agents":"AI Agents",
    "📦 Resources":"Resources", "🔔 Alerts":"Alerts", "ℹ️ About":"About"
}
reverse_lookup = {v:k for k,v in page_lookup.items()}
if st.session_state.page not in reverse_lookup:
    st.session_state.page = "Dashboard"

left, nav, right = st.columns([1.65, 9.4, 1.15], vertical_alignment="center")
with left:
    st.markdown(
        '<div class="brand-wrap"><span class="brand-mark">🛡</span>'
        '<div class="brand-name">AquaGuard <em>AI</em></div></div>',
        unsafe_allow_html=True
    )
with nav:
    selected = st.radio(
        "Main navigation", pages,
        index=pages.index(reverse_lookup[st.session_state.page]),
        horizontal=True, label_visibility="collapsed", key="top_navigation"
    )
    st.session_state.page = page_lookup[selected]
with right:
    st.markdown(
        '<div style="text-align:right;color:#8af5df;font-weight:800;font-size:12px;">PAKISTAN<br>FLOOD AI</div>',
        unsafe_allow_html=True
    )
st.divider()

# ------------------------- Helpers -------------------------
def rainfall_status(mm):
    if mm >= 100: return "EXTREME RAINFALL", "High"
    if mm >= 50: return "HEAVY RAINFALL", "Elevated"
    if mm >= 20: return "MODERATE RAINFALL", "Moderate"
    return "LOW RAINFALL", "Low"

def run_flood_prediction(province, district, year, month):
    row = pd.DataFrame(0, index=[0], columns=feature_columns)
    if "Year" in row.columns: row["Year"] = int(year)
    if "Month" in row.columns: row["Month"] = int(month)
    dcol, pcol = "District_" + str(district), "Province_" + str(province)
    if dcol not in row.columns or pcol not in row.columns:
        raise ValueError("Selected district/province is not available in the trained model features.")
    row[dcol] = 1
    row[pcol] = 1
    pred = int(model.predict(row)[0])
    probs = model.predict_proba(row)[0]
    classes = list(model.classes_)
    probability = float(probs[classes.index(1)] * 100) if 1 in classes else 0.0
    return pred, probability

def year_options():
    # Training data ends in 2025. Later years are allowed for demonstration,
    # but must be clearly labelled as extrapolations.
    return list(range(2017, 2036))

def agent_summary(prediction, probability, rainfall):
    weather, _ = rainfall_status(rainfall)
    elevated = prediction == 1 or rainfall >= 100
    return [
        ("🌊 Flood Prediction Agent", "HIGH RISK" if prediction == 1 else "LOWER RISK",
         f"Model flood probability: {probability:.2f}%"),
        ("🌧️ Weather Monitoring Agent", weather, f"Manually entered rainfall: {rainfall:.1f} mm"),
        ("🚑 Emergency Response Agent", "HIGH PRIORITY" if elevated else "NORMAL PRIORITY",
         "Priority is based on the model output and rainfall threshold"),
        ("📦 Resource Allocation Agent", "RESOURCE PLAN READY",
         "Illustrative food, water, medical and rescue resource estimates"),
        ("🧭 Evacuation Planning Agent", "PREPARE EVACUATION" if elevated else "MONITOR",
         "Follow official local-authority evacuation instructions"),
        ("🔔 Public Alert Agent", "RED ALERT" if elevated else "ADVISORY",
         "Demonstration alert only; no real notification is sent"),
        ("🧠 Coordinator Agent", "WORKFLOW COORDINATED",
         "Combines outputs from the other six demonstration agents"),
    ]

def normalize_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())

@st.cache_data(ttl=86400, show_spinner=False)
def get_district_geojson():
    url = "https://raw.githubusercontent.com/PakData/GISData/master/PAK-GeoJSON/PAK_adm3.json"
    response = requests.get(url, timeout=25)
    response.raise_for_status()
    return response.json()

# ------------------------- Dashboard -------------------------
if st.session_state.page == "Dashboard":
    st.markdown("""
    <div class="hero">
      <div class="hero-tag">🛡 &nbsp; AI-POWERED FLOOD PREDICTION</div>
      <div class="hero-title">AquaGuard <em>AI</em></div>
      <div class="hero-subtitle">AI-Powered Flood Prediction System</div>
      <div class="hero-copy">
        Predict district-level flood risk, assess rainfall conditions and coordinate
        disaster-response planning through an AI-powered academic prototype designed for Pakistan.
      </div>
    </div>
    """, unsafe_allow_html=True)
    b1,b2,space = st.columns([1.7,2.1,5.2])
   
    with b1:
        if st.button("🌊  Start Prediction", use_container_width=True):
            st.session_state.page = "Flood Prediction"
            st.session_state.main_navigation = "Flood Prediction"
            st.rerun()

    with b2:
        if st.button("🗺️  Explore Pakistan Map", use_container_width=True):
            st.session_state.page = "Pakistan Map"
            st.session_state.main_navigation = "Pakistan Map"
            st.rerun()

    st.write("")

    cards = [
        ("🌊","Flood Prediction","Estimate district flood risk using the trained Random Forest model."),
        ("🗺️","Pakistan Map","Explore province and district boundaries included in the map layer."),
        ("🌧️","Weather Monitoring","Test rainfall thresholds using manual rainfall input."),
        ("🤖","AI Agents","Run seven cooperating disaster-response demonstration agents."),
        ("🔔","Public Alerts","View example safety messages based on the latest prediction."),
    ]
    cols = st.columns(5)
    for col,(emoji,title,desc) in zip(cols,cards):
        with col:
            st.markdown(f'<div class="glass-card"><div class="emoji">{emoji}</div><h3>{title}</h3><p>{desc}</p></div>',unsafe_allow_html=True)
    st.markdown("""
    <div class="section-card">
      <div class="section-kicker">About the platform</div>
      <h3>Smarter preparation. Safer communities.</h3>
      <p>AquaGuard AI combines a trained machine-learning model with seven demonstration agents
      for weather monitoring, emergency response, resource planning, evacuation planning,
      public alerts and coordination. It is an academic decision-support prototype, not an
      official warning service.</p>
    </div>""",unsafe_allow_html=True)

# ------------------------- Flood Prediction -------------------------
elif st.session_state.page == "Flood Prediction":
    st.title("🌊 Flood Risk Prediction")
    st.write("Select a province, district and month to estimate flood risk with the trained Random Forest model.")
    location_data = df[["District","Province"]].dropna().drop_duplicates()
    provinces = sorted(location_data["Province"].unique())
    with st.form("prediction_form"):
        c1,c2 = st.columns(2)
        with c1:
            province = st.selectbox("🇵🇰 Select Province",provinces,key="pred_province")
            districts = sorted(location_data[location_data["Province"]==province]["District"].unique())
            district = st.selectbox("📍 Select District",districts,key="pred_district")
        with c2:
            years = year_options()
            year = st.selectbox("📅 Select Year",years,index=years.index(2026),key="pred_year")
            month_names = ["January","February","March","April","May","June","July","August","September","October","November","December"]
            month_name = st.selectbox("🗓️ Select Month",month_names,index=6,key="pred_month")
            month = month_names.index(month_name)+1
        submitted = st.form_submit_button("🔍  PREDICT FLOOD RISK",use_container_width=True)
    if year > 2025:
        st.warning("Future-year estimate: the model was trained on data through 2025. For 2026 and later, this is an experimental model estimate, not a validated forecast.")
    if submitted:
        try:
            pred,prob = run_flood_prediction(province,district,year,month)
            st.session_state.last_result = {
                "province":province,"district":district,"year":year,"month":month,
                "month_name":month_name,"prediction":pred,"probability":prob
            }
            st.markdown("---")
            st.subheader(f"Prediction Result — {district}, {province}")
            m1,m2,m3 = st.columns(3)
            m1.metric("Model Flood Probability",f"{prob:.2f}%")
            m2.metric("Predicted Class","Flood" if pred==1 else "No Flood")
            m3.metric("Selected Period",f"{month_name} {year}")
            st.progress(max(0,min(100,int(round(prob)))))
            if pred==1:
                st.error("🚨 HIGH FLOOD RISK PREDICTED")
                st.write("Prepare emergency arrangements and follow official safety instructions.")
            else:
                st.success("✓ LOWER FLOOD RISK PREDICTED")
                st.write("Continue monitoring rainfall conditions and official updates.")
            st.caption("Model inputs: year, month, district and province. Live weather is not connected. This is not an official warning.")
            if year > 2025:
                st.caption("Important: Random Forest models do not reliably extrapolate trends beyond their training years. Treat future-year results as experimental.")
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")
    if st.session_state.last_result:
        last = st.session_state.last_result
        st.info(f"Latest saved result: {last['district']}, {last['province']} — {last['month_name']} {last['year']}")

# ------------------------- Pakistan Map -------------------------
elif st.session_state.page == "Pakistan Map":
    st.title("🗺️ Pakistan — Province & District Explorer")
    st.write("Choose a province to view its administrative district boundaries. The map layer is for geographic reference; dataset coverage is shown separately.")
    provinces = sorted(df["Province"].dropna().astype(str).unique())
    province_choice = st.selectbox("🇵🇰 Choose Province",provinces,key="map_province")
    dataset_districts = sorted(df[df["Province"].astype(str)==province_choice]["District"].dropna().astype(str).unique())
    a,b,c = st.columns(3)
    a.metric("Selected Province",province_choice)
    b.metric("Districts in Flood Dataset",len(dataset_districts))
    c.metric("Map Layer","District boundaries")
    try:
        with st.spinner("Loading Pakistan district boundary map..."):
            geo = get_district_geojson()
        province_alias = {
            "Khyber Pakhtunkhwa":"Khyber-Pakhtunkhwa",
            "Balochistan":"Balochistan",
            "Punjab":"Punjab",
            "Sindh":"Sindh",
        }
        wanted = province_alias.get(province_choice,province_choice)
        features = [f for f in geo.get("features",[]) if
                    normalize_name(f.get("properties",{}).get("NAME_1","")) == normalize_name(wanted)]
        if not features:
            st.warning("Boundary data for this province could not be matched. Showing dataset district coverage below.")
        else:
            filtered_geo = {"type":"FeatureCollection","features":features}
            map_rows = []
            for feature in features:
                props = feature.get("properties",{})
                district_geo_name = props.get("NAME_3","")
                is_in_dataset = normalize_name(district_geo_name) in {normalize_name(x) for x in dataset_districts}
                map_rows.append({"district_geo":district_geo_name,"dataset_status":"In flood dataset" if is_in_dataset else "Boundary only"})
            map_df = pd.DataFrame(map_rows)
            fig = px.choropleth_mapbox(
                map_df,geojson=filtered_geo,locations="district_geo",
                featureidkey="properties.NAME_3",color="dataset_status",
                color_discrete_map={"In flood dataset":"#27d9b5","Boundary only":"#315b56"},
                hover_name="district_geo",mapbox_style="carto-darkmatter",
                center={"lat":30.8 if province_choice=="Punjab" else 29.0,"lon":71.2 if province_choice=="Punjab" else 68.0},
                zoom=4.7 if province_choice=="Punjab" else 4.2,opacity=0.78
            )
            fig.update_traces(marker_line_color="#b9fff0",marker_line_width=0.8)
            fig.update_layout(
                height=610,margin={"r":0,"t":10,"l":0,"b":0},
                paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                font_color="#effff9",legend_title_text="District status"
            )
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":True})
            st.caption("Boundary source: PakData/GISData, derived from GADM administrative boundaries. Dataset matching is based on district-name matching; unmatched names may appear as boundary-only.")
    except Exception as exc:
        st.warning(f"Interactive boundary map could not load ({exc}). You can still view the districts included in the flood dataset below.")
    st.subheader(f"📍 Districts represented in {province_choice} flood data")
    st.dataframe(pd.DataFrame({"District":dataset_districts}),use_container_width=True,hide_index=True)
    st.caption("This map shows administrative boundaries, not live flood extent, river levels or real-time satellite observations.")

# ------------------------- Weather -------------------------
elif st.session_state.page == "Weather":
    st.title("🌧️ Weather Monitoring Agent")
    st.info("Enter rainfall manually to test the Weather Monitoring Agent. Live weather data is not connected.")
    rainfall = st.number_input("🌧️ Rainfall (mm)",min_value=0.0,max_value=1000.0,value=float(st.session_state.rainfall),step=5.0)
    condition = st.selectbox("Weather Condition",["Clear","Cloudy","Light Rain","Heavy Rain"],index=["Clear","Cloudy","Light Rain","Heavy Rain"].index(st.session_state.weather_condition))
    if st.button("CHECK WEATHER STATUS",use_container_width=True):
        st.session_state.rainfall=rainfall
        st.session_state.weather_condition=condition
        status,level=rainfall_status(rainfall)
        if level=="High": st.error(f"⛈️ {status}")
        elif level=="Elevated": st.warning(f"🌧️ {status}")
        elif level=="Moderate": st.info(f"🌦️ {status}")
        else: st.success(f"☀️ {status}")
        x,y=st.columns(2)
        x.metric("Entered Rainfall",f"{rainfall:.1f} mm")
        y.metric("Weather Condition",condition)
        st.caption("These thresholds are simple demonstration rules, not official meteorological warning thresholds.")

# ------------------------- Analytics -------------------------
elif st.session_state.page == "Analytics":
    st.title("📊 Model Performance Analytics")
    st.write("Random Forest model performance on the held-out test dataset.")
    metrics=[("Accuracy","96.73%"),("Precision","99.08%"),("Recall","96.24%"),("F1 Score","97.64%")]
    cols=st.columns(4)
    for col,(name,value) in zip(cols,metrics): col.metric(name,value)
    metrics_df=pd.DataFrame({"Metric":["Accuracy","Precision","Recall","F1 Score"],"Score":[96.73,99.08,96.24,97.64]})
    st.subheader("Performance Comparison")
    chart=px.bar(metrics_df,x="Metric",y="Score",text="Score",range_y=[0,105],color="Metric",
                 color_discrete_sequence=["#21c6a2","#48e1c1","#62b9a9","#8ae8d5"])
    chart.update_layout(showlegend=False,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(2,30,28,.55)",
                        font_color="#effff9",yaxis_title="Score (%)",xaxis_title="")
    st.plotly_chart(chart,use_container_width=True)
    st.subheader("Confusion Matrix")
    confusion_df=pd.DataFrame([[8281,179],[755,19348]],index=["Actual No Flood","Actual Flood"],columns=["Predicted No Flood","Predicted Flood"])
    st.dataframe(confusion_df,use_container_width=True)
    st.caption("Metrics are from the existing model evaluation and are not a guarantee of future performance.")

# ------------------------- AI Agents -------------------------
elif st.session_state.page == "AI Agents":
    st.title("🤖 AquaGuard AI — Multi-Agent Response Center")
    st.write("Run the seven demonstration agents together using a district prediction and rainfall input.")
    last=st.session_state.last_result
    if last is None:
        st.info("No prediction has been run in this session yet. Enter details below to run the model and all agents.")
        location_data=df[["District","Province"]].dropna().drop_duplicates()
        provinces=sorted(location_data["Province"].unique())
        with st.form("agents_form"):
            p=st.selectbox("Province",provinces,key="agent_province")
            dlist=sorted(location_data[location_data["Province"]==p]["District"].unique())
            d=st.selectbox("District",dlist,key="agent_district")
            col1,col2=st.columns(2)
            with col1: y=st.selectbox("Year",year_options(),index=9,key="agent_year")
            with col2: m=st.selectbox("Month",list(range(2017, 2036)), index=9,key="agent_month")
            r=st.number_input("Rainfall (mm)",0.0,1000.0,float(st.session_state.rainfall),5.0,key="agent_rain")
            go=st.form_submit_button("RUN ALL 7 AGENTS",use_container_width=True)
        if go:
            try:
                pred,prob=run_flood_prediction(p,d,y,m)
                st.session_state.last_result={"province":p,"district":d,"year":y,"month":m,"month_name":pd.Timestamp(2000,m,1).strftime("%B"),"prediction":pred,"probability":prob}
                st.session_state.rainfall=r
                st.rerun()
            except Exception as exc: st.error(str(exc))
    else:
        st.success(f"Latest prediction: {last['district']}, {last['province']} — {'HIGH RISK' if last['prediction']==1 else 'LOWER RISK'} ({last['probability']:.2f}% model flood probability)")
        rainfall=st.number_input("Rainfall input for Weather Agent (mm)",0.0,1000.0,float(st.session_state.rainfall),5.0,key="agents_rainfall")
        if st.button("REFRESH ALL 7 AGENTS",use_container_width=True):
            st.session_state.rainfall=rainfall
            st.rerun()
        for i,(agent,status,detail) in enumerate(agent_summary(last["prediction"],last["probability"],rainfall),1):
            with st.container(border=True):
                st.markdown(f"### {i}. {agent}")
                st.markdown(f"**Status:** `{status}`")
                st.caption(detail)
        st.caption("Agent statuses are demonstration logic. Resource estimates are illustrative, and no real public alert is transmitted.")

# ------------------------- Resources -------------------------
elif st.session_state.page == "Resources":
    st.title("📦 Emergency Resource Planning Agent")
    st.info("The quantities below are illustrative planning estimates, not actual government inventory.")
    resources={"🍱 Food Packages":500,"💧 Clean Water Bottles":2000,"🩺 Medical Kits":100,"🚤 Rescue Boats":10,"🏠 Emergency Shelters":5,"🧑‍🚒 Rescue Teams":8}
    cols=st.columns(3)
    for i,(name,quantity) in enumerate(resources.items()):
        with cols[i%3]:
            st.markdown(f'<div class="glass-card"><h3>{name}</h3><div style="font-size:30px;font-weight:900;color:#6ef0d2">{quantity:,}</div><p>Illustrative planning quantity</p></div>',unsafe_allow_html=True)

# ------------------------- Alerts -------------------------
elif st.session_state.page == "Alerts":
    st.title("🔔 Public Safety Alerts")
    last=st.session_state.last_result
    if last and last["prediction"]==1:
        st.error("🚨 RED ALERT — HIGH FLOOD RISK PREDICTED")
        place=f"{last['district']}, {last['province']}"
    else:
        st.warning("⚠️ DEMONSTRATION SAFETY ADVISORY")
        place=f"{last['district']}, {last['province']}" if last else "your area"
    st.markdown(f"""
    <div class="section-card">
      <div class="section-kicker">Flood emergency awareness message</div>
      <h3>Safety information for {place}</h3>
      <p>Residents in vulnerable areas should follow official evacuation instructions.</p>
      <ul>
        <li>Keep essential emergency supplies ready.</li>
        <li>Stay informed through official announcements.</li>
        <li>Never walk or drive through moving flood water.</li>
        <li>Move to higher ground when instructed by local authorities.</li>
      </ul>
    </div>""",unsafe_allow_html=True)
    st.caption("Demonstration message only. This application does not send real public notifications.")

# ------------------------- About -------------------------
elif st.session_state.page == "About":
    st.title("🛡️ About AquaGuard AI")
    st.markdown("""
    <div class="section-card">
      <div class="section-kicker">Project overview</div>
      <h3>AI-Based Multi-Agent Flood Prediction and Disaster Response System for Pakistan</h3>
      <p>AquaGuard AI is an academic decision-support prototype that combines a Random Forest
      flood prediction model with seven rule-based demonstration agents.</p>
    </div>""",unsafe_allow_html=True)
    st.subheader("System components")
    components=[
        ("🌊","Flood Prediction Agent","Uses the trained Random Forest model."),
        ("🌧️","Weather Monitoring Agent","Evaluates manually entered rainfall."),
        ("🚑","Emergency Response Agent","Sets a demonstration response priority."),
        ("📦","Resource Allocation Agent","Shows illustrative resource estimates."),
        ("🧭","Evacuation Planning Agent","Provides preparation guidance."),
        ("🔔","Public Alert Agent","Displays a sample warning message."),
        ("🧠","Coordinator Agent","Combines outputs from the other agents."),
    ]
    for icon,name,desc in components:
        st.markdown(f"**{icon} {name}** — {desc}")
    st.subheader("Important limitations")
    st.markdown("""
    - Model training data covers 2017–2025. Results for 2026 onward are experimental estimates.
    - The prediction model does not use live rainfall or weather readings.
    - Map boundaries are geographic reference data, not live flood extent.
    - Alerts are examples and are not sent to the public.
    - Resource quantities are illustrative, not confirmed inventory.
    """)

# ------------------------- Footer -------------------------
st.markdown("""
<div class="footer">
  <strong>🌊 AquaGuard AI</strong><br>
  AI-Based Multi-Agent Flood Prediction and Disaster Response System for Pakistan<br>
  Together for a Flood-Safe Pakistan
</div>
""",unsafe_allow_html=True)
