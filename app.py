import os
import base64
import joblib
import pandas as pd
import streamlit as st

# =========================================================
# AQUAGUARD AI — Pakistan Flood Prediction & Response System
# =========================================================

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

# -------------------- Load project files --------------------
@st.cache_resource
def load_model():
    saved = joblib.load(MODEL_PATH)
    return saved["model"], saved["feature_columns"]

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)

try:
    model, feature_columns = load_model()
    df = load_dataset()
except Exception as exc:
    st.error(f"Project files could not be loaded: {exc}")
    st.info("Check that the model, dataset, and background image are in the same folder as app.py.")
    st.stop()

# -------------------- Session state --------------------
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"
if "language" not in st.session_state:
    st.session_state.language = "English"
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "rainfall" not in st.session_state:
    st.session_state.rainfall = 50.0
if "weather_condition" not in st.session_state:
    st.session_state.weather_condition = "Cloudy"

# -------------------- Background and styling --------------------
if os.path.exists(BG_PATH):
    with open(BG_PATH, "rb") as image_file:
        bg64 = base64.b64encode(image_file.read()).decode("utf-8")
    background_css = f'url("data:image/png;base64,{bg64}")'
else:
    background_css = "linear-gradient(135deg, #031c19, #062f2a)"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

    :root {{
        --aqua: #28dfbd;
        --aqua-soft: #8cf5df;
        --white: #f3fffc;
        --muted: #c0d9d2;
        --panel: rgba(3, 35, 31, .78);
    }}
    .stApp {{
        background-image:
          linear-gradient(115deg, rgba(1, 18, 17, .88), rgba(2, 38, 33, .68)),
          {background_css};
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    [data-testid="stHeader"] {{ background: rgba(0,0,0,0); }}
    [data-testid="stToolbar"] {{ right: 1rem; }}
    .block-container {{
        max-width: 1450px;
        padding-top: 1.1rem;
        padding-bottom: 2.5rem;
    }}
    html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
    h1, h2, h3, h4, p, label, span {{ color: var(--white); }}
    .brand {{
        font-size: 25px; font-weight: 900; letter-spacing: -.9px;
        color: #f4fffc; padding-top: 7px; white-space: nowrap;
    }}
    .brand span {{ color: var(--aqua); }}
    .brand-mark {{
        display:inline-flex; align-items:center; justify-content:center;
        width:35px; height:35px; margin-right:7px; border-radius:11px;
        color:#03251f; font-size:19px;
        background:linear-gradient(135deg,#8af5dc,#17bd9c);
        box-shadow:0 0 22px rgba(40,223,189,.32);
    }}
    .hero {{
        padding: 68px 28px 45px 28px;
        max-width: 890px;
    }}
    .hero-tag {{
        display:inline-block; padding:9px 17px; border-radius:30px;
        color:#8af5df; background:rgba(16,190,157,.13);
        border:1px solid rgba(63,230,194,.55);
        font-size:12px; font-weight:800; letter-spacing:1.5px;
    }}
    .hero-title {{
        font-size:clamp(48px,6.2vw,78px); line-height:1.05;
        font-weight:900; letter-spacing:-3px; margin:23px 0 12px 0;
        color:#f4fffc;
    }}
    .hero-title span {{ color:var(--aqua); }}
    .hero-subtitle {{
        font-size:25px; font-weight:650; margin:0 0 12px 0;
        color:#e8fff8;
    }}
    .hero-copy {{
        color:#c7e0d8; font-size:16px; line-height:1.8;
        max-width:690px;
    }}
    .glass-card {{
        min-height:166px; padding:22px 18px; text-align:left;
        border:1px solid rgba(103,232,204,.25);
        border-radius:17px; background:rgba(3,34,30,.72);
        box-shadow:0 10px 35px rgba(0,0,0,.18);
        backdrop-filter:blur(12px);
    }}
    .glass-card .emoji {{ font-size:27px; margin-bottom:12px; }}
    .glass-card h3 {{ font-size:16px; font-weight:800; margin:0 0 7px 0; }}
    .glass-card p {{ font-size:12px; color:#b9d9d0; margin:0; line-height:1.5; }}
    .section-card {{
        margin-top:25px; padding:25px 28px;
        border:1px solid rgba(103,232,204,.22);
        border-radius:18px; background:rgba(2,29,26,.72);
    }}
    .section-card p {{ color:#c4ded6; line-height:1.75; }}
    .section-kicker {{
        color:#68e9cf; font-size:12px; font-weight:800;
        letter-spacing:1.6px; text-transform:uppercase;
    }}
    .metric-card {{
        padding:16px; border:1px solid rgba(103,232,204,.22);
        border-radius:14px; background:rgba(2,33,29,.75);
    }}
    div.stButton > button, div.stFormSubmitButton > button {{
        background:linear-gradient(100deg,#1bc6a3,#51e6c5);
        color:#03251f; border:0; border-radius:10px;
        font-weight:800; min-height:44px;
        box-shadow:0 5px 20px rgba(25,205,168,.18);
    }}
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {{
        background:linear-gradient(100deg,#5debd0,#8bf4df);
        color:#03251f; border:0;
    }}
    div[data-testid="stRadio"] > label {{ display:none; }}
    div[data-testid="stRadio"] div[role="radiogroup"] {{
        gap:4px; flex-wrap:wrap; justify-content:center;
    }}
    div[data-testid="stRadio"] div[role="radiogroup"] label {{
        background:rgba(3,42,36,.48); border:1px solid rgba(87,215,188,.15);
        border-radius:9px; padding:7px 10px; margin:0;
    }}
    div[data-testid="stRadio"] div[role="radiogroup"] label p {{
        font-size:12px; font-weight:650; white-space:nowrap;
    }}
    [data-testid="stSelectbox"] label, [data-testid="stNumberInput"] label {{
        color:#d8f4ec !important;
    }}
    [data-testid="stDataFrame"] {{ border:1px solid rgba(103,232,204,.2); }}
    hr {{ border-color:rgba(72,220,190,.22); }}
    footer {{ visibility:hidden; }}
    .footer {{
        text-align:center; padding:28px 10px 8px;
        color:#a9cec3; font-size:12px;
    }}
    .footer strong {{ color:#52e5c5; font-size:15px; }}
    .small-note {{ color:#b5d1c8; font-size:12px; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- Header / navigation --------------------
header_left, header_nav, header_lang = st.columns([2.2, 8.2, 1.5], vertical_alignment="center")
with header_left:
    st.markdown(
        '<div class="brand"><span class="brand-mark">🛡</span>AquaGuard <span>AI</span></div>',
        unsafe_allow_html=True,
    )

pages = [
    "Dashboard", "Flood Prediction", "Pakistan Map", "Weather",
    "Analytics", "AI Agents", "Resources", "Alerts", "About"
]
with header_nav:
    chosen = st.radio(
        "Main navigation",
        pages,
        index=pages.index(st.session_state.page) if st.session_state.page in pages else 0,
        horizontal=True,
        label_visibility="collapsed",
        key="main_navigation",
    )
    st.session_state.page = chosen
with header_lang:
    language = st.selectbox(
        "Language", ["English", "Urdu"], label_visibility="collapsed",
        index=0 if st.session_state.language == "English" else 1,
    )
    st.session_state.language = language

st.divider()

# -------------------- Shared helpers --------------------
def rainfall_status(mm):
    if mm >= 100:
        return "EXTREME RAINFALL", "High"
    if mm >= 50:
        return "HEAVY RAINFALL", "Elevated"
    if mm >= 20:
        return "MODERATE RAINFALL", "Moderate"
    return "LOW RAINFALL", "Low"

def run_flood_prediction(province, district, year, month):
    row = pd.DataFrame(0, index=[0], columns=feature_columns)
    if "Year" in row.columns:
        row["Year"] = year
    if "Month" in row.columns:
        row["Month"] = month
    dcol, pcol = "District_" + district, "Province_" + province
    if dcol not in row.columns or pcol not in row.columns:
        raise ValueError("This district/province combination is not present in the trained model features.")
    row[dcol] = 1
    row[pcol] = 1
    pred = int(model.predict(row)[0])
    probs = model.predict_proba(row)[0]
    classes = list(model.classes_)
    flood_prob = float(probs[classes.index(1)] * 100) if 1 in classes else 0.0
    return pred, flood_prob

def agent_summary(prediction, probability, rainfall):
    weather, _ = rainfall_status(rainfall)
    high = prediction == 1 or rainfall >= 100
    return [
        ("Flood Prediction Agent", "HIGH RISK" if prediction == 1 else "LOWER RISK",
         f"Model flood probability: {probability:.2f}%"),
        ("Weather Monitoring Agent", weather, f"Entered rainfall: {rainfall:.1f} mm"),
        ("Emergency Response Agent", "HIGH PRIORITY" if high else "NORMAL PRIORITY",
         "Response priority based on model result and rainfall threshold"),
        ("Resource Allocation Agent", "RESOURCE PLAN READY",
         "Illustrative food, water, medical and rescue resource estimates"),
        ("Evacuation Planning Agent", "PREPARE EVACUATION" if high else "MONITOR",
         "Follow local authorities and official evacuation instructions"),
        ("Public Alert Agent", "RED ALERT" if high else "ADVISORY",
         "Demonstration alert only; no real notification is sent"),
        ("Coordinator Agent", "WORKFLOW COORDINATED",
         "Combines outputs from the other six demonstration agents"),
    ]

# -------------------- Dashboard home --------------------
if st.session_state.page == "Dashboard":
    st.markdown(
        """
        <div class="hero">
          <div class="hero-tag">🛡 &nbsp; AI-POWERED FLOOD PREDICTION</div>
          <div class="hero-title">AquaGuard <span>AI</span></div>
          <div class="hero-subtitle">AI-Powered Flood Prediction System</div>
          <div class="hero-copy">
            Predict flood risk, monitor rainfall conditions, and support
            disaster-response planning with an AI-powered system designed for Pakistan.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    b1, b2, spacer = st.columns([1.7, 1.9, 5.4])
    with b1:
        if st.button("🌊  Get Started", use_container_width=True):
            st.session_state.page = "Flood Prediction"
            st.rerun()
    with b2:
        if st.button("🇵🇰  Explore Pakistan Data", use_container_width=True):
            st.session_state.page = "Pakistan Map"
            st.rerun()

    st.write("")
    cards = [
        ("🌊", "Flood Prediction", "AI-based district flood-risk estimation"),
        ("🇵🇰", "Pakistan Map", "Explore districts included in the dataset"),
        ("🌧️", "Weather Info", "Check rainfall conditions manually"),
        ("🛡️", "Safety Tips", "Review practical flood-safety guidance"),
        ("🔔", "Public Alerts", "View demonstration warning messages"),
    ]
    cols = st.columns(5)
    for col, (emoji, heading, subtitle) in zip(cols, cards):
        with col:
            st.markdown(
                f'<div class="glass-card"><div class="emoji">{emoji}</div>'
                f'<h3>{heading}</h3><p>{subtitle}</p></div>',
                unsafe_allow_html=True,
            )
    st.markdown(
        """
        <div class="section-card">
          <div class="section-kicker">About the platform</div>
          <h3>Smarter preparation. Safer communities.</h3>
          <p>
            AquaGuard AI combines a trained machine-learning flood prediction model
            with seven demonstration agents for weather monitoring, emergency response,
            resource planning, evacuation planning, public alerts and coordination.
            It is an academic decision-support prototype, not an official warning service.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# -------------------- Flood prediction --------------------
elif st.session_state.page == "Flood Prediction":
    st.title("🌊 Flood Prediction")
    st.write("Choose a location and date to estimate flood risk using the trained Random Forest model.")
    location_data = df[["District", "Province"]].dropna().drop_duplicates()
    provinces = sorted(location_data["Province"].astype(str).unique())
    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            province = st.selectbox("Select Province", provinces)
            districts = sorted(location_data[location_data["Province"].astype(str) == province]["District"].astype(str).unique())
            district = st.selectbox("Select District", districts)
        with c2:
            year = st.selectbox("Select Year", list(range(2017, 2026)), index=8)
            month = st.selectbox("Select Month", list(range(1, 13)), index=6)
        submitted = st.form_submit_button("🔍 Predict Flood Risk", use_container_width=True)
    if submitted:
        try:
            pred, prob = run_flood_prediction(province, district, year, month)
            st.session_state.last_result = {
                "province": province, "district": district, "year": year,
                "month": month, "prediction": pred, "probability": prob,
            }
            if pred == 1:
                st.error("🚨 HIGH FLOOD RISK PREDICTED")
                st.warning("Prepare emergency arrangements and follow official safety instructions.")
            else:
                st.success("✅ LOWER FLOOD RISK PREDICTED")
                st.info("Continue monitoring weather conditions and official updates.")
            m1, m2 = st.columns(2)
            m1.metric("Model Flood Probability", f"{prob:.2f}%")
            m2.metric("Predicted Class", "Flood" if pred == 1 else "No Flood")
            st.progress(max(0, min(100, int(round(prob)))))
            st.caption("The model uses year, month, district and province features. It does not use live weather readings. This is not an official warning.")
        except Exception as exc:
            st.error(str(exc))

# -------------------- Pakistan dataset coverage --------------------
elif st.session_state.page == "Pakistan Map":
    st.title("🇵🇰 Pakistan District Coverage")
    st.write("Explore the districts included in the flood dataset.")
    provinces = sorted(df["Province"].dropna().astype(str).unique())
    province_choice = st.selectbox("Choose Province", provinces)
    district_list = sorted(df[df["Province"].astype(str) == province_choice]["District"].dropna().astype(str).unique())
    a, b = st.columns(2)
    a.metric("Province", province_choice)
    b.metric("Districts in Dataset", len(district_list))
    st.subheader("Available Districts")
    st.dataframe(pd.DataFrame({"District": district_list}), use_container_width=True, hide_index=True)
    st.caption("This page displays dataset coverage, not a live geographic map.")

# -------------------- Weather --------------------
elif st.session_state.page == "Weather":
    st.title("🌧️ Weather Monitoring Agent")
    st.info("Enter rainfall manually to test the Weather Monitoring Agent. Live weather data is not connected.")
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=1000.0, value=float(st.session_state.rainfall), step=5.0)
    condition = st.selectbox("Weather Condition", ["Clear", "Cloudy", "Light Rain", "Heavy Rain"], index=["Clear", "Cloudy", "Light Rain", "Heavy Rain"].index(st.session_state.weather_condition))
    if st.button("Check Weather Status"):
        st.session_state.rainfall = rainfall
        st.session_state.weather_condition = condition
        status, level = rainfall_status(rainfall)
        if level == "High":
            st.error(status)
        elif level == "Elevated":
            st.warning(status)
        elif level == "Moderate":
            st.info(status)
        else:
            st.success(status)
        st.write("Weather condition:", condition)
        st.write("Entered rainfall:", f"{rainfall:.1f} mm")

# -------------------- Analytics --------------------
elif st.session_state.page == "Analytics":
    st.title("📊 Model Performance Analytics")
    st.write("Random Forest model performance on the held-out test dataset.")
    metrics = [("Accuracy", "96.73%"), ("Precision", "99.08%"), ("Recall", "96.24%"), ("F1 Score", "97.64%")]
    metric_cols = st.columns(4)
    for col, (name, value) in zip(metric_cols, metrics):
        col.metric(name, value)
    metrics_df = pd.DataFrame({"Metric": ["Accuracy", "Precision", "Recall", "F1 Score"], "Score": [96.73, 99.08, 96.24, 97.64]})
    st.subheader("Performance Comparison")
    st.bar_chart(metrics_df.set_index("Metric"))
    st.subheader("Confusion Matrix")
    confusion_df = pd.DataFrame([[8281, 179], [755, 19348]], index=["Actual No Flood", "Actual Flood"], columns=["Predicted No Flood", "Predicted Flood"])
    st.dataframe(confusion_df, use_container_width=True)
    st.caption("Metrics are from the existing model evaluation and are not a guarantee of future performance.")

# -------------------- AI Agents --------------------
elif st.session_state.page == "AI Agents":
    st.title("🤖 AquaGuard AI — Multi-Agent Response Center")
    st.write("Seven cooperating demonstration agents support flood-risk assessment and response planning.")
    last = st.session_state.last_result
    if last is None:
        st.info("First run a prediction in the Flood Prediction page. The agents will then use that prediction together with the rainfall value entered below.")
        province = st.selectbox("Province", sorted(df["Province"].dropna().astype(str).unique()), key="agent_province")
        loc = df[df["Province"].astype(str) == province]["District"].dropna().astype(str).unique().tolist()
        district = st.selectbox("District", sorted(loc), key="agent_district")
        year = st.selectbox("Year", list(range(2017, 2026)), index=8, key="agent_year")
        month = st.selectbox("Month", list(range(1, 13)), index=6, key="agent_month")
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=1000.0, value=float(st.session_state.rainfall), step=5.0, key="agent_rainfall")
        if st.button("Run All 7 Agents", use_container_width=True):
            try:
                pred, prob = run_flood_prediction(province, district, year, month)
                st.session_state.last_result = {"province": province, "district": district, "year": year, "month": month, "prediction": pred, "probability": prob}
                st.session_state.rainfall = rainfall
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    else:
        st.success(f"Latest prediction: {last['district']}, {last['province']} — {'HIGH RISK' if last['prediction'] == 1 else 'LOWER RISK'} ({last['probability']:.2f}% model flood probability)")
        rainfall = st.number_input("Rainfall input for Weather Agent (mm)", min_value=0.0, max_value=1000.0, value=float(st.session_state.rainfall), step=5.0, key="agents_rainfall_after")
        if st.button("Run / Refresh All 7 Agents", use_container_width=True):
            st.session_state.rainfall = rainfall
            st.rerun()
        agent_rows = agent_summary(last["prediction"], last["probability"], rainfall)
        for i, (agent, status, detail) in enumerate(agent_rows, start=1):
            with st.container(border=True):
                st.markdown(f"**Agent {i} — {agent}**")
                st.write(f"**Status:** {status}")
                st.caption(detail)
        st.caption("Agent statuses are demonstration logic for this academic prototype. Resource quantities and alerts are not connected to live authorities or inventories.")

# -------------------- Resources --------------------
elif st.session_state.page == "Resources":
    st.title("📦 Emergency Resource Planning Agent")
    st.info("These are illustrative planning quantities, not actual government inventory.")
    resources = {"Food Packages": 500, "Clean Water Bottles": 2000, "Medical Kits": 100, "Rescue Boats": 10, "Emergency Shelters": 5, "Rescue Teams": 8}
    for name, quantity in resources.items():
        st.markdown(f"**{name}:** {quantity:,}")
        st.progress(100)

# -------------------- Alerts --------------------
elif st.session_state.page == "Alerts":
    st.title("🔔 Public Alerts")
    last = st.session_state.last_result
    if last and last["prediction"] == 1:
        st.error("RED ALERT — HIGH FLOOD RISK PREDICTED")
        place = f"{last['district']}, {last['province']}"
    else:
        st.warning("DEMONSTRATION ALERT")
        place = "selected district"
    st.markdown(f"""
    **FLOOD EMERGENCY AWARENESS MESSAGE — {place}**

    Residents in vulnerable areas should follow official evacuation instructions.

    - Keep essential emergency supplies ready.
    - Stay informed through official announcements.
    - Avoid walking or driving through flood water.
    - Follow local rescue authority instructions.
    """)
    st.caption("Demonstration alert only. This application does not transmit real public notifications.")

# -------------------- Safety tips / About --------------------
elif st.session_state.page == "About":
    st.title("🛡️ About AquaGuard AI")
    st.markdown("""
    AquaGuard AI is an academic AI-based flood prediction and disaster-response prototype designed around Pakistan flood data.

    **Main components**
    - Random Forest flood prediction model
    - Weather Monitoring Agent (manual rainfall input)
    - Emergency Response Agent
    - Resource Allocation Agent
    - Evacuation Planning Agent
    - Public Alert Agent
    - Coordinator Agent

    **Important limitations**
    - Weather readings are entered manually; no live weather API is connected.
    - Pakistan coverage shows districts in the dataset, not a live map.
    - Alerts are demonstrations and are not sent to the public.
    - Resource quantities are illustrative, not confirmed inventory.
    """)
    st.markdown('<div class="section-card"><div class="section-kicker">Project mission</div><h3>Together for a Flood-Safe Pakistan</h3><p>Using data and AI to support awareness, preparation and coordinated planning.</p></div>', unsafe_allow_html=True)

# -------------------- Footer --------------------
st.markdown(
    """
    <div class="footer">
      <strong>🌊 AquaGuard AI</strong><br>
      AI-Based Multi-Agent Flood Prediction and Disaster Response System for Pakistan<br>
      Together for a Flood-Safe Pakistan
    </div>
    """,
    unsafe_allow_html=True,
)
