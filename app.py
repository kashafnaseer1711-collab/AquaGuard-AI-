import os
import base64
import pickle
import joblib
import requests
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# AQUAGUARD AI — PAKISTAN FLOOD RISK & RESPONSE DASHBOARD
# =========================================================
st.set_page_config(
    page_title="AquaGuard AI | Pakistan Flood Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "flood_risk_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "pakistan_flood_unified.csv")
BG_PATH = os.path.join(BASE_DIR, "bg.png")

# ---------- Theme ----------
def inject_css():
    bg_css = ""
    if os.path.exists(BG_PATH):
        with open(BG_PATH, "rb") as image_file:
            bg64 = base64.b64encode(image_file.read()).decode("utf-8")
        bg_css = f"""
        .stApp {{
            background:
              linear-gradient(115deg, rgba(2, 20, 24, .91), rgba(3, 42, 43, .84)),
              url("data:image/png;base64,{bg64}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        """
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        :root {
          --bg:#061b1d; --panel:rgba(9,42,43,.82); --panel2:rgba(12,58,56,.78);
          --mint:#b9f5df; --green:#21c995; --green2:#0f9f78; --white:#f4fffb;
          --muted:#c4d9d3; --line:rgba(169,235,213,.20);
        }
        html, body, [class*="css"] {font-family:'Inter',sans-serif;}
        .stApp {background:radial-gradient(circle at 75% 5%,#124c46 0,#071f21 42%,#041416 100%); color:var(--white);}
        .block-container {padding-top:1.0rem!important; padding-bottom:2.4rem; max-width:1450px;}
        header[data-testid="stHeader"] {background:transparent;}
        #MainMenu, footer {visibility:hidden;}
        h1,h2,h3,h4,p,label,span,div {color:inherit;}
        h1 {color:#effff9!important; font-weight:800!important; letter-spacing:-1.1px;}
        h2,h3 {color:#dffff2!important; font-weight:700!important;}
        p, .stMarkdown, .stCaption {color:#d0e5df;}
        .brand-wrap {display:flex; align-items:center; gap:13px; padding:3px 0 4px 2px;}
        .brand-mark {width:48px;height:48px;border-radius:15px;display:flex;align-items:center;justify-content:center;
          background:linear-gradient(145deg,#35e0ae,#087d70);box-shadow:0 8px 25px #0bc99a38;font-size:27px;}
        .brand-name {font-size:25px;font-weight:800;letter-spacing:-.7px;color:#f4fffb;line-height:1.05;}
        .brand-sub {font-size:10px;letter-spacing:2px;color:#9dd7c6;text-transform:uppercase;margin-top:5px;}
        .nav-shell {margin-top:8px;margin-bottom:18px;padding:7px 10px;border:1px solid var(--line);
          border-radius:16px;background:rgba(4,28,30,.88);box-shadow:0 10px 30px #00000020;}
        div[data-testid="stRadio"] {padding:0!important;}
        div[data-testid="stRadio"] > label {display:none!important;}
        div[data-testid="stRadio"] div[role="radiogroup"] {
          display:flex!important; flex-direction:row!important; flex-wrap:wrap!important;
          align-items:center!important; gap:6px!important;
        }
        div[data-testid="stRadio"] div[role="radiogroup"] > label {
          background:transparent!important;border:1px solid transparent!important;border-radius:11px!important;
          padding:8px 13px!important;margin:0!important;min-height:38px!important;
          color:#f5fffb!important;transition:all .18s ease!important;
        }
        div[data-testid="stRadio"] div[role="radiogroup"] > label p,
        div[data-testid="stRadio"] div[role="radiogroup"] > label span {color:#f5fffb!important;font-weight:600!important;font-size:13px!important;}
        div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
          background:linear-gradient(135deg,#19b98d,#087d6b)!important;border-color:#5ce7bb!important;
          box-shadow:0 5px 16px #10b98a35!important;
        }
        div[data-testid="stRadio"] div[role="radiogroup"] > label:hover {
          background:rgba(39,190,148,.18)!important;border-color:rgba(92,231,187,.45)!important;
        }
        div[data-testid="stRadio"] input {accent-color:#20c995!important;}
        .hero {padding:32px 34px;border:1px solid rgba(155,232,209,.22);border-radius:24px;
          background:linear-gradient(115deg,rgba(5,36,37,.94),rgba(9,76,65,.76));
          box-shadow:0 18px 55px #0000002b;margin:6px 0 22px;}
        .eyebrow {color:#74e7c1;font-size:11px;font-weight:800;letter-spacing:2.2px;text-transform:uppercase;margin-bottom:12px;}
        .hero-title {font-size:clamp(30px,4vw,48px);font-weight:800;line-height:1.12;color:#f3fffa;margin:0 0 12px;}
        .hero-copy {font-size:15px;line-height:1.7;color:#cce5dc;max-width:760px;}
        .glass-card,.section-card {background:linear-gradient(145deg,rgba(12,55,54,.88),rgba(6,35,37,.88));
          border:1px solid rgba(160,230,207,.18);border-radius:18px;padding:20px;height:100%;
          box-shadow:0 12px 30px #0000001c;}
        .glass-card .emoji {font-size:27px;margin-bottom:10px;}
        .glass-card h3 {font-size:16px;margin:0 0 8px;color:#effff9;}
        .glass-card p {font-size:12px;line-height:1.6;color:#bdd6ce;margin:0;}
        .section-kicker {font-size:10px;letter-spacing:2px;text-transform:uppercase;color:#69dcb6;font-weight:800;margin-bottom:9px;}
        .stButton > button, .stFormSubmitButton > button {
          background:linear-gradient(135deg,#20c995,#0b9477)!important;color:#032a25!important;
          border:1px solid #6ce8c1!important;border-radius:12px!important;font-weight:800!important;
          min-height:43px!important;box-shadow:0 7px 20px #0ab98a2c!important;transition:all .18s ease!important;
        }
        .stButton > button:hover, .stFormSubmitButton > button:hover {
          background:linear-gradient(135deg,#8bf0ce,#27c99b)!important;color:#032a25!important;
          border-color:#b5ffe6!important;transform:translateY(-1px);
        }
        .stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"] > div,
        .stDateInput input,.stTextArea textarea {
          background:#f4fffb!important;color:#103b34!important;border:1px solid #8bcdb8!important;border-radius:10px!important;
        }
        div[data-baseweb="popover"] * {color:#123d35!important;}
        .stSelectbox label,.stNumberInput label,.stTextInput label,.stSlider label,
        .stRadio label,.stCheckbox label {color:#e9fff7!important;font-weight:600!important;}
        [data-testid="stMetric"] {background:rgba(9,55,51,.82);border:1px solid var(--line);padding:15px;border-radius:15px;}
        [data-testid="stMetricLabel"] p {color:#b9ddd1!important;}
        [data-testid="stMetricValue"] {color:#effff9!important;}
        .stAlert {border-radius:13px;}
        hr {border-color:rgba(170,235,214,.18)!important;}
        .small-note {font-size:11px;color:#a9c9bf;}
        @media(max-width:700px) {
          .block-container {padding-top:.5rem!important;}
          .brand-name {font-size:22px;}
          .hero {padding:23px 20px;}
          div[data-testid="stRadio"] div[role="radiogroup"] > label {padding:7px 9px!important;}
        }
        """ + bg_css + """
        </style>
        """,
        unsafe_allow_html=True,
    )

inject_css()

# ---------- Load data and model ----------
@st.cache_data(show_spinner=False)
def load_data():
    if not os.path.exists(DATA_PATH):
        return pd.DataFrame()
    data = pd.read_csv(DATA_PATH)
    if "Year" in data:
        data["Year"] = pd.to_numeric(data["Year"], errors="coerce")
    if "District" in data:
        data["District"] = data["District"].astype(str).str.strip()
    if "Province" in data:
        data["Province"] = data["Province"].astype(str).str.strip()
    return data

@st.cache_resource(show_spinner="Loading trained flood-risk model...")
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        saved = joblib.load(MODEL_PATH)
    except Exception:
        with open(MODEL_PATH, "rb") as f:
            saved = pickle.load(f)
    if isinstance(saved, dict):
        return saved.get("model"), saved.get("feature_columns", [])
    return saved, []

df = load_data()
model_bundle = load_model()
model = model_bundle[0] if model_bundle else None
feature_columns = model_bundle[1] if model_bundle else []

if "page" not in st.session_state:
    st.session_state.page = "Home"
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "main_navigation" not in st.session_state:
    st.session_state.main_navigation = "Home"

PAGES = [
    "Home", "Flood Prediction", "Pakistan Map", "Weather Monitoring",
    "Analytics", "AI Agents", "Resources", "Public Alerts", "About"
]
ICONS = {
    "Home":"⌂ Home", "Flood Prediction":"🌊 Prediction", "Pakistan Map":"🗺️ Pakistan Map",
    "Weather Monitoring":"🌧️ Weather", "Analytics":"📊 Analytics", "AI Agents":"🤖 AI Agents",
    "Resources":"📦 Resources", "Public Alerts":"🔔 Alerts", "About":"ⓘ About"
}

# ---------- Header and navigation ----------
st.markdown(
    """
    <div class="brand-wrap">
      <div class="brand-mark">🌊</div>
      <div><div class="brand-name">AquaGuard AI</div>
      <div class="brand-sub">Pakistan Flood Intelligence & Response</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown('<div class="nav-shell">', unsafe_allow_html=True)
nav_options = [ICONS[p] for p in PAGES]
current_label = ICONS.get(st.session_state.page, ICONS["Home"])
if current_label not in nav_options:
    current_label = nav_options[0]
selected_label = st.radio(
    "Main navigation",
    nav_options,
    index=nav_options.index(current_label),
    horizontal=True,
    label_visibility="collapsed",
    key="main_navigation_radio",
)
selected_page = PAGES[nav_options.index(selected_label)]
if selected_page != st.session_state.page:
    st.session_state.page = selected_page
    st.rerun()
st.markdown("</div>", unsafe_allow_html=True)

# ---------- Prediction helper ----------
def run_flood_prediction(province, district, year, month):
    if model is None:
        raise RuntimeError("Trained model file was not loaded. Check flood_risk_model.pkl in the app folder.")
    row = pd.DataFrame(0, index=[0], columns=feature_columns)
    if "Year" in row.columns:
        row.loc[0, "Year"] = year
    if "Month" in row.columns:
        row.loc[0, "Month"] = month
    # One-hot encoded training columns
    district_col = district
    province_col = province
    if district_col in row.columns:
        row.loc[0, district_col] = 1
    if province_col in row.columns:
        row.loc[0, province_col] = 1
    # Also support prefixed one-hot feature names if present
    for col in row.columns:
        low = str(col).lower()
        if low in (f"district_{district}".lower(), f"district {district}".lower()):
            row.loc[0, col] = 1
        if low in (f"province_{province}".lower(), f"province {province}".lower()):
            row.loc[0, col] = 1
    prediction = int(model.predict(row)[0])
    probability = 0.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(row)[0]
        classes = list(getattr(model, "classes_", []))
        probability = float(probs[classes.index(1)] * 100) if 1 in classes else float(probs[-1] * 100)
    else:
        probability = 100.0 if prediction == 1 else 0.0
    return prediction, probability

def year_options():
    return list(range(2017, 2036))

# ---------- Home ----------
if st.session_state.page == "Home":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">AI-powered disaster decision support</div>
          <div class="hero-title">Predict risk. Prepare faster.<br>Protect communities.</div>
          <div class="hero-copy">AquaGuard AI combines a trained machine-learning model with a set of
          disaster-response demonstration agents to support flood preparedness across Pakistan.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    b1, b2 = st.columns(2, gap="large")
    with b1:
        if st.button("🌊  Start Prediction", use_container_width=True, key="home_prediction"):
            st.session_state.page = "Flood Prediction"
            st.session_state.main_navigation_radio = ICONS["Flood Prediction"]
            st.rerun()
    with b2:
        if st.button("🗺️  Explore Pakistan Map", use_container_width=True, key="home_map"):
            st.session_state.page = "Pakistan Map"
            st.session_state.main_navigation_radio = ICONS["Pakistan Map"]
            st.rerun()
    st.write("")
    cards = [
        ("🌊", "Flood Prediction", "Estimate district flood risk using the trained Random Forest model."),
        ("🗺️", "Pakistan Map", "Explore province and district boundaries included in the map layer."),
        ("🌧️", "Weather Monitoring", "Test rainfall thresholds using manual rainfall input."),
        ("🤖", "AI Agents", "Explore seven cooperating disaster-response demonstration agents."),
        ("🔔", "Public Alerts", "View sample safety advisories based on a prediction."),
    ]
    cols = st.columns(5)
    for col, (emoji, title, desc) in zip(cols, cards):
        with col:
            st.markdown(
                f'<div class="glass-card"><div class="emoji">{emoji}</div><h3>{title}</h3><p>{desc}</p></div>',
                unsafe_allow_html=True,
            )
    st.markdown(
        """
        <div class="section-card" style="margin-top:20px">
          <div class="section-kicker">About the platform</div>
          <h3>Smarter preparation. Safer communities.</h3>
          <p>AquaGuard AI combines a trained machine-learning model with seven demonstration agents
          for weather monitoring, emergency response, resource planning, evacuation planning,
          public alerts and coordination. It is an academic decision-support prototype, not an
          official warning service.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------- Flood Prediction ----------
elif st.session_state.page == "Flood Prediction":
    st.title("🌊 Flood Risk Prediction")
    st.write("Select a province, district and month to estimate flood risk with the trained Random Forest model.")
    if df.empty or not {"District", "Province"}.issubset(df.columns):
        st.error("Dataset not found or required District/Province columns are missing.")
    elif model is None:
        st.error("Model file could not be loaded. Confirm flood_risk_model.pkl is in the same folder as app.py.")
    else:
        location_data = df[["District", "Province"]].dropna().drop_duplicates()
        provinces = sorted(location_data["Province"].unique())
        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            with c1:
                province = st.selectbox("🇵🇰 Select Province", provinces, key="pred_province")
                districts = sorted(location_data[location_data["Province"] == province]["District"].unique())
                district = st.selectbox("📍 Select District", districts, key="pred_district")
            with c2:
                years = year_options()
                year = st.selectbox("📅 Select Year", years, index=years.index(2026), key="pred_year")
                month_names = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
                month_name = st.selectbox("🗓️ Select Month", month_names, index=6, key="pred_month")
                month = month_names.index(month_name) + 1
            submitted = st.form_submit_button("🔍  PREDICT FLOOD RISK", use_container_width=True)
        if year > 2025:
            st.warning("Future-year estimate: the model was trained on data through 2025. For 2026 and later, this is an experimental model estimate, not a validated forecast.")
        if submitted:
            try:
                pred, prob = run_flood_prediction(province, district, year, month)
                st.session_state.last_result = {
                    "province": province, "district": district, "year": year, "month": month,
                    "month_name": month_name, "prediction": pred, "probability": prob
                }
                st.markdown("---")
                st.subheader(f"Prediction Result — {district}, {province}")
                m1, m2, m3 = st.columns(3)
                m1.metric("Model Flood Probability", f"{prob:.2f}%")
                m2.metric("Predicted Class", "Flood" if pred == 1 else "No Flood")
                m3.metric("Selected Period", f"{month_name} {year}")
                st.progress(max(0, min(100, int(round(prob)))))
                if pred == 1:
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

# ---------- Pakistan Map ----------
elif st.session_state.page == "Pakistan Map":
    st.title("🗺️ Pakistan Flood Geography")
    st.write("Explore district boundaries by province. The map shows administrative geography, not live flood extent.")
    if df.empty or not {"District", "Province"}.issubset(df.columns):
        st.error("Dataset is unavailable, so province and district choices cannot be loaded.")
    else:
        location_data = df[["District", "Province"]].dropna().drop_duplicates()
        provinces = sorted(location_data["Province"].unique())
        selected_province = st.selectbox("Select a province", ["All Pakistan"] + provinces, key="map_province")
        subset = location_data if selected_province == "All Pakistan" else location_data[location_data["Province"] == selected_province]
        st.metric("Districts in selection", int(subset["District"].nunique()))
        GEOJSON_URL = "https://raw.githubusercontent.com/PakData/GISData/master/PAK-GeoJSON/PAK_adm3.json"
        try:
            response = requests.get(GEOJSON_URL, timeout=15)
            response.raise_for_status()
            geo = response.json()
            features = geo.get("features", [])
            if not features:
                raise ValueError("The boundary file contains no map features.")
            # Detect district and province property names in this GeoJSON version
            sample_props = features[0].get("properties", {})
            prop_keys = list(sample_props.keys())
            def find_key(keys, candidates):
                for candidate in candidates:
                    for key in keys:
                        if key.lower() == candidate.lower():
                            return key
                for candidate in candidates:
                    for key in keys:
                        if candidate.lower() in key.lower():
                            return key
                return None
            district_key = find_key(prop_keys, ["ADM3_EN", "NAME_3", "district", "District", "name"])
            province_key = find_key(prop_keys, ["ADM1_EN", "NAME_1", "province", "Province"])
            if not district_key:
                raise ValueError(f"Could not identify district names in map data. Available fields: {prop_keys}")
            for feature in features:
                props = feature.get("properties", {})
                feature["id"] = str(props.get(district_key, "")).strip()
            map_features = features
            if selected_province != "All Pakistan" and province_key:
                map_features = [
                    f for f in features
                    if str(f.get("properties", {}).get(province_key, "")).strip().lower() == selected_province.lower()
                ]
            if not map_features:
                raise ValueError("No map boundaries matched this province. The source GeoJSON may use different province labels.")
            geo_subset = {"type": "FeatureCollection", "features": map_features}
            # Use a constant fill for the selected administrative geography.
            map_df = pd.DataFrame({"district_name": [f["id"] for f in map_features], "display": [1] * len(map_features)})
            fig = px.choropleth_mapbox(
                map_df,
                geojson=geo_subset,
                locations="district_name",
                featureidkey="id",
                color="display",
                color_continuous_scale=["#0b806d", "#42e0b0"],
                opacity=0.55,
                mapbox_style="carto-darkmatter",
                zoom=4.2 if selected_province == "All Pakistan" else 5.3,
                center={"lat": 30.3, "lon": 69.3} if selected_province == "All Pakistan" else {"lat": 31.2, "lon": 72.8},
                height=590,
            )
            fig.update_layout(
                margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                coloraxis_showscale=False,
            )
            fig.update_traces(marker_line_color="#b6f7dc", marker_line_width=0.7)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Administrative boundary layer: {len(map_features)} district features. Map source is fetched from a public GeoJSON repository.")
        except Exception as exc:
            st.warning(f"Interactive district boundary map is temporarily unavailable: {exc}")
            st.info("District directory for the selected area:")
            st.dataframe(subset.sort_values(["Province", "District"]).reset_index(drop=True), use_container_width=True, hide_index=True)

# ---------- Weather Monitoring ----------
elif st.session_state.page == "Weather Monitoring":
    st.title("🌧️ Weather Monitoring Agent")
    st.write("Enter a rainfall amount to test the project's demonstration weather thresholds. This is manual input, not a live weather feed.")
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=1000.0, value=120.0, step=5.0)
    if rainfall >= 100:
        level, status = "EXTREME RAINFALL", "High"
    elif rainfall >= 50:
        level, status = "HEAVY RAINFALL", "Elevated"
    elif rainfall >= 25:
        level, status = "MODERATE RAINFALL", "Watch"
    else:
        level, status = "LOW RAINFALL", "Normal"
    a, b = st.columns(2)
    a.metric("Weather Agent Status", status)
    b.metric("Rainfall Category", level)
    if status == "High":
        st.error("Extreme rainfall threshold reached. Follow local authority guidance.")
    elif status == "Elevated":
        st.warning("Heavy rainfall threshold reached. Monitor official weather updates.")
    else:
        st.success("No high rainfall threshold detected from this manual input.")

# ---------- Analytics ----------
elif st.session_state.page == "Analytics":
    st.title("📊 Model Analytics")
    st.write("Evaluation results from the held-out test set of the trained Random Forest model.")
    metric_cols = st.columns(4)
    metric_values = [("Accuracy", "96.73%"), ("Precision", "99.08%"), ("Recall", "96.24%"), ("F1 Score", "97.64%")]
    for col, (label, value) in zip(metric_cols, metric_values):
        col.metric(label, value)
    st.markdown("#### Confusion Matrix")
    cm = np.array([[8281, 179], [755, 19348]])
    fig = px.imshow(
        cm, text_auto=True, aspect="auto",
        x=["Predicted No Flood", "Predicted Flood"],
        y=["Actual No Flood", "Actual Flood"],
        color_continuous_scale=["#092c2b", "#20c995"],
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#eafff6")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Reported metrics are from the project's saved model evaluation. Performance on future years or unseen conditions may differ.")

# ---------- AI Agents ----------
elif st.session_state.page == "AI Agents":
    st.title("🤖 Multi-Agent Disaster Response System")
    st.write("Seven demonstration agents share the selected district and prediction context.")
    agents = [
        ("01", "Flood Prediction Agent", "Uses the trained Random Forest model to estimate flood occurrence."),
        ("02", "Weather Monitoring Agent", "Classifies manually entered rainfall using demonstration thresholds."),
        ("03", "Emergency Response Agent", "Assigns a response priority based on the prediction result."),
        ("04", "Resource Allocation Agent", "Shows illustrative food, water, medical kits, boats, shelters and team quantities."),
        ("05", "Evacuation Planning Agent", "Displays a sample evacuation priority for high-risk areas."),
        ("06", "Public Alert Agent", "Creates a sample warning message; it does not send alerts to the public."),
        ("07", "Coordinator Agent", "Summarizes the outputs from the demonstration agents."),
    ]
    for i in range(0, len(agents), 2):
        cols = st.columns(2)
        for col, agent in zip(cols, agents[i:i+2]):
            with col:
                st.markdown(
                    f'<div class="glass-card" style="margin-bottom:14px"><div class="eyebrow">AGENT {agent[0]}</div><h3>{agent[1]}</h3><p>{agent[2]}</p></div>',
                    unsafe_allow_html=True,
                )
    if st.button("▶ Run demonstration agents", use_container_width=True):
        result = st.session_state.last_result
        if result:
            district = result["district"]
            province = result["province"]
            pred = result["prediction"]
            st.success(f"Coordinator summary: {district}, {province} — {'HIGH FLOOD RISK' if pred else 'LOWER FLOOD RISK'} based on the latest model result.")
            st.info("Resource quantities and evacuation/public-alert outputs are illustrative demonstrations, not operational dispatches.")
        else:
            st.warning("Run a flood prediction first to provide context to the coordinator.")

# ---------- Resources ----------
elif st.session_state.page == "Resources":
    st.title("📦 Emergency Resource Allocation")
    st.write("Illustrative resource plan for a high-priority demonstration scenario. These quantities are not real dispatch orders.")
    resource_data = pd.DataFrame({
        "Resource": ["Food Packs", "Water Bottles", "Medical Kits", "Rescue Boats", "Temporary Shelters", "Response Teams"],
        "Illustrative Quantity": [500, 2000, 100, 10, 5, 8],
    })
    cols = st.columns(3)
    for col, (_, row) in zip(cols, resource_data.iterrows()):
        col.metric(row["Resource"], f"{row['Illustrative Quantity']:,}")
    st.dataframe(resource_data, use_container_width=True, hide_index=True)

# ---------- Public Alerts ----------
elif st.session_state.page == "Public Alerts":
    st.title("🔔 Public Safety Advisory")
    result = st.session_state.last_result
    if result and result["prediction"] == 1:
        st.error(f"RED ALERT — Sample advisory for {result['district']}, {result['province']}")
        st.write("Residents in vulnerable areas should follow official evacuation instructions. Keep emergency supplies ready and stay informed through official channels.")
    elif result:
        st.success(f"MONITORING NOTICE — {result['district']}, {result['province']}")
        st.write("Continue monitoring rainfall conditions and official updates. Follow local authority guidance.")
    else:
        st.info("No prediction has been run in this session. This page displays sample advisory text after a prediction.")
    st.caption("This application does not send SMS, calls, push notifications or official emergency alerts.")

# ---------- About ----------
elif st.session_state.page == "About":
    st.title("ⓘ About AquaGuard AI")
    st.markdown(
        """
        <div class="section-card">
          <div class="section-kicker">Project overview</div>
          <h3>AI-Based Multi-Agent Flood Prediction and Disaster Response System for Pakistan</h3>
          <p>AquaGuard AI is an academic prototype combining a Random Forest flood-occurrence model
          with seven rule-based demonstration agents for disaster-response planning.</p>
          <h3>Important limitations</h3>
          <p>The model was trained on historical data through 2025. Predictions for 2026 onward are
          experimental and are not validated forecasts. The app does not use live weather feeds,
          does not detect current flood extent, and does not issue official warnings or dispatch
          emergency resources. Always follow Pakistan's official disaster-management and weather
          authorities for real-world decisions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------- Footer ----------
st.markdown("---")
st.markdown(
    '<div class="small-note" style="text-align:center">AquaGuard AI · Academic flood-risk decision-support prototype · Pakistan</div>',
    unsafe_allow_html=True,
)
