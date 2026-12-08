import os
import pickle
import joblib
import requests
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# ============================================================
# AQUAGUARD AI | Pakistan Flood Risk & Response Dashboard
# English-only interface | Light aqua + lavender theme
# ============================================================
st.set_page_config(
    page_title="AquaGuard AI | Flood Risk Dashboard",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "flood_risk_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "pakistan_flood_unified.csv")
LOGO_PATH = os.path.join(BASE_DIR, "house.png")

# -------------------- Styling --------------------
def apply_style():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    :root {
      --ink:#164b50; --ink2:#28666a; --muted:#527b7d;
      --aqua:#19bda9; --aqua2:#087f80; --lav:#eee9ff;
      --line:#cce9e4; --panel:#ffffff; --bg:#effaf8;
    }
    html, body, [class*="css"] {font-family:'Inter',sans-serif;}
    .stApp {background:linear-gradient(135deg,#effaf8 0%,#f4f0ff 52%,#e8f8f7 100%); color:var(--ink);}
    .block-container {max-width:1450px;padding-top:1.2rem!important;padding-bottom:2.5rem;}

    /* Hide Streamlit's black top strip, menu, Share/GitHub/Deploy toolbar */
    header[data-testid="stHeader"], div[data-testid="stToolbar"],
    div[data-testid="stDecoration"], div[data-testid="stStatusWidget"],
    .stDeployButton, #MainMenu, footer {display:none!important;visibility:hidden!important;}
    [data-testid="stAppViewBlockContainer"] {padding-top:1.1rem!important;}

    h1,h2,h3,h4 {color:#17656a!important;font-weight:800!important;}
    p,li,label,.stMarkdown,.stCaption {color:var(--ink2);}
    .brand {display:flex;align-items:center;gap:13px;margin:4px 0 16px;}
    .brand-logo {width:52px;height:52px;border-radius:16px;background:linear-gradient(140deg,#b8f2e8,#dcd2ff);display:flex;align-items:center;justify-content:center;overflow:hidden;box-shadow:0 7px 22px #398d8620;}
    .brand-logo img {width:100%;height:100%;object-fit:contain;padding:5px;}
    .brand-name {font-size:27px;font-weight:800;color:#17656a;letter-spacing:-.8px;line-height:1.1;}
    .brand-name span {color:#16a99d;}
    .brand-sub {font-size:10px;letter-spacing:1.8px;text-transform:uppercase;color:#648b8b;margin-top:5px;}

    div[data-testid="stRadio"] > label {display:none!important;}
    div[data-testid="stRadio"] div[role="radiogroup"] {display:flex;flex-direction:row;flex-wrap:wrap;gap:7px;}
    div[data-testid="stRadio"] div[role="radiogroup"] > label {background:#fff;border:1px solid #d2e9e5;border-radius:12px;padding:8px 12px;margin:0;color:#28666a!important;box-shadow:0 3px 10px #236d6810;}
    div[data-testid="stRadio"] div[role="radiogroup"] > label p,div[data-testid="stRadio"] div[role="radiogroup"] > label span {color:#28666a!important;font-weight:650;font-size:13px;}
    div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {background:linear-gradient(120deg,#c9f5eb,#e6e0ff)!important;border-color:#7bd6c8!important;}
    div[data-testid="stRadio"] input {accent-color:#16a99d;}

    .hero {padding:34px;border:1px solid #cce9e4;border-radius:25px;background:linear-gradient(115deg,#ffffffed,#e7fbf6ed 58%,#f0ebffed);box-shadow:0 15px 40px #316f6815;margin:8px 0 22px;}
    .eyebrow {color:#159c91;font-size:11px;font-weight:800;letter-spacing:2px;text-transform:uppercase;margin-bottom:11px;}
    .hero-title {font-size:clamp(32px,4.5vw,52px);font-weight:800;line-height:1.12;color:#17656a;margin:0 0 13px;}
    .hero-copy {font-size:15px;line-height:1.75;color:#426f72;max-width:790px;}
    .card {height:100%;background:#ffffffed;border:1px solid #d2eae5;border-radius:18px;padding:19px;box-shadow:0 9px 25px #286c6610;}
    .card h3 {font-size:16px;margin:6px 0 8px;color:#17656a!important;}
    .card p {font-size:12px;line-height:1.65;color:#527b7d;margin:0;}
    .card-icon {font-size:26px;}
    .section-card {background:#ffffffed;border:1px solid #d2eae5;border-radius:18px;padding:21px;box-shadow:0 8px 24px #286c6610;}
    .section-kicker {font-size:10px;letter-spacing:1.8px;text-transform:uppercase;color:#159c91;font-weight:800;margin-bottom:8px;}
    .stButton>button,.stFormSubmitButton>button {background:linear-gradient(120deg,#20c6ad,#7c72d8)!important;color:#fff!important;border:0!important;border-radius:12px!important;font-weight:750!important;min-height:44px;box-shadow:0 7px 18px #298f8825;}
    .stButton>button:hover,.stFormSubmitButton>button:hover {filter:brightness(1.06);transform:translateY(-1px);}
    .stSelectbox label,.stNumberInput label,.stTextInput label,.stSlider label,.stRadio label,.stCheckbox label {color:#28666a!important;font-weight:650!important;}
    .stSelectbox div[data-baseweb="select"]>div,.stTextInput input,.stNumberInput input,.stDateInput input,.stTextArea textarea {background:#fff!important;color:#164b50!important;border:1px solid #b9ddd6!important;border-radius:10px!important;}
    [data-testid="stMetric"] {background:#fff;border:1px solid #d2eae5;padding:15px;border-radius:15px;box-shadow:0 5px 16px #286c660c;}
    [data-testid="stMetricLabel"] p {color:#527b7d!important;}
    [data-testid="stMetricValue"] {color:#17656a!important;}
    div[data-baseweb="popover"] * {color:#164b50!important;}
    .note {font-size:11px;color:#648587;}
    hr {border-color:#d3e9e5!important;}
    @media(max-width:700px){.hero{padding:23px 19px}.brand-name{font-size:23px}}
    </style>
    """, unsafe_allow_html=True)

apply_style()

# -------------------- Data and model --------------------
@st.cache_data(show_spinner=False)
def load_dataset():
    if not os.path.exists(DATA_PATH):
        return pd.DataFrame()
    data = pd.read_csv(DATA_PATH)
    for col in ["Year"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in ["District", "Province"]:
        if col in data.columns:
            data[col] = data[col].astype(str).str.strip()
    return data

@st.cache_resource(show_spinner="Loading the trained flood-risk model...")
def load_trained_model():
    if not os.path.exists(MODEL_PATH):
        return None, []
    try:
        saved = joblib.load(MODEL_PATH)
    except Exception:
        with open(MODEL_PATH, "rb") as f:
            saved = pickle.load(f)
    if isinstance(saved, dict):
        return saved.get("model"), saved.get("feature_columns", [])
    return saved, []

df = load_dataset()
model, feature_columns = load_trained_model()

if "page" not in st.session_state:
    st.session_state.page = "Home"
if "last_result" not in st.session_state:
    st.session_state.last_result = None

PAGES = ["Home", "Flood Prediction", "Pakistan Map", "Weather Monitoring", "Analytics", "AI Agents", "Resources", "Public Alerts", "About"]
ICONS = {
    "Home":"⌂ Home", "Flood Prediction":"🌊 Prediction", "Pakistan Map":"🗺️ Pakistan Map",
    "Weather Monitoring":"🌦️ Weather", "Analytics":"📊 Analytics", "AI Agents":"🤖 AI Agents",
    "Resources":"📦 Resources", "Public Alerts":"🔔 Alerts", "About":"ⓘ About"
}

# -------------------- Brand and navigation --------------------
logo_html = "<div class='brand-logo'>🌊</div>"
if os.path.exists(LOGO_PATH):
    import base64
    with open(LOGO_PATH, "rb") as f:
        logo64 = base64.b64encode(f.read()).decode("utf-8")
    logo_html = f"<div class='brand-logo'><img src='data:image/png;base64,{logo64}'></div>"
st.markdown(f"""
<div class="brand">{logo_html}<div><div class="brand-name">AquaGuard <span>AI</span></div>
<div class="brand-sub">Pakistan Flood Risk & Response Support</div></div></div>
""", unsafe_allow_html=True)

nav_labels = [ICONS[p] for p in PAGES]
active_label = ICONS.get(st.session_state.page, ICONS["Home"])
selected_label = st.radio("Main navigation", nav_labels,
    index=nav_labels.index(active_label), horizontal=True,
    label_visibility="collapsed", key="main_navigation")
new_page = PAGES[nav_labels.index(selected_label)]
if new_page != st.session_state.page:
    st.session_state.page = new_page
    st.rerun()

# -------------------- Prediction helpers --------------------
def predict_flood(province, district, year, month):
    if model is None or not feature_columns:
        raise RuntimeError("The trained model or its feature columns could not be loaded. Check flood_risk_model.pkl.")
    row = pd.DataFrame(0, index=[0], columns=feature_columns)
    for col, value in [("Year", year), ("Month", month)]:
        if col in row.columns:
            row.loc[0, col] = value
    district_norm = str(district).strip().lower().replace(" ", "_")
    province_norm = str(province).strip().lower().replace(" ", "_")
    for col in row.columns:
        low = str(col).strip().lower().replace(" ", "_").replace("-", "_")
        if low in {f"district_{district_norm}", f"district__{district_norm}"}:
            row.loc[0, col] = 1
        elif low in {f"province_{province_norm}", f"province__{province_norm}"}:
            row.loc[0, col] = 1
        elif low == district_norm or low == province_norm:
            row.loc[0, col] = 1
    prediction = int(model.predict(row)[0])
    probability = 100.0 if prediction == 1 else 0.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(row)[0]
        classes = list(getattr(model, "classes_", []))
        if 1 in classes:
            probability = float(probs[classes.index(1)] * 100)
        elif len(probs):
            probability = float(probs[-1] * 100)
    return prediction, probability

# -------------------- Map data helpers --------------------
@st.cache_data(ttl=86400, show_spinner="Loading Pakistan district boundaries...")
def load_pakistan_geojson():
    url = "https://raw.githubusercontent.com/PakData/GISData/master/PAK-GeoJSON/PAK_adm3.json"
    response = requests.get(url, timeout=25)
    response.raise_for_status()
    geo = response.json()
    if not geo.get("features"):
        raise ValueError("The Pakistan boundary file has no district features.")
    return geo

def find_property(properties, choices):
    keys = list(properties.keys())
    for choice in choices:
        for key in keys:
            if key.lower() == choice.lower():
                return key
    for choice in choices:
        for key in keys:
            if choice.lower() in key.lower():
                return key
    return None

def norm_name(value):
    return " ".join(str(value).strip().lower().replace("&", "and").split())

# -------------------- Weather API helpers --------------------
@st.cache_data(ttl=3600, show_spinner=False)
def get_weather_for_district(district, province):
    query = f"{district}, {province}, Pakistan"
    geo_resp = requests.get("https://geocoding-api.open-meteo.com/v1/search",
        params={"name": query, "count": 1, "language": "en", "format": "json"}, timeout=20)
    geo_resp.raise_for_status()
    results = geo_resp.json().get("results", [])
    if not results:
        # Retry with district only; some geocoders do not parse comma-separated names.
        geo_resp = requests.get("https://geocoding-api.open-meteo.com/v1/search",
            params={"name": district, "count": 10, "language": "en", "format": "json"}, timeout=20)
        geo_resp.raise_for_status()
        results = geo_resp.json().get("results", [])
        results = [x for x in results if str(x.get("country_code", "")).upper() == "PK"]
    if not results:
        raise ValueError("Weather coordinates were not found for this district.")
    place = results[0]
    forecast_resp = requests.get("https://api.open-meteo.com/v1/forecast",
        params={"latitude": place["latitude"], "longitude": place["longitude"],
                "hourly": "temperature_2m,precipitation,precipitation_probability",
                "forecast_days": 1, "timezone": "auto"}, timeout=20)
    forecast_resp.raise_for_status()
    return place, forecast_resp.json()

# ============================================================
# HOME
# ============================================================
if st.session_state.page == "Home":
    st.markdown("""
    <div class="hero"><div class="eyebrow">AI-powered flood-risk awareness</div>
    <div class="hero-title">Predict risk. Prepare faster.<br>Protect communities.</div>
    <div class="hero-copy">AquaGuard AI uses historical flood records and a trained Machine Learning model
    to estimate flood occurrence for selected locations in Pakistan. Its dashboard also demonstrates
    weather monitoring and disaster-response planning support.</div></div>
    """, unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if st.button("🌊  Start Flood Prediction", use_container_width=True):
            st.session_state.page = "Flood Prediction"
            st.rerun()
    with c2:
        if st.button("🗺️  Explore Pakistan Map", use_container_width=True):
            st.session_state.page = "Pakistan Map"
            st.rerun()
    st.write("")
    cards = [
        ("🌊", "Flood Prediction", "Estimate Flood or No Flood using the trained Random Forest model."),
        ("🗺️", "Pakistan Map", "Explore Pakistan's district boundaries and selected locations."),
        ("🌦️", "Weather Monitoring", "View available short-range weather information for a district."),
        ("🤖", "Seven AI Agents", "Explore coordinated disaster-response demonstration agents."),
        ("📊", "Model Analytics", "Review evaluation metrics and the confusion matrix."),
    ]
    cols = st.columns(5)
    for col, (emoji, title, desc) in zip(cols, cards):
        with col:
            st.markdown(f"<div class='card'><div class='card-icon'>{emoji}</div><h3>{title}</h3><p>{desc}</p></div>", unsafe_allow_html=True)
    st.markdown("""
    <div class="section-card" style="margin-top:20px"><div class="section-kicker">Project overview</div>
    <h3>Smarter preparation through data</h3>
    <p>AquaGuard AI is an academic decision-support prototype. It does not issue official warnings,
    dispatch rescue teams, or replace guidance from Pakistan's disaster-management authorities.</p></div>
    """, unsafe_allow_html=True)

# ============================================================
# FLOOD PREDICTION
# ============================================================
elif st.session_state.page == "Flood Prediction":
    st.title("🌊 Flood Risk Prediction")
    st.write("Choose a province, district and month to run the trained classification model.")
    if df.empty or not {"District", "Province"}.issubset(df.columns):
        st.error("Dataset not found. Keep pakistan_flood_unified.csv in the same folder as app.py.")
    elif model is None:
        st.error("Model not found. Keep flood_risk_model.pkl in the same folder as app.py.")
    else:
        locations = df[["District", "Province"]].dropna().drop_duplicates()
        provinces = sorted(locations["Province"].unique())
        with st.form("prediction_form"):
            a, b = st.columns(2)
            with a:
                province = st.selectbox("Select Province", provinces, key="prediction_province")
                districts = sorted(locations[locations["Province"] == province]["District"].unique())
                district = st.selectbox("Select District", districts, key="prediction_district")
            with b:
                years = list(range(2017, 2036))
                year = st.selectbox("Select Year", years, index=years.index(2026), key="prediction_year")
                month_names = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
                month_name = st.selectbox("Select Month", month_names, index=6, key="prediction_month")
            submitted = st.form_submit_button("🔍  PREDICT FLOOD RISK", use_container_width=True)
        if year > 2025:
            st.warning("Future-year estimate: the model was trained on historical data through 2025. This result is experimental, not a validated forecast.")
        if submitted:
            try:
                pred, prob = predict_flood(province, district, year, month_names.index(month_name) + 1)
                st.session_state.last_result = {"province": province, "district": district, "year": year,
                    "month_name": month_name, "prediction": pred, "probability": prob}
                st.markdown("---")
                st.subheader(f"Prediction Result — {district}, {province}")
                m1, m2, m3 = st.columns(3)
                m1.metric("Model Flood Probability", f"{prob:.2f}%")
                m2.metric("Predicted Class", "Flood" if pred == 1 else "No Flood")
                m3.metric("Selected Period", f"{month_name} {year}")
                st.progress(max(0.0, min(1.0, prob / 100.0)))
                if pred == 1:
                    st.error("HIGH FLOOD RISK PREDICTED")
                    st.write("Prepare emergency arrangements and follow official safety instructions.")
                else:
                    st.success("LOWER FLOOD RISK PREDICTED")
                    st.write("Continue monitoring local conditions and official updates.")
                st.caption("Model inputs: year, month, district and province. The model does not use live weather data.")
                if year > 2025:
                    st.caption("Random Forest models do not reliably extrapolate beyond their training period. Treat this future-year output as experimental.")
            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")
        if st.session_state.last_result:
            last = st.session_state.last_result
            st.info(f"Latest result: {last['district']}, {last['province']} — {last['month_name']} {last['year']}")

# ============================================================
# PAKISTAN MAP
# ============================================================
elif st.session_state.page == "Pakistan Map":
    st.title("🗺️ Pakistan — District Map")
    st.write("This is an administrative map of Pakistan. It shows district boundaries, not live flood extent.")
    if df.empty or not {"District", "Province"}.issubset(df.columns):
        st.error("Dataset is unavailable. Check pakistan_flood_unified.csv.")
    else:
        location_data = df[["District", "Province"]].dropna().drop_duplicates()
        provinces = sorted(location_data["Province"].unique())
        left, right = st.columns([1, 2])
        with left:
            selected_province = st.selectbox("Choose Province", ["All Pakistan"] + provinces, key="map_province")
            if selected_province == "All Pakistan":
                district_choices = sorted(location_data["District"].unique())
            else:
                district_choices = sorted(location_data[location_data["Province"] == selected_province]["District"].unique())
            selected_district = st.selectbox("Highlight District", ["None"] + district_choices, key="map_district")
            selected_rows = location_data if selected_province == "All Pakistan" else location_data[location_data["Province"] == selected_province]
            st.metric("Districts in selected area", int(selected_rows["District"].nunique()))
            st.markdown("<div class='section-card'><div class='section-kicker'>Map guide</div><p><b>Teal</b>: selected district<br><b>Lavender</b>: other districts<br><br>Use the selectors to focus the map.</p></div>", unsafe_allow_html=True)
        try:
            geo = load_pakistan_geojson()
            features = geo["features"]
            props = features[0].get("properties", {})
            district_key = find_property(props, ["ADM3_EN", "NAME_3", "district", "name_3", "district_name"])
            province_key = find_property(props, ["ADM1_EN", "NAME_1", "province", "name_1", "province_name"])
            if not district_key:
                raise ValueError(f"District-name field not found in map source. Available fields: {list(props.keys())}")
            map_features = []
            map_rows = []
            for feature in features:
                p = feature.get("properties", {})
                district_name = str(p.get(district_key, "")).strip()
                province_name = str(p.get(province_key, "")).strip() if province_key else ""
                if not district_name:
                    continue
                if selected_province != "All Pakistan" and province_key and norm_name(province_name) != norm_name(selected_province):
                    continue
                feature = dict(feature)
                feature["id"] = f"{norm_name(province_name)}|{norm_name(district_name)}"
                map_features.append(feature)
                is_selected = selected_district != "None" and norm_name(district_name) == norm_name(selected_district)
                map_rows.append({"map_id": feature["id"], "map_status": "Selected district" if is_selected else "Other districts"})
            if not map_features:
                raise ValueError("No district boundaries matched this province name in the GeoJSON source.")
            map_geo = {"type": "FeatureCollection", "features": map_features}
            map_df = pd.DataFrame(map_rows)
            fig = px.choropleth_mapbox(
                map_df, geojson=map_geo, locations="map_id", featureidkey="id", color="map_status",
                color_discrete_map={"Selected district": "#13a99b", "Other districts": "#b8aaf0"},
                opacity=0.62, mapbox_style="open-street-map",
                zoom=4.2 if selected_province == "All Pakistan" else 5.4,
                center={"lat": 30.4, "lon": 69.3} if selected_province == "All Pakistan" else {"lat": 31.2, "lon": 72.8},
                height=650,
            )
            fig.update_traces(marker_line_color="#ffffff", marker_line_width=0.8)
            fig.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0},
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                legend_title_text="Map layer", font_color="#164b50",
                legend=dict(bgcolor="rgba(255,255,255,.85)"))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("District boundaries are loaded from a public GeoJSON source. Internet access is required to display the map.")
        except Exception as exc:
            st.error(f"The interactive Pakistan map could not load: {exc}")
            st.info("Please check the app's internet access. The map uses a public district-boundary file.")

# ============================================================
# WEATHER MONITORING — LIVE SHORT-RANGE API, NO MANUAL INPUT
# ============================================================
elif st.session_state.page == "Weather Monitoring":
    st.title("🌦️ Weather Monitoring")
    st.write("View available short-range weather information for a selected district. No manual rainfall entry is required.")
    if df.empty or not {"District", "Province"}.issubset(df.columns):
        st.error("Dataset is required to load the district list.")
    else:
        locs = df[["District", "Province"]].dropna().drop_duplicates()
        provinces = sorted(locs["Province"].unique())
        p = st.selectbox("Select Province", provinces, key="weather_province")
        dlist = sorted(locs[locs["Province"] == p]["District"].unique())
        d = st.selectbox("Select District", dlist, key="weather_district")
        if st.button("Get Weather Update", use_container_width=True):
            try:
                place, weather = get_weather_for_district(d, p)
                hourly = weather.get("hourly", {})
                weather_df = pd.DataFrame({
                    "Time": hourly.get("time", []),
                    "Temperature (°C)": hourly.get("temperature_2m", []),
                    "Precipitation (mm)": hourly.get("precipitation", []),
                    "Rain Probability (%)": hourly.get("precipitation_probability", []),
                })
                if weather_df.empty:
                    st.warning("The weather provider did not return hourly forecast data for this location.")
                else:
                    st.success(f"Weather data loaded for {place.get('name', d)}, Pakistan")
                    latest = weather_df.iloc[0]
                    a, b, c = st.columns(3)
                    a.metric("Temperature", f"{latest['Temperature (°C)']} °C")
                    b.metric("Precipitation", f"{latest['Precipitation (mm)']} mm")
                    c.metric("Rain Probability", f"{latest['Rain Probability (%)']}%")
                    fig = px.line(weather_df, x="Time", y=["Temperature (°C)", "Precipitation (mm)"], markers=True,
                        title="Short-range hourly weather")
                    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.75)", font_color="#164b50")
                    st.plotly_chart(fig, use_container_width=True)
                    st.dataframe(weather_df, use_container_width=True, hide_index=True)
                    st.caption("Forecast availability is limited to the provider's short-range window. This is not a long-term flood forecast.")
            except Exception as exc:
                st.warning(f"Weather information is temporarily unavailable: {exc}")
                st.caption("Check the district spelling and internet connection, then try again.")

# ============================================================
# ANALYTICS
# ============================================================
elif st.session_state.page == "Analytics":
    st.title("📊 Model Evaluation & Analytics")
    st.write("Evaluation results from the held-out test set of the selected Random Forest model.")
    metrics = [("Accuracy", "96.73%"), ("Precision", "99.08%"), ("Recall", "96.24%"), ("F1 Score", "97.64%")]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)
    st.subheader("Confusion Matrix")
    cm = np.array([[8281, 179], [755, 19348]])
    cm_df = pd.DataFrame(cm, index=["Actual No Flood", "Actual Flood"], columns=["Predicted No Flood", "Predicted Flood"])
    fig = px.imshow(cm_df, text_auto=True, aspect="auto", color_continuous_scale=["#eee9ff", "#18b7a4"])
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.8)", font_color="#164b50", coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(cm_df, use_container_width=True)
    st.caption("Metrics describe the recorded test-set evaluation. Performance on future years or unseen conditions may differ.")

# ============================================================
# AI AGENTS
# ============================================================
elif st.session_state.page == "AI Agents":
    st.title("🤖 Seven AI Demonstration Agents")
    st.write("These agents demonstrate how outputs can be organized to support disaster-preparedness planning.")
    agents = [
        ("01", "Flood Prediction Agent", "Uses the trained Random Forest model to classify Flood or No Flood."),
        ("02", "Weather Monitoring Agent", "Displays available weather information and rainfall context."),
        ("03", "Emergency Response Agent", "Suggests a response priority based on the prediction result."),
        ("04", "Resource Allocation Agent", "Displays illustrative food, water, medical kits, boats, shelters and team quantities."),
        ("05", "Evacuation Planning Agent", "Provides sample evacuation-preparation guidance for a high-risk area."),
        ("06", "Public Alert Agent", "Prepares a sample warning message; it does not send public alerts."),
        ("07", "Disaster Management Coordinator", "Combines demonstration-agent outputs into a response-support summary."),
    ]
    for i in range(0, len(agents), 2):
        cols = st.columns(2)
        for col, agent in zip(cols, agents[i:i+2]):
            with col:
                st.markdown(f"<div class='card' style='margin-bottom:14px'><div class='eyebrow'>AGENT {agent[0]}</div><h3>{agent[1]}</h3><p>{agent[2]}</p></div>", unsafe_allow_html=True)
    if st.button("▶ Run Demonstration Agents", use_container_width=True):
        result = st.session_state.last_result
        if result:
            st.success(f"Coordinator summary: {result['district']}, {result['province']} — {'HIGH FLOOD RISK' if result['prediction'] else 'LOWER FLOOD RISK'} according to the latest model result.")
            st.info("Resource quantities and evacuation/public-alert outputs are illustrative demonstrations, not operational dispatches.")
        else:
            st.warning("Run a flood prediction first to provide context to the demonstration agents.")

# ============================================================
# RESOURCES
# ============================================================
elif st.session_state.page == "Resources":
    st.title("📦 Emergency Resource Planning")
    st.write("Illustrative resource quantities for a high-priority demonstration scenario. These are not real dispatch orders.")
    resource_data = pd.DataFrame({"Resource": ["Food Packs", "Water Bottles", "Medical Kits", "Rescue Boats", "Temporary Shelters", "Response Teams"],
                                  "Illustrative Quantity": [500, 2000, 100, 10, 5, 8]})
    cols = st.columns(3)
    for col, (_, row) in zip(cols, resource_data.iterrows()):
        col.metric(row["Resource"], f"{row['Illustrative Quantity']:,}")
    st.dataframe(resource_data, use_container_width=True, hide_index=True)

# ============================================================
# PUBLIC ALERTS
# ============================================================
elif st.session_state.page == "Public Alerts":
    st.title("🔔 Public Safety Advisory")
    result = st.session_state.last_result
    if result and result["prediction"] == 1:
        st.error(f"RED ALERT — Sample advisory for {result['district']}, {result['province']}")
        st.write("Residents in vulnerable areas should follow official evacuation instructions, keep essential supplies ready and monitor trusted official channels.")
    elif result:
        st.success(f"MONITORING NOTICE — {result['district']}, {result['province']}")
        st.write("Continue monitoring local conditions and official updates. Follow local authority guidance.")
    else:
        st.info("Run a flood prediction first to display a sample location-based advisory.")
    st.caption("This application prepares sample advisory text. It does not send SMS, calls, push notifications or official emergency alerts.")

# ============================================================
# ABOUT
# ============================================================
elif st.session_state.page == "About":
    st.title("ⓘ About AquaGuard AI")
    st.markdown("""
    <div class="section-card"><div class="section-kicker">University AI Project</div>
    <h3>AI-Based Flood Prediction and Disaster Response Support System for Pakistan</h3>
    <p>AquaGuard AI is an academic prototype that uses historical flood records from 2017–2025
    and a supervised Random Forest classification model to estimate Flood or No Flood for a
    selected district and period.</p>
    <h3>Project limitations</h3>
    <p>The model uses historical location and time features and is not a validated operational
    early-warning system. Results for 2026 onward are experimental. Weather information is a
    separate short-range provider feed. The map shows administrative boundaries, not live flood
    extent. The agents provide demonstration suggestions and do not dispatch resources or send
    official alerts. Always follow official disaster-management and weather authorities.</p></div>
    """, unsafe_allow_html=True)

# -------------------- Footer --------------------
st.markdown("---")
st.markdown("<div class='note' style='text-align:center'>AquaGuard AI · University of Sargodha · Academic decision-support prototype</div>", unsafe_allow_html=True)
