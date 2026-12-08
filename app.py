import os
import base64
from pathlib import Path
from datetime import date, datetime, timedelta

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import requests

# =========================================================
# AQUAGUARD AI — Pakistan Flood Risk & Disaster Response
# Files expected beside this app.py:
# flood_risk_model.pkl, pakistan_flood_unified.csv, bg.png, house.png
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "flood_risk_model.pkl"
DATA_PATH = BASE_DIR / "pakistan_flood_unified.csv"
BG_PATH = BASE_DIR / "bg.png"
LOGO_PATH = BASE_DIR / "house.png"
COORD_PATH = BASE_DIR / "district_coordinates.csv"

st.set_page_config(
    page_title="AquaGuard AI | Pakistan Flood Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------- Styling -----------------------------
def file_to_base64(path):
    try:
        return base64.b64encode(path.read_bytes()).decode("utf-8")
    except Exception:
        return None

bg_b64 = file_to_base64(BG_PATH)
bg_css = (
    f"""background-image: linear-gradient(rgba(3,18,24,.88), rgba(3,18,24,.94)),
    url("data:image/png;base64,{bg_b64}");"""
    if bg_b64 else
    "background: radial-gradient(circle at top right, #123c3b 0%, #071d25 48%, #06151c 100%);"
)

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
    .stApp {{ {bg_css} background-size: cover; background-attachment: fixed; }}
    /* Hide only Streamlit's top black toolbar/header.
       Keep AquaGuard's own navbar, theme, background and layout unchanged. */
    header[data-testid="stHeader"] {{ display: none !important; }}
    div[data-testid="stToolbar"] {{ display: none !important; }}
    .block-container {{ padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1450px; }}
    h1,h2,h3,h4,p, label, .stMarkdown {{ color: #edf8f6; }}
    h1 {{ font-weight: 800 !important; letter-spacing: -.7px; }}
    h2,h3 {{ font-weight: 700 !important; }}
    [data-testid="stMetric"] {{
        background: rgba(12,48,53,.78); border: 1px solid rgba(108,220,190,.22);
        padding: 17px 18px; border-radius: 16px;
    }}
    [data-testid="stMetricLabel"] {{ color: #b8d8d1 !important; }}
    [data-testid="stMetricValue"] {{ color: #f4fffc !important; }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: rgba(9,39,46,.70); border: 1px solid rgba(120,220,195,.20);
        border-radius: 17px; padding: 8px;
    }}
    .hero {{
        background: linear-gradient(115deg, rgba(7,43,49,.94), rgba(8,76,68,.76));
        border: 1px solid rgba(116,235,197,.28); border-radius: 24px;
        padding: 34px 36px; margin: 8px 0 22px 0;
        box-shadow: 0 18px 55px rgba(0,0,0,.20);
    }}
    .hero-kicker {{ color:#83e8c7; font-size: .78rem; font-weight:700; letter-spacing:2px; }}
    .hero-title {{ font-size: clamp(2.5rem, 5vw, 4.5rem); line-height:1.05;
        color:#f4fffb; font-weight:800; margin:10px 0 9px 0; }}
    .hero-sub {{ color:#c5e7de; font-size:1.12rem; max-width:760px; }}
    .section-kicker {{ color:#83e8c7; font-size:.76rem; font-weight:700; letter-spacing:1.7px; }}
    .small-muted {{ color:#b2ccc7; font-size:.9rem; }}
    .risk-pill {{ display:inline-block; padding:7px 14px; border-radius:999px;
        font-weight:800; letter-spacing:.6px; background:#174d3e; color:#a8f2d2; }}
    .info-card {{ background:rgba(10,43,49,.78); border:1px solid rgba(126,220,193,.2);
        padding:18px; border-radius:16px; min-height:120px; }}
    .info-card h4 {{ margin:0 0 8px 0; color:#eafff8; }}
    .info-card p {{ margin:0; color:#b9d5ce; }}
    div.stButton > button {{
        border-radius: 11px; border:1px solid rgba(128,235,201,.38);
        background:linear-gradient(110deg,#0d806a,#13a982); color:white;
        font-weight:700; min-height:2.7rem; padding:.45rem 1.1rem;
    }}
    div.stButton > button:hover {{ border-color:#9ff4d4; color:white; background:#159b7d; }}
    div[data-baseweb="select"] > div, .stDateInput input, .stNumberInput input {{
        background:rgba(10,39,47,.92) !important; color:#f2fffb !important;
        border-color:rgba(129,218,192,.35) !important; border-radius:10px !important;
    }}
    [data-testid="stRadio"] label {{ color:#e4f5ef !important; }}
    [data-testid="stAlert"] {{ border-radius:13px; }}
    hr {{ border-color:rgba(135,220,196,.20); }}
    footer {{ visibility:hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# Premium AquaGuard visual layer
st.session_state.setdefault("ag_light_mode", False)
st.session_state.setdefault("ag_language", "English")
LIGHT_THEME_CSS = """
[data-testid="stAppViewContainer"] { background: #eaf5f3 !important; }
.stApp, h1, h2, h3, h4, p, label, .stMarkdown { color: #12353a !important; }
[data-testid="stHeader"] { background: rgba(239,250,248,.94) !important; }
[data-testid="stMetric"] { background: rgba(255,255,255,.9) !important; }
[data-testid="stMetricValue"] { color: #087c70 !important; }
"""
if False:
    st.markdown(f"<style>{LIGHT_THEME_CSS}</style>", unsafe_allow_html=True)
else:
    st.markdown("<style>\n"
    ".st-key-ag_navbar {position:sticky;top:0;z-index:999;background:rgba(0,28,32,.94);"
    "backdrop-filter:blur(18px);border:1px solid rgba(0,229,204,.18);border-bottom:2px solid #00e5cc;"
    "border-radius:0 0 18px 18px;padding:9px 12px 7px;margin:-1.2rem -1rem 1.2rem;"
    "box-shadow:0 12px 34px rgba(0,0,0,.28),0 2px 18px rgba(0,229,204,.08)}"
    ".ag-brand {display:flex;align-items:center;gap:10px;min-height:56px;white-space:nowrap}"
    ".ag-brand-name {font-size:clamp(18px,1.65vw,25px);font-weight:900;letter-spacing:-.8px;color:#fff;line-height:1.05}"
    ".ag-brand-name span {color:#00e5cc}.ag-brand-tag {font-size:9px;letter-spacing:1.5px;color:#8bcac1;font-weight:800;margin-top:5px}"
    ".st-key-ag_navbar div[data-testid='stButton'] button {min-height:43px;padding:5px 4px;border-radius:11px;"
    "font-size:clamp(10px,.85vw,13px);font-weight:750;white-space:nowrap;border:1px solid transparent;"
    "background:transparent;color:#d9f7f0}"
    ".st-key-ag_navbar div[data-testid='stButton'] button:hover {border-color:rgba(0,229,204,.55);"
    "background:rgba(0,229,204,.10);color:#fff;box-shadow:0 0 18px rgba(0,229,204,.12)}"
    ".st-key-ag_navbar div[data-testid='stButton'] button[kind='primary'] {background:rgba(0,229,204,.13);"
    "border:1px solid #00e5cc;color:#54ffea;box-shadow:0 0 16px rgba(0,229,204,.20)}"
    ".st-key-ag_navbar [data-testid='stSelectbox'] label,.st-key-ag_navbar [data-testid='stToggle'] label {display:none}"
    ".st-key-ag_navbar [data-baseweb='select'] > div {min-height:38px;background:rgba(0,45,52,.95)!important;"
    "border:1px solid rgba(0,229,204,.30)!important;border-radius:10px!important}"
    ".ag-hero {position:relative;isolation:isolate;overflow:hidden;min-height:440px;border-radius:26px;"
    "padding:58px clamp(24px,5vw,70px) 48px;margin:8px 0 20px;display:flex;align-items:center;"
    "border:1px solid rgba(0,229,204,.35);box-shadow:0 24px 70px rgba(0,0,0,.35),0 0 35px rgba(0,229,204,.09);"
    "background-size:cover;background-position:center 53%;}"
    ".ag-hero:after {content:'';position:absolute;inset:0;z-index:-1;background:linear-gradient(90deg,"
    "rgba(0,19,25,.95) 0%,rgba(0,27,34,.80) 48%,rgba(0,27,34,.28) 100%),"
    "linear-gradient(0deg,rgba(0,19,25,.50),transparent 58%)}"
    ".ag-hero-content {max-width:720px;position:relative;z-index:1}"
    ".ag-kicker {display:inline-flex;align-items:center;gap:9px;color:#9fffee;font-size:12px;"
    "font-weight:850;letter-spacing:2px;text-transform:uppercase}"
    ".ag-kicker:before {content:'';width:25px;height:2px;background:#00e5cc;box-shadow:0 0 12px #00e5cc}"
    ".ag-hero-title {font-size:clamp(42px,6.2vw,78px);line-height:.99;letter-spacing:-2.8px;"
    "font-weight:950;color:#fff;margin:17px 0 12px;text-shadow:0 5px 30px rgba(0,0,0,.3)}"
    ".ag-hero-title span,.ag-highlight {color:#00e5cc}"
    ".ag-hero-sub {font-size:clamp(18px,2vw,24px);font-weight:750;color:#f0fffb;margin:0 0 13px}"
    ".ag-hero-copy {font-size:15px;line-height:1.75;color:#d0e9e5;max-width:600px;margin:0}"
    ".ag-pak-flag {position:absolute;right:34px;top:30px;font-size:30px;filter:drop-shadow(0 3px 12px rgba(0,0,0,.45));z-index:2}"
    ".ag-section-head {font-size:12px;letter-spacing:2px;font-weight:900;color:#00e5cc;text-transform:uppercase;margin:26px 0 13px}"
    ".ag-feature {height:174px;padding:17px 15px 12px;border-radius:18px;position:relative;"
    "background:linear-gradient(145deg,rgba(2,55,61,.84),rgba(0,29,36,.86));"
    "border:1px solid rgba(0,229,204,.28);box-shadow:inset 0 1px rgba(255,255,255,.05),0 12px 25px rgba(0,0,0,.15);"
    "transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease}"
    ".ag-feature:hover {transform:translateY(-5px);border-color:#00e5cc;box-shadow:0 12px 30px rgba(0,229,204,.14)}"
    ".ag-feature-icon {font-size:31px;line-height:1;margin-bottom:13px;filter:drop-shadow(0 0 10px rgba(0,229,204,.35))}"
    ".ag-feature h4 {font-size:15px;font-weight:850;color:#fff;margin:0 0 7px}"
    ".ag-feature p {font-size:12px;color:#b8d9d4;line-height:1.45;margin:0}"
    ".ag-feature-arrow {position:absolute;right:13px;bottom:12px;border:1px solid rgba(0,229,204,.5);"
    "color:#00e5cc;border-radius:50%;width:27px;height:27px;display:flex;align-items:center;justify-content:center;font-size:14px}"
    ".st-key-ag_feature_flood button,.st-key-ag_feature_map button,.st-key-ag_feature_weather button,"
    ".st-key-ag_feature_safety button,.st-key-ag_feature_alerts button {width:38px!important;height:32px!important;"
    "min-height:32px!important;border-radius:50%!important;padding:0!important;margin:7px auto 0!important;"
    "background:rgba(0,229,204,.12)!important;border:1px solid rgba(0,229,204,.45)!important;color:#00e5cc!important}"
    ".ag-footer {margin-top:42px;padding:25px 20px;border-top:1px solid rgba(0,229,204,.25);"
    "background:linear-gradient(90deg,rgba(0,26,31,.94),rgba(0,52,57,.88));border-radius:18px;"
    "display:flex;align-items:center;justify-content:space-between;gap:16px;color:#d2efea}"
    ".ag-footer strong {color:#00e5cc;font-size:16px;letter-spacing:.3px}"
    ".ag-footer small {color:#9fc9c2}"
    ".ag-footer svg {width:74px;height:54px;opacity:.75;flex-shrink:0}"
    ".st-key-ag_navbar div[data-testid='stHorizontalBlock'] {gap:.35rem}"
    ".st-key-ag_mobile_menu {display:none}"
    "@media(max-width:1050px){.ag-brand-tag{display:none}.ag-brand-name{font-size:18px}.ag-hero{min-height:390px}}"
    "@media(max-width:760px){.st-key-ag_navbar{position:sticky;top:0;margin:0 0 14px;padding:10px}.st-key-ag_desktop_links{display:none}.st-key-ag_mobile_menu{display:block}.ag-hero{min-height:370px;padding:36px 23px}"
    ".ag-hero-title{letter-spacing:-1.5px}.ag-pak-flag{right:18px;top:17px;font-size:23px}.ag-feature{height:155px}"
    ".ag-footer{flex-direction:column;text-align:center}.st-key-ag_navbar div[data-testid='stHorizontalBlock']{flex-wrap:wrap}}"
    "</style>", unsafe_allow_html=True)
if st.session_state.ag_light_mode:
    st.markdown(f"<style>{LIGHT_THEME_CSS}</style>", unsafe_allow_html=True)

# ----------------------------- Load data -----------------------------
@st.cache_resource
def load_assets():
    model_bundle = None
    data = None
    model_error = None
    data_error = None
    try:
        model_bundle = joblib.load(MODEL_PATH)
    except Exception as exc:
        model_error = str(exc)
    try:
        data = pd.read_csv(DATA_PATH)
        if "Date" in data.columns:
            data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
        if "Year" in data.columns:
            data["Year"] = pd.to_numeric(data["Year"], errors="coerce")
        if "Flood_Occurred" in data.columns:
            data["Flood_Occurred"] = pd.to_numeric(data["Flood_Occurred"], errors="coerce")
        if "Month" not in data.columns and "Date" in data.columns:
            data["Month"] = data["Date"].dt.month
    except Exception as exc:
        data_error = str(exc)
    return model_bundle, data, model_error, data_error

bundle, flood_df, model_error, data_error = load_assets()

def clean_name(value):
    return str(value).strip()

def find_col(frame, candidates):
    lookup = {str(c).strip().lower().replace("_", " "): c for c in frame.columns}
    for candidate in candidates:
        key = candidate.lower().replace("_", " ")
        if key in lookup:
            return lookup[key]
    return None

def get_locations(frame):
    if frame is None:
        return ["Punjab"], ["Sargodha"]
    province_col = find_col(frame, ["Province"])
    district_col = find_col(frame, ["District"])
    provinces = sorted(frame[province_col].dropna().astype(str).unique().tolist()) if province_col else ["Punjab"]
    districts = sorted(frame[district_col].dropna().astype(str).unique().tolist()) if district_col else ["Sargodha"]
    return provinces, districts

provinces, all_districts = get_locations(flood_df)

def districts_for_province(province):
    if flood_df is not None and "Province" in flood_df.columns and "District" in flood_df.columns:
        subset = flood_df[flood_df["Province"].astype(str).str.casefold() == str(province).casefold()]
        vals = sorted(subset["District"].dropna().astype(str).unique().tolist())
        if vals:
            return vals
    return all_districts

def get_monthly_rate(province, district, month):
    if flood_df is None or "Flood_Occurred" not in flood_df.columns:
        return None
    temp = flood_df.copy()
    if "Province" in temp.columns:
        temp = temp[temp["Province"].astype(str).str.casefold() == str(province).casefold()]
    if "District" in temp.columns:
        temp = temp[temp["District"].astype(str).str.casefold() == str(district).casefold()]
    if "Month" in temp.columns:
        temp = temp[pd.to_numeric(temp["Month"], errors="coerce") == int(month)]
    if temp.empty:
        return None
    return float(temp["Flood_Occurred"].mean() * 100)

def build_model_input(province, district, year, month):
    if not isinstance(bundle, dict) or "model" not in bundle or "feature_columns" not in bundle:
        return None
    features = list(bundle["feature_columns"])
    row = pd.DataFrame(np.zeros((1, len(features))), columns=features)
    for col, val in [("Year", year), ("Month", month)]:
        if col in row.columns:
            row.loc[0, col] = val
    # One-hot columns are set only when the exact training column exists.
    for col in row.columns:
        if col.casefold() == str(district).casefold():
            row.loc[0, col] = 1
        if col.casefold() == str(province).casefold():
            row.loc[0, col] = 1
    return row

def get_model_prediction(province, district, year, month):
    if bundle is None:
        return None, None, "Model file could not be loaded."
    try:
        x = build_model_input(province, district, year, month)
        if x is None:
            return None, None, "Model bundle is missing expected keys."
        model = bundle["model"]
        pred = int(model.predict(x)[0])
        probability = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(x)[0]
            classes = list(model.classes_)
            if 1 in classes:
                probability = float(probs[classes.index(1)]) * 100
        return pred, probability, None
    except Exception as exc:
        return None, None, str(exc)

# ----------------------------- Coordinates / map -----------------------------
@st.cache_data
def load_coordinates():
    if not COORD_PATH.exists():
        return pd.DataFrame()
    try:
        c = pd.read_csv(COORD_PATH)
        return c
    except Exception:
        return pd.DataFrame()

coords_df = load_coordinates()

def coordinate_for_district(district):
    if coords_df.empty:
        return None
    dcol = find_col(coords_df, ["District", "District_Name", "Name"])
    latcol = find_col(coords_df, ["Latitude", "Lat"])
    loncol = find_col(coords_df, ["Longitude", "Lon", "Long", "Lng"])
    if not all([dcol, latcol, loncol]):
        return None
    matches = coords_df[coords_df[dcol].astype(str).str.casefold() == str(district).casefold()]
    if matches.empty:
        return None
    try:
        return float(matches.iloc[0][latcol]), float(matches.iloc[0][loncol])
    except Exception:
        return None

@st.cache_data(ttl=86400)
def geocode_district_online(district, province):
    """Find district coordinates using Open-Meteo geocoding; no CSV required."""
    try:
        response = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": f"{district}, {province}, Pakistan", "count": 8, "language": "en", "format": "json"},
            timeout=12,
        )
        response.raise_for_status()
        results = response.json().get("results", [])
        if not results:
            response = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": district, "count": 10, "language": "en", "format": "json"},
                timeout=12,
            )
            response.raise_for_status()
            results = response.json().get("results", [])
        for item in results:
            if str(item.get("country", "")).casefold() == "pakistan":
                return float(item["latitude"]), float(item["longitude"]), item.get("name", district)
        if results:
            item = results[0]
            return float(item["latitude"]), float(item["longitude"]), item.get("name", district)
    except Exception:
        return None
    return None

def make_pakistan_map(province=None, district=None):
    fig = go.Figure()
    fig.add_trace(go.Choropleth(
        locations=["Pakistan"], z=[1], locationmode="country names",
        colorscale=[[0, "#126b5c"], [1, "#126b5c"]],
        showscale=False, marker_line_color="#a6f3d5", marker_line_width=2,
        name="Pakistan",
        hovertemplate="<b>Pakistan</b><extra>Country outline</extra>",
    ))
    loc = coordinate_for_district(district) if district else None
    if loc is None and district and province:
        found = geocode_district_online(district, province)
        if found:
            loc = (found[0], found[1])
    if loc:
        fig.add_trace(go.Scattergeo(
            lon=[loc[1]], lat=[loc[0]], text=[district],
            mode="markers+text", name="Selected district",
            textposition="top center",
            marker=dict(size=13, color="#ffd166", line=dict(width=2, color="#ffffff")),
            hovertemplate="<b>%{text}</b><br>Selected district<extra></extra>",
        ))
    fig.update_geos(
        scope="asia", projection_type="mercator",
        center=dict(lat=29.5, lon=69.5),
        lataxis_range=[23, 38], lonaxis_range=[60, 78],
        showland=True, landcolor="rgb(15,52,55)",
        showocean=True, oceancolor="rgb(5,24,34)",
        showcountries=True, countrycolor="rgba(190,230,218,.75)",
        showcoastlines=True, coastlinecolor="#8bd9c2",
        showlakes=True, lakecolor="rgb(10,50,62)",
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        title=dict(text=f"Pakistan • Selected district: {district or 'All districts'}", font=dict(color="#eafff7", size=17)),
        height=560, margin=dict(l=0, r=0, t=45, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#eafff7"),
        legend=dict(bgcolor="rgba(4,25,30,.7)", bordercolor="rgba(130,220,190,.2)", borderwidth=1),
    )
    return fig

# ----------------------------- Navigation -----------------------------
PAGES = [
    "Home", "Flood Prediction", "Pakistan Map", "Weather Monitoring",
    "Analytics", "AI Agents", "Resources", "Public Alerts", "About"
]
if "page" not in st.session_state:
    st.session_state.page = "Home"

def go_to(page):
    st.session_state.page = page

# ----------------------------- Premium sticky navigation -----------------------------
NAV_ITEMS = [
    ("Dashboard", "Home", "⌂"),
    ("Flood Prediction", "Flood Prediction", "🌊"),
    ("Pakistan Map", "Pakistan Map", "⌖"),
    ("Weather", "Weather Monitoring", "☁"),
    ("Analytics", "Analytics", "▥"),
    ("Alerts", "Public Alerts", "♢"),
    ("About", "About", "ⓘ"),
]
NAV_URDU = ["ڈیش بورڈ", "فلڈ پیش گوئی", "پاکستان نقشہ", "موسم", "تجزیات", "الرٹس", "تعارف"]
with st.container(key="ag_navbar"):
    brand_col, links_col, theme_col, lang_col = st.columns([2.05, 7.4, .85, .95], vertical_alignment="center")
    with brand_col:
        logo_col, name_col = st.columns([.62, 2.2], vertical_alignment="center")
        with logo_col:
            if LOGO_PATH.exists():
                st.image(str(LOGO_PATH), width=48)
            else:
                st.markdown("<div style='font-size:36px;line-height:1'>🌊</div>", unsafe_allow_html=True)
        with name_col:
            st.markdown("<div class='ag-brand'><div><div class='ag-brand-name'>AquaGuard <span>AI</span></div><div class='ag-brand-tag'>FLOOD INTELLIGENCE · PAKISTAN</div></div></div>", unsafe_allow_html=True)
    with links_col:
        with st.container(key="ag_desktop_links"):
            nav_cols = st.columns(7, gap="small")
            for idx, (label, target, icon) in enumerate(NAV_ITEMS):
                with nav_cols[idx]:
                    shown = f"{icon} {NAV_URDU[idx]}" if st.session_state.ag_language == "اردو" else f"{icon} {label}"
                    if st.button(shown, key=f"ag_nav_{idx}", use_container_width=True,
                                 type="primary" if st.session_state.page == target else "secondary"):
                        go_to(target)
                        st.rerun()
        with st.container(key="ag_mobile_menu"):
            with st.popover("☰  Menu", use_container_width=True):
                for idx, (label, target, icon) in enumerate(NAV_ITEMS):
                    if st.button(f"{icon}  {label}", key=f"ag_mobile_nav_{idx}", use_container_width=True,
                                 type="primary" if st.session_state.page == target else "secondary"):
                        go_to(target)
                        st.rerun()
    with theme_col:
        st.toggle("Light mode", key="ag_light_mode", help="Switch between dark and light appearance")
    with lang_col:
        st.selectbox("Language", ["English", "اردو"], key="ag_language", label_visibility="collapsed")

# Keep the two existing secondary sections accessible without crowding the main navigation.
with st.expander("More project sections · AI Agents and Emergency Resources"):
    more_a, more_b = st.columns(2)
    with more_a:
        if st.button("🤖 AI Agents", key="ag_more_agents", use_container_width=True):
            go_to("AI Agents"); st.rerun()
    with more_b:
        if st.button("📦 Emergency Resources", key="ag_more_resources", use_container_width=True):
            go_to("Resources"); st.rerun()

page = st.session_state.page

# ----------------------------- HOME -----------------------------
if page == "Home":
    hero_background = f'url("data:image/png;base64,{bg_b64}")' if bg_b64 else 'linear-gradient(120deg,#002b35,#001c20)'
    st.markdown(
        f"""
        <section class="ag-hero" style='background-image:{hero_background}'>
          <div class="ag-pak-flag" title="Pakistan">🇵🇰</div>
          <div class="ag-hero-content">
            <div class="ag-kicker">Smart Technology for a Safer Pakistan</div>
            <div class="ag-hero-title">AquaGuard <span>AI</span></div>
            <div class="ag-hero-sub">AI-Powered <span class="ag-highlight">Flood Prediction</span> System</div>
            <p class="ag-hero-copy">Predict flood risk, stay informed and help build a safer, more prepared Pakistan.</p>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    cta_col, _ = st.columns([1.55, 5.5])
    with cta_col:
        if st.button("Get Started  →", key="ag_get_started", type="primary", use_container_width=True):
            go_to("Flood Prediction")
            st.rerun()

    st.markdown("<div class='ag-section-head'>Explore AquaGuard AI</div>", unsafe_allow_html=True)
    feature_items = [
        ("🌊", "Flood Prediction", "Predict risk easily", "Flood Prediction", "ag_feature_flood"),
        ("📍", "Pakistan Map", "View risk by district", "Pakistan Map", "ag_feature_map"),
        ("🌦️", "Weather Info", "Live weather updates", "Weather Monitoring", "ag_feature_weather"),
        ("🛡️", "Safety Tips", "Stay prepared", "Resources", "ag_feature_safety"),
        ("📣", "Public Alerts", "Get safety alerts", "Public Alerts", "ag_feature_alerts"),
    ]
    feature_cols = st.columns(5, gap="medium")
    for col, (icon, title, desc, target, key) in zip(feature_cols, feature_items):
        with col:
            st.markdown(
                f"<div class='ag-feature'><div class='ag-feature-icon'>{icon}</div>"
                f"<h4>{title}</h4><p>{desc}</p><div class='ag-feature-arrow'>↗</div></div>",
                unsafe_allow_html=True,
            )
            if st.button("↗", key=key, help=f"Open {title}"):
                go_to(target)
                st.rerun()

    st.markdown("<div class='ag-section-head'>More tools</div>", unsafe_allow_html=True)
    extra_a, extra_b = st.columns(2)
    with extra_a:
        if st.button("🤖 Open AI Agents", use_container_width=True):
            go_to("AI Agents"); st.rerun()
    with extra_b:
        if st.button("📦 Open Emergency Resources", use_container_width=True):
            go_to("Resources"); st.rerun()

    st.markdown("### Flood intelligence at a glance")
    if flood_df is not None:
        m1, m2, m3, m4 = st.columns(4)
        total_records = len(flood_df)
        district_count = flood_df["District"].nunique() if "District" in flood_df.columns else len(all_districts)
        years = flood_df["Year"].dropna()
        with m1: st.metric("Historical records", f"{total_records:,}")
        with m2: st.metric("Districts covered", f"{district_count:,}")
        with m3: st.metric("Data start", int(years.min()) if len(years) else "—")
        with m4: st.metric("Data end", int(years.max()) if len(years) else "—")
    else:
        st.info("Dataset file not found. Upload pakistan_flood_unified.csv to the GitHub repository.")
    st.markdown("### What AquaGuard AI supports")
    cards = st.columns(3)
    features = [
        ("Flood-risk estimation", "Uses the trained machine-learning model and historical Pakistan flood records."),
        ("Geographic awareness", "Explore district locations and identify the selected area on the Pakistan map."),
        ("Response planning", "View illustrative emergency resource plans, evacuation guidance and public alerts."),
    ]
    for col, (title, desc) in zip(cards, features):
        with col:
            st.markdown(f"<div class='info-card'><h4>{title}</h4><p>{desc}</p></div>", unsafe_allow_html=True)

# ----------------------------- FLOOD PREDICTION -----------------------------
elif page == "Flood Prediction":
    st.markdown("<div class='section-kicker'>DISTRICT RISK ASSESSMENT</div>", unsafe_allow_html=True)
    st.title("Flood Prediction")
    st.write("Select an area and time period to generate a model-based flood-risk estimate.")
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### Select location")
            province = st.selectbox("Province / Region", provinces, key="pred_province")
            district_options = districts_for_province(province)
            default_district = district_options.index("Sargodha") if "Sargodha" in district_options else 0
            district = st.selectbox("District", district_options, index=default_district, key="pred_district")
            st.markdown("#### Select time period")
            today = date.today()
            year_options = list(range(2017, max(2036, today.year + 6)))
            default_year = today.year if today.year in year_options else 2026
            year = st.selectbox("Year", year_options, index=year_options.index(default_year), key="pred_year")
            month_names = ["January","February","March","April","May","June","July","August","September","October","November","December"]
            month = st.selectbox("Month", list(range(1,13)), index=6, format_func=lambda x: month_names[x-1], key="pred_month")
            run_prediction = st.button("Generate Flood Risk Assessment", use_container_width=True)
    with right:
        st.markdown("#### Assessment overview")
        st.markdown(
            "<div class='info-card'><h4>How to read this result</h4>"
            "<p>The current trained model estimates risk from historical patterns and the selected year, month, province and district. "
            "It does not receive live rainfall or river-gauge measurements.</p></div>",
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        if run_prediction:
            pred, model_probability, err = get_model_prediction(province, district, year, month)
            historical_rate = get_monthly_rate(province, district, month)
            if err:
                st.error(f"Prediction could not be generated: {err}")
            else:
                # A smoothed district-month historical occurrence indicator is more honest
                # than presenting an uncalibrated classifier score as a real future probability.
                seasonal_score = None
                if flood_df is not None:
                    dcol = find_col(flood_df, ["District"])
                    pcol = find_col(flood_df, ["Province"])
                    mcol = find_col(flood_df, ["Month"])
                    tcol = find_col(flood_df, ["Flood_Occurred"])
                    subset = flood_df.copy()
                    if dcol:
                        subset = subset[subset[dcol].astype(str).str.casefold() == str(district).casefold()]
                    if pcol:
                        subset = subset[subset[pcol].astype(str).str.casefold() == str(province).casefold()]
                    if mcol:
                        subset = subset[pd.to_numeric(subset[mcol], errors="coerce") == int(month)]
                    if tcol and len(subset):
                        base_subset = flood_df[flood_df[dcol].astype(str).str.casefold() == str(district).casefold()] if dcol else flood_df
                        base_rate = float(base_subset[tcol].mean())
                        seasonal_score = float((subset[tcol].sum() + 5 * base_rate) / (len(subset) + 5) * 100)
                if seasonal_score is None:
                    seasonal_score = historical_rate
                risk = "HIGH" if seasonal_score is not None and seasonal_score >= 60 else (
                    "MODERATE" if seasonal_score is not None and seasonal_score >= 30 else "LOW"
                )
                st.session_state.last_assessment = {
                    "province": province, "district": district, "year": year,
                    "month": month, "prediction": pred, "probability": seasonal_score,
                    "historical_rate": historical_rate, "risk": risk
                }
        result = st.session_state.get("last_assessment")
        if result:
            st.markdown(f"**{result['district']}, {result['province']} — {month_names[result['month']-1]} {result['year']}**")
            risk = result["risk"]
            if risk == "HIGH":
                st.error("HIGH FLOOD RISK — extra preparedness is recommended.")
            elif risk == "MODERATE":
                st.warning("MODERATE FLOOD RISK — monitor conditions and stay prepared.")
            else:
                st.success("LOW MODEL-ESTIMATED RISK — continue routine monitoring.")
            if result["probability"] is not None:
                st.metric("Historical seasonal risk indicator", f"{result['probability']:.1f}%")
            st.metric("Model classification", "Flood risk detected" if result["prediction"] == 1 else "No flood detected")
            if result["historical_rate"] is not None:
                st.metric("Historical flood occurrence for this district/month", f"{result['historical_rate']:.1f}%")
            if result["year"] > 2025:
                st.warning(
                    "Long-term seasonal estimate: this uses the district's historical flood pattern for the selected month. "
                    "It does not predict the actual weather or guarantee a flood in this future year."
                )
            else:
                st.info("This is a historical-pattern indicator alongside the model classification, not a live weather-based forecast.")
            st.caption("A seasonal indicator is not the chance of a flood on a specific day. Actual flood forecasting needs rainfall, river level and soil-moisture inputs.")
        else:
            st.info("Choose the location and period, then select **Generate Flood Risk Assessment**.")

# ----------------------------- PAKISTAN MAP -----------------------------
elif page == "Pakistan Map":
    st.markdown("<div class='section-kicker'>GEOGRAPHIC FLOOD AWARENESS</div>", unsafe_allow_html=True)
    st.title("Pakistan Flood Map")
    st.write("Select a province and district to focus the map on the selected location.")
    map_c1, map_c2 = st.columns([1, 2.3], gap="large")
    with map_c1:
        province = st.selectbox("Province / Region", provinces, key="map_province")
        ds = districts_for_province(province)
        district = st.selectbox("District", ds, key="map_district")
        st.markdown("<div class='info-card'><h4>Selected area</h4><p>"
                    + str(district) + ", " + str(province)
                    + "</p></div>", unsafe_allow_html=True)
        loc = coordinate_for_district(district)
        if loc is None:
            online_loc = geocode_district_online(district, province)
            if online_loc:
                loc = (online_loc[0], online_loc[1])
        if loc:
            st.success(f"Selected district location: {loc[0]:.3f}, {loc[1]:.3f}")
        else:
            st.info("Could not find district coordinates automatically. The Pakistan outline will still be displayed.")
    with map_c2:
        st.plotly_chart(make_pakistan_map(province, district), use_container_width=True, config={"displayModeBar": False})
    st.caption("The green shape shows Pakistan. The yellow marker identifies the selected district when its location can be found. This is a district location marker, not its administrative boundary polygon.")

# ----------------------------- WEATHER -----------------------------
elif page == "Weather Monitoring":
    st.markdown("<div class='section-kicker'>WEATHER CONTEXT</div>", unsafe_allow_html=True)
    st.title("Weather Monitoring")
    st.write("Check an available short-range forecast for a district. No manual rainfall guess or coordinates CSV is required.")
    p1, p2 = st.columns(2)
    with p1:
        province = st.selectbox("Province / Region", provinces, key="weather_province")
        district = st.selectbox("District", districts_for_province(province), key="weather_district")
    with p2:
        st.markdown("<div class='info-card'><h4>What this forecast means</h4><p>Rainfall and rain probability are weather indicators. Flood risk also depends on rivers, soil saturation, drainage and local conditions.</p></div>", unsafe_allow_html=True)
    if st.button("Get 7-day weather forecast", use_container_width=True):
        location = coordinate_for_district(district)
        if location is None:
            found = geocode_district_online(district, province)
            location = (found[0], found[1]) if found else None
        if not location:
            st.warning("We could not locate this district automatically. Try another district or add district_coordinates.csv.")
        else:
            try:
                response = requests.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": location[0], "longitude": location[1],
                        "daily": "precipitation_sum,precipitation_probability_max,temperature_2m_max",
                        "forecast_days": 7, "timezone": "auto"
                    },
                    timeout=15,
                )
                response.raise_for_status()
                daily = response.json().get("daily", {})
                forecast = pd.DataFrame({
                    "Date": daily.get("time", []),
                    "Rainfall (mm)": daily.get("precipitation_sum", []),
                    "Rain chance (%)": daily.get("precipitation_probability_max", []),
                    "Max temperature (°C)": daily.get("temperature_2m_max", []),
                })
                if forecast.empty:
                    st.info("The weather service did not return forecast values for this location.")
                else:
                    st.success(f"7-day weather forecast for {district}, {province}")
                    st.dataframe(forecast, use_container_width=True, hide_index=True)
                    chart = px.bar(
                        forecast, x="Date", y="Rainfall (mm)",
                        title=f"Expected daily rainfall — {district}",
                        hover_data=["Rain chance (%)", "Max temperature (°C)"],
                    )
                    chart.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#eafff7", yaxis_title="Rainfall (mm)", xaxis_title="Forecast date",
                    )
                    st.plotly_chart(chart, use_container_width=True)
                    max_rain = pd.to_numeric(forecast["Rainfall (mm)"], errors="coerce").max()
                    max_chance = pd.to_numeric(forecast["Rain chance (%)"], errors="coerce").max()
                    w1, w2 = st.columns(2)
                    w1.metric("Highest forecast daily rainfall", f"{max_rain:.1f} mm" if pd.notna(max_rain) else "—")
                    w2.metric("Highest rain probability", f"{max_chance:.0f}%" if pd.notna(max_chance) else "—")
            except Exception as exc:
                st.error(f"Weather forecast is temporarily unavailable: {exc}")
    st.markdown("### Historical seasonal context")
    month_choice = st.selectbox(
        "Choose a month to view past flood occurrence",
        list(range(1,13)),
        format_func=lambda x: ["January","February","March","April","May","June","July","August","September","October","November","December"][x-1],
        key="weather_month",
    )
    historical_rate = get_monthly_rate(province, district, month_choice)
    if historical_rate is not None:
        st.metric("Historical flood occurrence in this district/month", f"{historical_rate:.1f}%")
    else:
        st.info("Historical monthly flood occurrence is unavailable for this district in the current dataset.")
    st.caption("Weather provider: Open-Meteo. Forecast range is short-term and changes as new forecasts are issued. Historical flood occurrence is not a weather forecast.")

# ----------------------------- ANALYTICS -----------------------------
elif page == "Analytics":
    st.markdown("<div class='section-kicker'>MODEL PERFORMANCE</div>", unsafe_allow_html=True)
    st.title("Analytics & Model Evaluation")
    st.write("Reported evaluation results from the saved Random Forest model's test set.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", "96.73%")
    m2.metric("Precision", "99.08%")
    m3.metric("Recall", "96.24%")
    m4.metric("F1-score", "97.64%")
    st.markdown("### Confusion matrix")
    cm = np.array([[8281, 179], [755, 19348]])
    fig = go.Figure(data=go.Heatmap(
        z=cm, x=["Predicted: No Flood", "Predicted: Flood"],
        y=["Actual: No Flood", "Actual: Flood"],
        text=cm, texttemplate="%{text:,}", textfont={"size":20, "color":"white"},
        colorscale=[[0,"#103b40"],[0.5,"#147c69"],[1,"#28b78e"]],
        showscale=True, hovertemplate="Actual: %{y}<br>%{x}<br>Records: %{z:,}<extra></extra>"
    ))
    fig.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color="#eafff7", margin=dict(l=10,r=10,t=20,b=20))
    st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("<div class='info-card'><h4>Correct predictions</h4><p>27,629 test records were classified correctly (true negatives + true positives).</p></div>", unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='info-card'><h4>Incorrect predictions</h4><p>934 test records were classified incorrectly (false positives + false negatives).</p></div>", unsafe_allow_html=True)
    st.caption("These are the recorded evaluation results for the existing test split. They do not establish future-year forecasting accuracy.")

# ----------------------------- AI AGENTS -----------------------------
elif page == "AI Agents":
    st.markdown("<div class='section-kicker'>COORDINATED RESPONSE SUPPORT</div>", unsafe_allow_html=True)
    st.title("AI Agent Network")
    st.write("Specialized software agents organize the model output into practical disaster-response information.")
    agent_data = [
        ("01", "Flood Prediction Agent", "Uses the trained ML model to estimate flood risk for the selected district and period."),
        ("02", "Weather Monitoring Agent", "Displays available forecast information and historical seasonal context."),
        ("03", "Emergency Response Agent", "Summarizes the response priority based on the assessed risk level."),
        ("04", "Resource Allocation Agent", "Suggests illustrative food, water, medical, shelter and rescue resource quantities."),
        ("05", "Evacuation Planning Agent", "Provides preparedness and evacuation guidance for high-risk situations."),
        ("06", "Public Alert Agent", "Creates a sample public warning message based on the selected risk level."),
        ("07", "Coordinator Agent", "Combines the outputs into one dashboard assessment for the user."),
    ]
    for i in range(0, len(agent_data), 2):
        cols = st.columns(2)
        for col, item in zip(cols, agent_data[i:i+2]):
            with col:
                num, title, desc = item
                st.markdown(f"<div class='info-card' style='margin-bottom:14px'><div style='color:#80e4c2;font-weight:800'>{num} / AQUAGUARD AGENT</div><h4 style='margin-top:8px'>{title}</h4><p>{desc}</p></div>", unsafe_allow_html=True)
    st.info("These agents are decision-support demonstrations in the current app. They do not dispatch rescue teams, send real alerts or contact emergency services.")

# ----------------------------- RESOURCES -----------------------------
elif page == "Resources":
    st.markdown("<div class='section-kicker'>EMERGENCY PREPAREDNESS</div>", unsafe_allow_html=True)
    st.title("Emergency Resource Planner")
    st.write("Illustrative planning guide to help organize essential supplies for a flood-affected community.")
    x, y = st.columns([1, 1.2], gap="large")
    with x:
        with st.container(border=True):
            st.markdown("#### Planning inputs")
            people = st.number_input("People requiring support", min_value=1, max_value=100000, value=500, step=50)
            days = st.slider("Estimated support duration (days)", 1, 14, 3)
            risk_level = st.selectbox("Risk level", ["High", "Moderate", "Low"])
            calculate = st.button("Calculate resource guide", use_container_width=True)
    with y:
        if calculate or "resource_plan" not in st.session_state:
            multiplier = 1.0 if risk_level == "High" else (0.7 if risk_level == "Moderate" else 0.4)
            plan = {
                "Drinking water (litres)": int(people * 3 * days * multiplier),
                "Food packs": int(people * days * multiplier),
                "Basic medical kits": max(1, int(np.ceil(people / 50 * multiplier))),
                "Family shelter units": max(1, int(np.ceil(people / 5 * multiplier))),
                "Response teams (planning estimate)": max(1, int(np.ceil(people / 100 * multiplier))),
            }
            st.session_state.resource_plan = plan
        st.markdown("#### Suggested planning quantities")
        plan = st.session_state.resource_plan
        for label, amount in plan.items():
            st.markdown(f"<div class='info-card' style='min-height:0;margin-bottom:9px;padding:13px 17px'><div style='display:flex;justify-content:space-between;gap:12px'><span>{label}</span><b style='color:#8ce9c8'>{amount:,}</b></div></div>", unsafe_allow_html=True)
        st.caption("These are simplified planning estimates for a student demonstration, not official government standards or live inventory.")
    st.markdown("### Basic flood emergency checklist")
    checklist = [
        "Keep clean drinking water and ready-to-eat food available.",
        "Keep essential medicines and a first-aid kit accessible.",
        "Protect identity documents and important phone numbers in waterproof packaging.",
        "Charge phones and power banks; keep a torch and batteries.",
        "Follow official district administration and rescue-service instructions.",
        "Move to higher ground when instructed; never walk or drive through floodwater.",
    ]
    for item in checklist:
        st.markdown(f"- {item}")

# ----------------------------- PUBLIC ALERTS -----------------------------
elif page == "Public Alerts":
    st.markdown("<div class='section-kicker'>COMMUNITY SAFETY INFORMATION</div>", unsafe_allow_html=True)
    st.title("Public Safety Alerts")
    st.write("Generate a clear sample advisory for the selected district. This dashboard does not send messages to the public.")
    pcol, dcol, rcol = st.columns(3)
    with pcol:
        province = st.selectbox("Province / Region", provinces, key="alert_province")
    with dcol:
        district = st.selectbox("District", districts_for_province(province), key="alert_district")
    with rcol:
        level = st.selectbox("Alert level", ["Red — High Risk", "Orange — Moderate Risk", "Green — Advisory"])
    if level.startswith("Red"):
        st.error("RED ALERT — FLOOD EMERGENCY PREPAREDNESS")
        advice = [
            "Follow evacuation instructions issued by local authorities immediately.",
            "Move people, children, older adults and people needing assistance to safer elevated locations.",
            "Avoid riverbanks, bridges, drainage channels and moving floodwater.",
            "Keep drinking water, medicines, food, documents and phone chargers ready.",
            "Use official Rescue 1122 and district administration updates for verified instructions.",
        ]
        message = f"FLOOD WARNING for {district}, {province}: High-risk conditions are indicated by the assessment. Follow official evacuation guidance, move away from flood-prone areas when instructed, and keep emergency essentials ready."
    elif level.startswith("Orange"):
        st.warning("ORANGE ALERT — HEIGHTENED PREPAREDNESS")
        advice = [
            "Monitor official weather and district administration updates.",
            "Prepare an emergency bag with medicines, water, food and documents.",
            "Check safe routes and identify a nearby elevated location.",
            "Avoid unnecessary travel near rivers and water channels during heavy rain.",
        ]
        message = f"FLOOD WATCH for {district}, {province}: Stay alert, monitor official updates and prepare essential supplies in case conditions worsen."
    else:
        st.success("GREEN ADVISORY — ROUTINE AWARENESS")
        advice = [
            "Stay informed through official weather and local administration updates.",
            "Keep emergency contacts and basic supplies available.",
            "Do not ignore sudden changes in river or drainage conditions.",
        ]
        message = f"SAFETY ADVISORY for {district}, {province}: Continue routine awareness and follow official weather and local administration updates."
    st.markdown("### Recommended public actions")
    for item in advice:
        st.markdown(f"- {item}")
    st.markdown("### Sample public message")
    st.markdown(f"<div class='info-card'><h4>{district}, {province}</h4><p>{message}</p></div>", unsafe_allow_html=True)
    if st.button("Prepare public message", use_container_width=True):
        st.session_state["copied_alert"] = message
    if st.session_state.get("copied_alert"):
        st.text_area("Prepared public message — select the text and copy it", value=st.session_state["copied_alert"], height=125)
        st.caption("This is a ready-to-copy sample message. No alert has been sent.")

# ----------------------------- ABOUT -----------------------------
elif page == "About":
    st.markdown("<div class='section-kicker'>PROJECT OVERVIEW</div>", unsafe_allow_html=True)
    st.title("About AquaGuard AI")
    st.write("An academic AI project focused on flood-risk estimation and disaster-response support for Pakistan.")
    st.markdown("### Project details")
    details = [
        "**Problem addressed:** Flood risk affects communities, infrastructure and emergency services. Timely risk information can support preparedness and response planning.",
        "**Project objective:** Estimate district-level flood risk and organize supporting response guidance through specialized software agents.",
        "**Dataset:** `pakistan_flood_unified.csv`, containing 142,814 records with date, year, district, province, flood-affected area and flood occurrence fields.",
        "**Historical coverage:** 2017–2025 in the current unified dataset.",
        "**Machine-learning approach:** A Random Forest classifier was trained using encoded district/province and time-based features.",
        "**Model comparison:** Three candidate machine-learning models were evaluated during development; Random Forest is the model currently saved and used by the application.",
        "**Selected model results:** Accuracy 96.73%, Precision 99.08%, Recall 96.24% and F1-score 97.64% on the recorded test split.",
        "**Multi-agent layer:** Flood Prediction, Weather Monitoring, Emergency Response, Resource Allocation, Evacuation Planning, Public Alert and Coordinator agents.",
        "**Application:** Streamlit dashboard with prediction, map, weather context, analytics, agents, resources and public safety pages.",
    ]
    for item in details:
        st.markdown(f"- {item}")
    st.markdown("### Important limitations")
    st.warning(
        "The current Random Forest model was trained on historical records ending in 2025 and uses year, month, district and province features. "
        "It does not currently use future rainfall forecasts, live river-gauge readings or soil-moisture measurements as model inputs. "
        "Therefore, results for years after 2025 are experimental estimates, not validated future flood forecasts."
    )
    st.markdown("### Future improvements")
    for item in [
        "Integrate verified rainfall forecasts and river-level observations where available.",
        "Add soil moisture, topography and other relevant hydrological predictors.",
        "Evaluate using time-based validation to test performance on genuinely later periods.",
        "Connect official emergency information sources and clearly distinguish sample alerts from real notifications.",
    ]:
        st.markdown(f"- {item}")

# ----------------------------- AquaGuard branded footer -----------------------------
st.markdown("""
<div class="ag-footer">
  <div>
    <strong>〰 Together for a Flood-Safe Pakistan</strong><br>
    <small>AquaGuard AI · AI-powered flood intelligence and response support</small>
  </div>
  <svg viewBox="0 0 160 90" role="img" aria-label="Decorative Pakistan outline">
    <path d="M56 5 L72 10 L80 21 L93 23 L99 34 L115 38 L108 50 L118 61 L106 70 L98 83 L82 78 L72 65 L58 67 L52 54 L39 49 L43 36 L33 27 L45 20 Z"
      fill="none" stroke="#00e5cc" stroke-width="2.4" stroke-linejoin="round"/>
    <path d="M8 47 C22 30 34 64 48 47 S74 30 88 47 S114 64 128 47 S148 34 154 45"
      fill="none" stroke="#00e5cc" stroke-width="2" stroke-linecap="round" opacity=".8"/>
  </svg>
</div>
""", unsafe_allow_html=True)

with st.expander("Project file status (for troubleshooting)"):
    st.write("Model file:", "Found" if MODEL_PATH.exists() else "Missing — upload flood_risk_model.pkl")
    st.write("Dataset file:", "Found" if DATA_PATH.exists() else "Missing — upload pakistan_flood_unified.csv")
    st.write("Logo file:", "Found" if LOGO_PATH.exists() else "Not found — upload house.png to show your own logo")
    st.write("Background file:", "Found" if BG_PATH.exists() else "Not found — using built-in dark emerald background")
    st.write("District coordinates:", "Found" if COORD_PATH.exists() else "Optional file not found")
    if model_error:
        st.error(f"Model loading detail: {model_error}")
    if data_error:
        st.error(f"Dataset loading detail: {data_error}")
