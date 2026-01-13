import math
import numpy as np
import pandas as pd
import streamlit as st
import folium
from shapely.geometry import Point
from streamlit_folium import st_folium
import geopandas as gpd

# run command: streamlit run app.py

CSV_PATH = "uscities.csv"
STATES_SHP = "cb_2018_us_state_20m/cb_2018_us_state_20m.shp"

DEFAULT_K = 10
DEFAULT_ALPHA = 0.1
DEFAULT_BETA = 2.0
DEFAULT_PERCENTILE = 75

@st.cache_data
def load_cities():
    df = pd.read_csv(CSV_PATH)
    df = df.dropna(subset=["population"])
    df["population"] = df["population"].astype(float)
    return df

@st.cache_data
def load_states():
    gdf = gpd.read_file(STATES_SHP)
    return {row["NAME"]: row["geometry"] for _, row in gdf.iterrows()}

df_cities = load_cities()
states = load_states()

def haversine_km(a, b):
    lon1, lat1 = map(math.radians, a)
    lon2, lat2 = map(math.radians, b)
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(h))

def filter_by_polygon(df, polygon):
    mask = df.apply(lambda r: polygon.contains(Point(r["lng"], r["lat"])), axis=1)
    return df[mask]

def select_cities(cities, n, alpha, beta):
    if len(cities) == 0:
        return {}
    if len(cities) <= n:
        return cities
    selected = [max(cities, key=lambda c: c["population"])]
    while len(selected) < n:
        best_city = None
        best_score = -1
        for c in cities:
            if c in selected:
                continue
            min_dist = min(haversine_km((c["lng"], c["lat"]), (s["lng"], s["lat"])) for s in selected)
            score = alpha * min_dist + beta * np.log(c["population"] + 1)
            if score > best_score:
                best_score = score
                best_city = c
        selected.append(best_city)
    return selected

def format_population(pop):
    if pop < 10_000:
        return f"{int(pop):,}"
    elif pop < 1_000_000:
        return f"{int(pop/1000)}k"
    else:
        return f"{pop/1_000_000:.1f}m"

st.set_page_config(layout="wide")
st.title("Uniform US City Selection")

k = st.sidebar.slider("Number of cities", 3, 20, DEFAULT_K)
alpha = st.sidebar.slider("Spatial weight (α)", 0.01, 0.3, DEFAULT_ALPHA)
beta = st.sidebar.slider("Population weight (β)", 0.0, 5.0, DEFAULT_BETA)

if "percentile_value" not in st.session_state:
    st.session_state.percentile_value = DEFAULT_PERCENTILE

use_percentile = st.sidebar.checkbox("Use population cutoff", value=True)
if use_percentile:
    st.session_state.percentile_value = st.sidebar.slider(
        "Population percentile cutoff", 0, 99, st.session_state.percentile_value
    )
percentile = st.session_state.percentile_value if use_percentile else 0

mode = st.sidebar.radio("Region", ["CONUS", "Single US State"])
state_name = st.sidebar.selectbox("Choose State", sorted(states.keys())) if mode == "Single US State" else None

if "selected_polygon" not in st.session_state:
    st.session_state.selected_polygon = None
if "selected_cities" not in st.session_state:
    st.session_state.selected_cities = None
if "center" not in st.session_state:
    st.session_state.center = [39, -98]
if "zoom" not in st.session_state:
    st.session_state.zoom = 4

CONUS_STATES = [
    'Alabama','Arizona','Arkansas','California','Colorado','Connecticut','Delaware','Florida',
    'Georgia','Idaho','Illinois','Indiana','Iowa','Kansas','Kentucky','Louisiana','Maine',
    'Maryland','Massachusetts','Michigan','Minnesota','Mississippi','Missouri','Montana',
    'Nebraska','Nevada','New Hampshire','New Jersey','New Mexico','New York','North Carolina',
    'North Dakota','Ohio','Oklahoma','Oregon','Pennsylvania','Rhode Island','South Carolina',
    'South Dakota','Tennessee','Texas','Utah','Vermont','Virginia','Washington','West Virginia',
    'Wisconsin','Wyoming'
]

if mode == "CONUS":
    polygons = [geom for name, geom in states.items() if name in CONUS_STATES]
    polygon = polygons[0]
    for p in polygons[1:]:
        polygon = polygon.union(p)
    st.session_state.selected_polygon = polygon
    st.session_state.center = [39, -98]
    st.session_state.zoom = 4
elif mode == "Single US State":
    polygon = states[state_name]
    st.session_state.selected_polygon = polygon
    st.session_state.center = [polygon.centroid.y, polygon.centroid.x]
    st.session_state.zoom = 6

m = folium.Map(location=st.session_state.center, zoom_start=st.session_state.zoom, tiles="cartodbpositron")
for name, geom in states.items():
    folium.GeoJson(
        geom.__geo_interface__,
        style_function=lambda _: {"color": "blue", "weight": 1, "fill": False},
        tooltip=name
    ).add_to(m)

if st.session_state.selected_polygon:
    folium.GeoJson(
        st.session_state.selected_polygon.__geo_interface__,
        style_function=lambda _: {"color": "blue", "weight": 2, "fill": False}
    ).add_to(m)

if st.session_state.selected_polygon:
    df_region = filter_by_polygon(df_cities, st.session_state.selected_polygon)
    n_cities = len(df_region)

    pct = percentile / 100.0
    if use_percentile and pct > 0.0 and n_cities > 100:
        pop_threshold = df_region["population"].quantile(pct)
        df_region_filtered = df_region[df_region["population"] >= pop_threshold]
    else:
        df_region_filtered = df_region.copy()

    cities_filtered = df_region_filtered.to_dict("records")
    if len(cities_filtered) < k:
        st.warning(f"Filtered cities fewer than requested ({len(df_region_filtered)} < {k}). Selecting top {k} largest cities instead.")
        cities_filtered = df_region.nlargest(k, "population").to_dict("records")

    selected = select_cities(cities_filtered, k, alpha, beta)
    st.session_state.selected_cities = selected

    st.write(f"Cities inside region: **{len(df_region)}**")
    st.write(f"Cities after percentile filter: **{len(cities_filtered)}**")

    m2 = folium.Map(location=st.session_state.center, zoom_start=st.session_state.zoom, tiles="cartodbpositron")
    folium.GeoJson(
        st.session_state.selected_polygon.__geo_interface__,
        style_function=lambda _: {"color": "blue", "weight": 2, "fill": False}
    ).add_to(m2)

    for c in st.session_state.selected_cities:
        folium.CircleMarker(location=[c["lat"], c["lng"]], radius=6, color="red", fill=True, fill_opacity=0.9).add_to(m2)
        label = f'{c["city"]} ({format_population(c["population"])})'
        folium.map.Marker([c["lat"], c["lng"]],
                          icon=folium.DivIcon(icon_size=(200, 36), icon_anchor=(0, 0),
                                              html=f'<div style="font-size:12px; font-weight:bold; color:black">{label}</div>')).add_to(m2)

    st_folium(m2, height=650, width=1100)

    out_df = pd.DataFrame([{
        "City": c["city"],
        "State": c["state_name"],
        "Population": int(c["population"]),
        "Lat": c["lat"],
        "Long": c["lng"]
    } for c in st.session_state.selected_cities]).sort_values("Population", ascending=False)

    st.subheader("Selected cities")
    st.dataframe(out_df, use_container_width=True)
