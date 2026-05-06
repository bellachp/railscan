"""Streamlit entry point — Rail Corridor Risk Scanner."""

import os
import tempfile
from datetime import date
from pathlib import Path

import ee
import folium
import geopandas as gpd
import streamlit as st
from folium.plugins import Draw
from streamlit_folium import st_folium

from src.analysis import flag_crossings, score_segments_relative, score_sightlines
from src.corridor import build_sightline_polygons, ring_buffers, segment_centerlines
from src.imagery import fetch_ndvi
from src.naip import fetch_naip_rgb
from src.osm import fetch_crossings, fetch_rail, fetch_roads
from src.viz import build_risk_map

# ── GEE init ────────────────────────────────────────────────────────────────
_gee_error: str | None = None
_project = os.environ.get("GCP_PROJECT_ID")
if not _project:
    _gee_error = "GCP_PROJECT_ID environment variable is not set."
else:
    try:
        ee.Initialize(project=_project)
    except Exception as exc:
        _gee_error = str(exc)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Rail Corridor Risk Scanner", layout="wide")
st.title("Rail Corridor Risk Scanner")
st.caption("Vegetation encroachment along rail corridors via Sentinel-2 NDVI")

if _gee_error:
    st.error(f"Google Earth Engine init failed: {_gee_error}")
    st.stop()

# ── Session state ────────────────────────────────────────────────────────────
if "bbox" not in st.session_state:
    st.session_state.bbox = None
if "results" not in st.session_state:
    st.session_state.results = None
if "naip_path" not in st.session_state:
    st.session_state.naip_path = None


# ── Helpers ──────────────────────────────────────────────────────────────────
@st.cache_data
def run_pipeline(bbox: tuple, end_date: date) -> tuple:
    rail_gdf = fetch_rail(bbox)
    crossings_gdf = fetch_crossings(bbox)
    roads_gdf = fetch_roads(bbox)
    segs = segment_centerlines(rail_gdf)
    inner_gdf, reference_gdf = ring_buffers(segs, inner_m=8, outer_m=40)
    ndvi_path = fetch_ndvi(bbox, end_date=end_date)
    scored = score_segments_relative(inner_gdf, reference_gdf, ndvi_path, medium_threshold=1.15, high_threshold=1.4)
    flagged = flag_crossings(crossings_gdf, scored)
    sightlines = build_sightline_polygons(crossings_gdf, roads_gdf, depth_m=50, width_m=15)
    scored_sightlines = score_sightlines(sightlines, ndvi_path, medium_threshold=0.3, high_threshold=0.5)
    return rail_gdf, scored, flagged, scored_sightlines


@st.cache_data
def run_naip(bbox: tuple) -> tuple[str | None, str | None]:
    """Returns (naip_path_str, error_message). Both are None-safe."""
    try:
        path = fetch_naip_rgb(bbox)
        return str(path) if path else None, None
    except RuntimeError as exc:
        return None, str(exc)


def _to_gpkg_bytes(
    rail_gdf: gpd.GeoDataFrame,
    scored: gpd.GeoDataFrame,
    flagged: gpd.GeoDataFrame,
    sightlines: gpd.GeoDataFrame,
) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as f:
        path = Path(f.name)
    rail_gdf.reset_index(drop=True)[["geometry"]].to_file(
        path, layer="rail_centerlines", driver="GPKG"
    )
    keep = [c for c in ["geometry", "segment_id", "mean_ndvi", "risk"] if c in scored.columns]
    scored[keep].to_file(path, layer="corridor_segments", driver="GPKG", mode="a")
    if not flagged.empty:
        flagged.reset_index(drop=True)[["geometry", "risk"]].to_file(
            path, layer="crossings", driver="GPKG", mode="a"
        )
    if not sightlines.empty:
        keep_sl = [c for c in ["geometry", "bearing", "mean_ndvi", "risk"] if c in sightlines.columns]
        sightlines[keep_sl].to_file(path, layer="sightline_zones", driver="GPKG", mode="a")
    data = path.read_bytes()
    path.unlink()
    return data


# ── Step 1: bbox picker ──────────────────────────────────────────────────────
col_hdr, col_reset = st.columns([6, 1])
col_hdr.subheader("1. Draw a bounding box")
if col_reset.button("Reset", width="stretch"):
    st.session_state.bbox = None
    st.session_state.results = None
    st.session_state.naip_path = None

m_pick = folium.Map(location=[38.585, -90.40], zoom_start=12, tiles="CartoDB positron")
Draw(
    export=False,
    draw_options={
        "polyline": False,
        "polygon": False,
        "circle": False,
        "marker": False,
        "circlemarker": False,
        "rectangle": {},
    },
    edit_options={"edit": False, "remove": False},
).add_to(m_pick)

pick_result = st_folium(m_pick, height=400, width="stretch", key="picker")

drawing = pick_result.get("last_active_drawing")
if drawing and drawing.get("geometry", {}).get("type") == "Polygon":
    coords = drawing["geometry"]["coordinates"][0]
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    new_bbox = (min(lons), min(lats), max(lons), max(lats))
    if new_bbox != st.session_state.bbox:
        st.session_state.bbox = new_bbox
        st.session_state.results = None

bbox = st.session_state.bbox
if bbox:
    st.caption(
        f"Selected: ({bbox[0]:.4f}, {bbox[1]:.4f}) → ({bbox[2]:.4f}, {bbox[3]:.4f})"
    )
    if max(bbox[2] - bbox[0], bbox[3] - bbox[1]) > 0.2:
        st.warning("Large area selected — GEE fetch may take several minutes.")

# ── Step 2: execute ──────────────────────────────────────────────────────────
if bbox:
    st.subheader("2. Run analysis")
    col_date, col_naip, col_btn = st.columns([3, 2, 1])
    selected_date = col_date.date_input(
        "Imagery end date",
        value=date.today(),
        help="Pulls the 30-day Sentinel-2 composite ending on this date.",
    )
    col_naip.write("")  # vertical alignment nudge
    fetch_naip = col_naip.checkbox("Include NAIP aerial", value=False)
    col_btn.write("")  # vertical alignment nudge
    if col_btn.button("Execute", type="primary", use_container_width=True):
        with st.spinner("Fetching OSM data, pulling Sentinel-2 imagery, and scoring…"):
            st.session_state.results = run_pipeline(bbox, selected_date)
            st.session_state.naip_path = None
        if fetch_naip:
            with st.spinner("Fetching NAIP aerial imagery…"):
                naip_path_str, naip_err = run_naip(bbox)
                st.session_state.naip_path = Path(naip_path_str) if naip_path_str else None
            if naip_err:
                st.warning(f"NAIP imagery unavailable: {naip_err}")

# ── Step 3: results ──────────────────────────────────────────────────────────
if st.session_state.results:
    rail_gdf, scored, flagged, sightlines = st.session_state.results

    st.subheader("3. Results")
    col_map, col_stats = st.columns([3, 1])

    with col_stats:
        st.markdown("**Segments by risk**")

        if not scored.empty:
            tbl = scored.groupby("risk").size().reset_index(name="count")
            st.dataframe(tbl, hide_index=True, width="stretch")
        else:
            st.write("No segments found.")

        st.markdown("**Sightlines by risk**")
        if not sightlines.empty:
            tbl_sl = sightlines.groupby("risk").size().reset_index(name="count")
            st.dataframe(tbl_sl, hide_index=True, width="stretch")
        else:
            st.write("No sightlines found.")

        st.markdown("**Export**")
        gpkg_bytes = _to_gpkg_bytes(rail_gdf, scored, flagged, sightlines)
        st.download_button(
            "Download GeoPackage",
            data=gpkg_bytes,
            file_name="rail_risk.gpkg",
            mime="application/geopackage+sqlite3",
        )

    with col_map:
        risk_map = build_risk_map(rail_gdf, scored, flagged, sightlines, naip_path=st.session_state.naip_path)
        st_folium(risk_map, height=500, width="stretch", key="result_map", returned_objects=[])
