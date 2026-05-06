"""Folium map building for risk visualization."""

from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

_RISK_FILL = {"high": "#d62728", "medium": "#ffd700", "low": "#2ca02c", "unknown": "#aaaaaa"}
_RAIL_COLOR = "#6b8e6b"
_CROSSING_BORDER = "#1f77b4"

# OSM columns to surface in segment popups (plain names only; colon-names renamed below)
_SEG_OSM_PLAIN = ["name", "operator", "maxspeed", "gauge", "usage"]
_SEG_OSM_RENAMED = [
    ("railway:track_class", "track_class"),
]
_SEG_POPUP_ALIASES = {
    "segment_id": "Segment:",
    "risk": "Risk:",
    "ndvi": "Inner NDVI:",
    "ref_ndvi": "Ref NDVI:",
    "ndvi_ratio": "Ratio:",
    "name": "Name:",
    "operator": "Operator:",
    "maxspeed": "Max Speed:",
    "gauge": "Gauge (mm):",
    "usage": "Usage:",
    "track_class": "Track Class:",
}

# Crossing OSM columns → display names
_CROSSING_FIELDS = [
    ("crossing:barrier", "barrier"),
    ("crossing:light", "light"),
    ("crossing:bell", "bell"),
    ("crossing:activation", "activation"),
    ("ref:fra_crossing", "fra_ref"),
    ("operator", "operator"),
]

_CARDINALS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def _bearing_label(deg: float) -> str:
    return _CARDINALS[round(deg / 45) % 8]


def _prep_segments(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    d = gdf.copy()
    d["ndvi"] = d["mean_ndvi"].apply(lambda v: f"{v:.3f}" if pd.notna(v) else "—")
    if "reference_ndvi" in d.columns:
        d["ref_ndvi"] = d["reference_ndvi"].apply(lambda v: f"{v:.3f}" if pd.notna(v) else "—")
    if "ratio" in d.columns:
        d["ndvi_ratio"] = d["ratio"].apply(lambda v: f"{v:.2f}×" if pd.notna(v) else "—")
    for orig, new in _SEG_OSM_RENAMED:
        if orig in d.columns:
            d[new] = d[orig]
    keep = ["geometry", "segment_id", "risk", "ndvi"]
    keep += [f for f in ["ref_ndvi", "ndvi_ratio"] if f in d.columns]
    keep += [f for f in _SEG_OSM_PLAIN + [n for _, n in _SEG_OSM_RENAMED] if f in d.columns]
    d = d[keep]
    non_geo = [c for c in d.columns if c != "geometry"]
    d[non_geo] = d[non_geo].fillna("—")
    return d


def _prep_crossings(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    d = gdf.copy()
    for orig, new in _CROSSING_FIELDS:
        d[new] = d[orig] if orig in d.columns else "—"
    keep = ["geometry", "risk"] + [new for _, new in _CROSSING_FIELDS]
    d = d[[c for c in keep if c in d.columns]]
    non_geo = [c for c in d.columns if c != "geometry"]
    d[non_geo] = d[non_geo].fillna("—")
    return d


def _prep_sightlines(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    d = gdf.copy()
    d["ndvi"] = d["mean_ndvi"].apply(lambda v: f"{v:.3f}" if pd.notna(v) else "—")
    d["approach"] = d["bearing"].apply(_bearing_label)
    # crossing_idx is not JSON-serialisable (osmnx MultiIndex tuple) — drop for display
    keep = ["geometry", "risk", "ndvi", "approach"]
    d = d[[c for c in keep if c in d.columns]]
    non_geo = [c for c in d.columns if c != "geometry"]
    d[non_geo] = d[non_geo].fillna("—")
    return d


def _crossing_popup_html(row) -> str:
    labels = [("Risk", row.get("risk", "—"))] + [
        (new.replace("_", " ").title(), row.get(new, "—"))
        for _, new in _CROSSING_FIELDS
    ]
    rows_html = "".join(
        f"<tr><td style='padding:2px 8px 2px 0;color:#555'>{k}</td>"
        f"<td><b>{v}</b></td></tr>"
        for k, v in labels
        if v and v != "—"
    )
    return f"<table style='font-size:12px;white-space:nowrap'>{rows_html}</table>"


def build_risk_map(
    rail_gdf: gpd.GeoDataFrame,
    scored_segments: gpd.GeoDataFrame,
    flagged_crossings: gpd.GeoDataFrame,
    sightlines_gdf: gpd.GeoDataFrame | None = None,
    naip_path: Path | None = None,
) -> folium.Map:
    """Folium map with corridor segments, sightline zones, and crossing markers."""
    ref = scored_segments if not scored_segments.empty else rail_gdf
    if ref.empty:
        center, zoom = [38.585, -90.40], 12
    else:
        b = ref.total_bounds
        center, zoom = [(b[1] + b[3]) / 2, (b[0] + b[2]) / 2], 13

    m = folium.Map(location=center, zoom_start=zoom, tiles="CartoDB positron")

    # ── Corridor segment polygons ────────────────────────────────────────────
    if not scored_segments.empty:
        seg_disp = _prep_segments(scored_segments)
        popup_fields = [
            f for f in
            ["segment_id", "risk", "ndvi", "ref_ndvi", "ndvi_ratio"] + _SEG_OSM_PLAIN + [n for _, n in _SEG_OSM_RENAMED]
            if f in seg_disp.columns
        ]
        tt_fields = ["risk", "ndvi"]
        tt_aliases = ["Risk:", "Inner NDVI:"]
        if "ref_ndvi" in seg_disp.columns:
            tt_fields += ["ref_ndvi", "ndvi_ratio"]
            tt_aliases += ["Ref NDVI:", "Ratio:"]

        folium.GeoJson(
            seg_disp,
            style_function=lambda f: {
                "fillColor": _RISK_FILL.get(f["properties"]["risk"], "#aaaaaa"),
                "color": _RISK_FILL.get(f["properties"]["risk"], "#aaaaaa"),
                "weight": 0.5,
                "fillOpacity": 0.5,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=tt_fields,
                aliases=tt_aliases,
                sticky=False,
            ),
            popup=folium.GeoJsonPopup(
                fields=popup_fields,
                aliases=[_SEG_POPUP_ALIASES.get(f, f + ":") for f in popup_fields],
                max_width=300,
            ),
        ).add_to(m)

    # ── Rail centerlines ─────────────────────────────────────────────────────
    if not rail_gdf.empty:
        folium.GeoJson(
            rail_gdf.reset_index(drop=True)[["geometry"]],
            style_function=lambda _: {
                "color": _RAIL_COLOR,
                "weight": 2,
                "opacity": 0.8,
            },
        ).add_to(m)

    # ── Sightline zones ──────────────────────────────────────────────────────
    has_sightlines = sightlines_gdf is not None and not sightlines_gdf.empty
    matched_idxs: set = set()

    if has_sightlines:
        matched_idxs = set(sightlines_gdf["crossing_idx"])
        sl_disp = _prep_sightlines(sightlines_gdf)
        folium.GeoJson(
            sl_disp,
            style_function=lambda f: {
                "fillColor": _RISK_FILL.get(f["properties"]["risk"], "#aaaaaa"),
                "color": _CROSSING_BORDER,
                "weight": 1,
                "fillOpacity": 0.6,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["risk", "ndvi", "approach"],
                aliases=["Risk:", "NDVI:", "Approach:"],
                sticky=False,
            ),
            popup=folium.GeoJsonPopup(
                fields=["risk", "ndvi", "approach"],
                aliases=["Risk:", "NDVI:", "Approach:"],
                max_width=200,
            ),
        ).add_to(m)

    # ── Crossing markers (fallback for unmatched crossings) ──────────────────
    if not flagged_crossings.empty:
        fallback = (
            flagged_crossings[~flagged_crossings.index.isin(matched_idxs)]
            if matched_idxs else flagged_crossings
        )
        if not fallback.empty:
            cross_disp = _prep_crossings(fallback)
            for _, row in cross_disp.iterrows():
                risk = row.get("risk", "unknown")
                folium.CircleMarker(
                    location=[row.geometry.y, row.geometry.x],
                    radius=7,
                    color=_CROSSING_BORDER,
                    fill=True,
                    fill_color=_RISK_FILL.get(risk, "#aaaaaa"),
                    fill_opacity=0.9,
                    tooltip=f"Crossing — {risk} risk",
                    popup=folium.Popup(_crossing_popup_html(row), max_width=250),
                ).add_to(m)

    # ── NAIP aerial overlay ──────────────────────────────────────────────────
    if naip_path is not None:
        with rasterio.open(naip_path) as src:
            arr = src.read()  # (3, H, W) uint8
            b = src.bounds
        folium.raster_layers.ImageOverlay(
            image=np.moveaxis(arr, 0, -1),  # (H, W, 3) for folium
            bounds=[[b.bottom, b.left], [b.top, b.right]],
            name="NAIP Aerial",
            overlay=True,
            control=True,
            show=False,
            opacity=1.0,
        ).add_to(m)
        folium.LayerControl().add_to(m)

    # ── Legend ───────────────────────────────────────────────────────────────
    legend_html = """
    <div style="position:fixed;bottom:30px;left:30px;z-index:1000;background:white;
                padding:10px 14px;border-radius:6px;font-size:13px;
                box-shadow:2px 2px 6px rgba(0,0,0,.3);">
      <b>Vegetation Risk</b><br>
      <span style="background:#d62728;width:12px;height:12px;display:inline-block;margin-right:6px;border-radius:2px;"></span>High<br>
      <span style="background:#ffd700;width:12px;height:12px;display:inline-block;margin-right:6px;border-radius:2px;"></span>Medium<br>
      <span style="background:#2ca02c;width:12px;height:12px;display:inline-block;margin-right:6px;border-radius:2px;"></span>Low<br>
      <span style="background:#aaaaaa;width:12px;height:12px;display:inline-block;margin-right:6px;border-radius:2px;"></span>Unknown
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    return m
