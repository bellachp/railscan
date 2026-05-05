"""Folium map building for risk visualization."""

import folium
import geopandas as gpd

_RISK_FILL = {"high": "#d62728", "low": "#ffd700", "unknown": "#aaaaaa"}
_RAIL_COLOR = "#6b8e6b"
_CROSSING_BORDER = "#1f77b4"


def build_risk_map(
    rail_gdf: gpd.GeoDataFrame,
    scored_segments: gpd.GeoDataFrame,
    flagged_crossings: gpd.GeoDataFrame,
) -> folium.Map:
    """Folium map with corridor segments and crossings colored by risk."""
    ref = scored_segments if not scored_segments.empty else rail_gdf
    if ref.empty:
        center, zoom = [38.585, -90.40], 12
    else:
        b = ref.total_bounds  # (minx, miny, maxx, maxy)
        center, zoom = [(b[1] + b[3]) / 2, (b[0] + b[2]) / 2], 13

    m = folium.Map(location=center, zoom_start=zoom, tiles="CartoDB positron")

    if not scored_segments.empty:
        folium.GeoJson(
            scored_segments[["geometry", "risk"]],
            style_function=lambda f: {
                "fillColor": _RISK_FILL.get(f["properties"]["risk"], "#aaaaaa"),
                "color": _RISK_FILL.get(f["properties"]["risk"], "#aaaaaa"),
                "weight": 0.5,
                "fillOpacity": 0.5,
            },
        ).add_to(m)

    if not rail_gdf.empty:
        folium.GeoJson(
            rail_gdf.reset_index(drop=True)[["geometry"]],
            style_function=lambda _: {
                "color": _RAIL_COLOR,
                "weight": 2,
                "opacity": 0.8,
            },
        ).add_to(m)

    if not flagged_crossings.empty:
        for _, row in flagged_crossings.iterrows():
            risk = row.get("risk", "unknown")
            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x],
                radius=7,
                color=_CROSSING_BORDER,
                fill=True,
                fill_color=_RISK_FILL.get(risk, "#aaaaaa"),
                fill_opacity=0.9,
                tooltip=f"Crossing — risk: {risk}",
            ).add_to(m)

    legend_html = """
    <div style="position:fixed;bottom:30px;left:30px;z-index:1000;background:white;
                padding:10px 14px;border-radius:6px;font-size:13px;
                box-shadow:2px 2px 6px rgba(0,0,0,.3);">
      <b>Vegetation Risk</b><br>
      <span style="background:#d62728;width:12px;height:12px;display:inline-block;margin-right:6px;border-radius:2px;"></span>High<br>
      <span style="background:#ffd700;width:12px;height:12px;display:inline-block;margin-right:6px;border-radius:2px;"></span>Low<br>
      <span style="background:#aaaaaa;width:12px;height:12px;display:inline-block;margin-right:6px;border-radius:2px;"></span>Unknown
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    return m
