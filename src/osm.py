"""OSM data fetching: rail lines and level crossings."""

import geopandas as gpd
import osmnx as ox
from osmnx._errors import InsufficientResponseError

BBox = tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)


def _fetch(bbox: BBox, tags: dict) -> gpd.GeoDataFrame:
    try:
        return ox.features.features_from_bbox(bbox, tags=tags)
    except InsufficientResponseError:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")


def fetch_rail(bbox: BBox) -> gpd.GeoDataFrame:
    """Fetch railway=rail ways within bbox. Returns lines in EPSG:4326."""
    gdf = _fetch(bbox, tags={"railway": "rail"})
    if gdf.empty:
        return gdf
    return gdf[gdf.geometry.type.isin(["LineString", "MultiLineString"])]


def fetch_crossings(bbox: BBox) -> gpd.GeoDataFrame:
    """Fetch railway=level_crossing nodes within bbox. Returns points in EPSG:4326."""
    gdf = _fetch(bbox, tags={"railway": "level_crossing"})
    if gdf.empty:
        return gdf
    return gdf[gdf.geometry.type == "Point"]


def fetch_roads(bbox: BBox) -> gpd.GeoDataFrame:
    """Fetch highway ways within bbox. Returns lines in EPSG:4326."""
    gdf = _fetch(bbox, tags={"highway": True})
    if gdf.empty:
        return gdf
    return gdf[gdf.geometry.type.isin(["LineString", "MultiLineString"])]
