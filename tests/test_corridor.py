"""Tests for src.corridor.

Synthetic test data — no OSM API calls — keeps tests fast and offline.
"""

import math

import geopandas as gpd
from shapely.geometry import LineString

from src.corridor import buffer_corridor, segment_centerlines

UTM15N = "EPSG:32615"  # UTM zone 15N covers eastern MO incl. STL


def _utm_line(length_m: float = 1000.0) -> gpd.GeoDataFrame:
    """An exact-length horizontal line in UTM 15N with a couple of fake tags."""
    line = LineString([(700000.0, 4270000.0), (700000.0 + length_m, 4270000.0)])
    return gpd.GeoDataFrame(
        {"name": ["test_line"], "operator": ["UP"], "geometry": [line]},
        crs=UTM15N,
    )


def test_segment_length_conservation():
    gdf = _utm_line(1000.0)
    segments = segment_centerlines(gdf, segment_m=100.0)

    metric = segments.to_crs(UTM15N)
    total = metric.geometry.length.sum()
    assert math.isclose(total, 1000.0, rel_tol=0.01)


def test_segment_count_reasonable():
    gdf = _utm_line(1000.0)
    segments = segment_centerlines(gdf, segment_m=100.0)
    assert len(segments) == 10


def test_segment_attributes_preserved():
    gdf = _utm_line(1000.0)
    segments = segment_centerlines(gdf, segment_m=100.0)

    assert (segments["name"] == "test_line").all()
    assert (segments["operator"] == "UP").all()
    assert "segment_id" in segments.columns
    assert segments["segment_id"].is_unique


def test_segment_filters_sub_meter_remnants():
    """Float-boundary artifacts (sub-1m end remnants) are dropped, not kept."""
    gdf = _utm_line(100.01)  # 100.01m line — should give 1 segment, not 2
    segments = segment_centerlines(gdf, segment_m=100.0)
    assert len(segments) == 1


def test_buffer_returns_polygons_in_4326():
    gdf = _utm_line(1000.0)
    buffered = buffer_corridor(gdf, meters=15.0)

    assert buffered.crs.to_epsg() == 4326
    assert buffered.geometry.type.isin(["Polygon", "MultiPolygon"]).all()
    assert (buffered.to_crs(UTM15N).geometry.area > 0).all()
