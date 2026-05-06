"""Tests for src.corridor.

Synthetic test data — no OSM API calls — keeps tests fast and offline.
"""

import math

import geopandas as gpd
from shapely.geometry import LineString, Point

from src.corridor import build_sightline_polygons, buffer_corridor, ring_buffers, segment_centerlines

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


# ── ring_buffers ─────────────────────────────────────────────────────────────

def test_ring_buffers_returns_4326():
    segs = segment_centerlines(_utm_line(500.0), segment_m=100.0)
    inner, reference = ring_buffers(segs, inner_m=8, outer_m=40)
    assert inner.crs.to_epsg() == 4326
    assert reference.crs.to_epsg() == 4326


def test_ring_buffers_same_row_count_as_segments():
    segs = segment_centerlines(_utm_line(500.0), segment_m=100.0)
    inner, reference = ring_buffers(segs, inner_m=8, outer_m=40)
    assert len(inner) == len(segs)
    assert len(reference) == len(segs)


def test_ring_buffers_are_polygons():
    segs = segment_centerlines(_utm_line(500.0), segment_m=100.0)
    inner, reference = ring_buffers(segs, inner_m=8, outer_m=40)
    assert inner.geometry.type.isin(["Polygon", "MultiPolygon"]).all()
    assert reference.geometry.type.isin(["Polygon", "MultiPolygon"]).all()


def test_ring_buffers_reference_larger_than_inner():
    segs = segment_centerlines(_utm_line(500.0), segment_m=100.0)
    inner, reference = ring_buffers(segs, inner_m=8, outer_m=40)
    inner_area = inner.to_crs(UTM15N).geometry.area
    ref_area = reference.to_crs(UTM15N).geometry.area
    assert (ref_area > inner_area).all()


def test_ring_buffers_empty_input():
    segs = segment_centerlines(_utm_line(100.0), segment_m=100.0)
    empty = segs.iloc[0:0]
    inner, reference = ring_buffers(empty)
    assert inner.empty
    assert reference.empty


# ── build_sightline_polygons ─────────────────────────────────────────────────

def _crossing_and_road():
    """Synthetic crossing point with an E-W road passing through it (EPSG:4326)."""
    crossing = gpd.GeoDataFrame(
        {"geometry": [Point(-90.40, 38.585)]},
        crs="EPSG:4326",
    )
    road = gpd.GeoDataFrame(
        {"highway": ["primary"],
         "geometry": [LineString([(-90.42, 38.585), (-90.38, 38.585)])]},
        crs="EPSG:4326",
    )
    return crossing, road


def test_sightlines_two_per_road():
    crossings, roads = _crossing_and_road()
    result = build_sightline_polygons(crossings, roads)
    assert len(result) == 2


def test_sightlines_bearings_are_opposite():
    crossings, roads = _crossing_and_road()
    result = build_sightline_polygons(crossings, roads)
    b0, b1 = sorted(result["bearing"])
    assert math.isclose(b1 - b0, 180.0, abs_tol=5.0)


def test_sightlines_returns_4326_polygons():
    crossings, roads = _crossing_and_road()
    result = build_sightline_polygons(crossings, roads)
    assert result.crs.to_epsg() == 4326
    assert result.geometry.type.isin(["Polygon", "MultiPolygon"]).all()


def test_sightlines_crossing_idx_present():
    crossings, roads = _crossing_and_road()
    result = build_sightline_polygons(crossings, roads)
    assert "crossing_idx" in result.columns


def test_sightlines_empty_crossings():
    _, roads = _crossing_and_road()
    empty = gpd.GeoDataFrame({"geometry": []}, crs="EPSG:4326")
    result = build_sightline_polygons(empty, roads)
    assert result.empty


def test_sightlines_no_nearby_road_returns_empty():
    crossings, _ = _crossing_and_road()
    far_road = gpd.GeoDataFrame(
        {"highway": ["primary"],
         "geometry": [LineString([(-91.0, 39.0), (-91.0, 39.1)])]},
        crs="EPSG:4326",
    )
    result = build_sightline_polygons(crossings, far_road)
    assert result.empty
