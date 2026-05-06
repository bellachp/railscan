"""Tests for src.analysis.

Synthetic NDVI raster + small geodataframes — no GEE/OSM calls.
"""

import numpy as np
import pytest
import rasterio
import geopandas as gpd
from rasterio.transform import from_bounds
from shapely.geometry import LineString, Point, Polygon

from src.analysis import flag_crossings, score_segments, score_segments_relative, score_sightlines, zonal_ndvi
from src.corridor import buffer_corridor, ring_buffers, segment_centerlines

# Small lat/lon area near Kirkwood, MO so estimate_utm_crs lands on UTM 15N.
LON0, LAT0 = -90.40, 38.58


def _make_ndvi_raster(tmp_path, top_value=0.8, bottom_value=0.2):
    """10x10 raster, EPSG:4326, top half `top_value`, bottom half `bottom_value`.

    Covers a ~0.001° x 0.001° patch (~110m x 87m) near Kirkwood.
    """
    arr = np.full((10, 10), bottom_value, dtype=np.float32)
    arr[:5, :] = top_value  # rows 0-4 are the *top* in image space → max latitude

    minx, miny = LON0, LAT0
    maxx, maxy = LON0 + 0.001, LAT0 + 0.001
    transform = from_bounds(minx, miny, maxx, maxy, 10, 10)

    path = tmp_path / "ndvi.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(arr, 1)
    return path


def test_zonal_ndvi_high_and_low(tmp_path):
    path = _make_ndvi_raster(tmp_path)

    # top-half polygon (high NDVI) and bottom-half polygon (low NDVI)
    high = Polygon(
        [
            (LON0 + 0.0002, LAT0 + 0.0006),
            (LON0 + 0.0008, LAT0 + 0.0006),
            (LON0 + 0.0008, LAT0 + 0.0009),
            (LON0 + 0.0002, LAT0 + 0.0009),
        ]
    )
    low = Polygon(
        [
            (LON0 + 0.0002, LAT0 + 0.0001),
            (LON0 + 0.0008, LAT0 + 0.0001),
            (LON0 + 0.0008, LAT0 + 0.0004),
            (LON0 + 0.0002, LAT0 + 0.0004),
        ]
    )
    segs = gpd.GeoDataFrame(
        {"segment_id": [0, 1], "geometry": [high, low]}, crs="EPSG:4326"
    )

    result = zonal_ndvi(segs, path)
    assert result.loc[0, "mean_ndvi"] == pytest.approx(0.8, abs=1e-5)
    assert result.loc[1, "mean_ndvi"] == pytest.approx(0.2, abs=1e-5)


def test_zonal_ndvi_off_raster_is_nan(tmp_path):
    path = _make_ndvi_raster(tmp_path)
    far = Polygon(
        [
            (LON0 + 1.0, LAT0 + 1.0),
            (LON0 + 1.001, LAT0 + 1.0),
            (LON0 + 1.001, LAT0 + 1.001),
            (LON0 + 1.0, LAT0 + 1.001),
        ]
    )
    segs = gpd.GeoDataFrame(
        {"segment_id": [0], "geometry": [far]}, crs="EPSG:4326"
    )
    result = zonal_ndvi(segs, path)
    assert np.isnan(result.loc[0, "mean_ndvi"])


def test_score_segments_classifies_correctly():
    segs = gpd.GeoDataFrame(
        {
            "mean_ndvi": [0.8, 0.2, np.nan, 0.6],
            "geometry": [Point(LON0, LAT0)] * 4,
        },
        crs="EPSG:4326",
    )
    out = score_segments(segs, threshold=0.6)
    assert list(out["risk"]) == ["high", "low", "unknown", "high"]


def test_flag_crossings_picks_max_risk_in_range():
    # Two segments straddling a crossing point: one high, one low.
    # Crossing should inherit 'high'.
    line_high = LineString(
        [(LON0, LAT0), (LON0 + 0.0005, LAT0)]
    )  # ~44m east at lat 38.58
    line_low = LineString([(LON0 + 0.0005, LAT0), (LON0 + 0.001, LAT0)])
    segs = gpd.GeoDataFrame(
        {"risk": ["high", "low"], "geometry": [line_high, line_low]},
        crs="EPSG:4326",
    )

    crossing = gpd.GeoDataFrame(
        {"id": [0], "geometry": [Point(LON0 + 0.00025, LAT0 + 0.0001)]},
        crs="EPSG:4326",
    )
    out = flag_crossings(crossing, segs, distance_m=100.0)
    assert out.loc[0, "risk"] == "high"


def test_flag_crossings_handles_multiindex_crossings():
    """Real osmnx output has a (element_type, osmid) MultiIndex — make sure we
    don't collapse crossings on the first level."""
    line_high = LineString([(LON0, LAT0), (LON0 + 0.0005, LAT0)])
    segs = gpd.GeoDataFrame({"risk": ["high"], "geometry": [line_high]}, crs="EPSG:4326")

    crossings = gpd.GeoDataFrame(
        {
            "id": [0, 1],
            "geometry": [
                Point(LON0 + 0.00025, LAT0 + 0.0001),  # near segment → high
                Point(LON0 + 0.02, LAT0),  # far → unknown
            ],
        },
        crs="EPSG:4326",
        index=gpd.pd.MultiIndex.from_tuples(
            [("node", 1001), ("node", 1002)], names=["element_type", "osmid"]
        ),
    )
    out = flag_crossings(crossings, segs, distance_m=100.0)
    assert list(out["risk"]) == ["high", "unknown"]


def test_flag_crossings_unknown_when_no_segment_in_range():
    line = LineString([(LON0, LAT0), (LON0 + 0.0005, LAT0)])
    segs = gpd.GeoDataFrame({"risk": ["high"], "geometry": [line]}, crs="EPSG:4326")
    # crossing ~1km away
    crossing = gpd.GeoDataFrame(
        {"id": [0], "geometry": [Point(LON0 + 0.02, LAT0)]}, crs="EPSG:4326"
    )
    out = flag_crossings(crossing, segs, distance_m=100.0)
    assert out.loc[0, "risk"] == "unknown"


def test_score_segments_relative_high_when_inner_exceeds_reference(tmp_path):
    """Inner NDVI >> reference NDVI → ratio well above 1.4 → high risk."""
    path = _make_ndvi_raster(tmp_path, top_value=0.8, bottom_value=0.2)

    # Inner ring covers the top (high-NDVI) half; reference covers the bottom (low-NDVI) half.
    inner = gpd.GeoDataFrame(
        {"segment_id": [0], "geometry": [
            Polygon([(LON0 + 0.0002, LAT0 + 0.0006), (LON0 + 0.0008, LAT0 + 0.0006),
                     (LON0 + 0.0008, LAT0 + 0.0009), (LON0 + 0.0002, LAT0 + 0.0009)])
        ]},
        crs="EPSG:4326",
    )
    reference = gpd.GeoDataFrame(
        {"segment_id": [0], "geometry": [
            Polygon([(LON0 + 0.0002, LAT0 + 0.0001), (LON0 + 0.0008, LAT0 + 0.0001),
                     (LON0 + 0.0008, LAT0 + 0.0004), (LON0 + 0.0002, LAT0 + 0.0004)])
        ]},
        crs="EPSG:4326",
    )
    result = score_segments_relative(inner, reference, path, medium_threshold=1.15, high_threshold=1.4)
    assert result.loc[0, "risk"] == "high"
    assert result.loc[0, "ratio"] == pytest.approx(0.8 / 0.2, abs=0.05)


def test_score_segments_relative_low_when_inner_below_reference(tmp_path):
    """Inner NDVI << reference NDVI → ratio well below 1.15 → low risk."""
    path = _make_ndvi_raster(tmp_path, top_value=0.8, bottom_value=0.2)

    inner = gpd.GeoDataFrame(
        {"segment_id": [0], "geometry": [
            Polygon([(LON0 + 0.0002, LAT0 + 0.0001), (LON0 + 0.0008, LAT0 + 0.0001),
                     (LON0 + 0.0008, LAT0 + 0.0004), (LON0 + 0.0002, LAT0 + 0.0004)])
        ]},
        crs="EPSG:4326",
    )
    reference = gpd.GeoDataFrame(
        {"segment_id": [0], "geometry": [
            Polygon([(LON0 + 0.0002, LAT0 + 0.0006), (LON0 + 0.0008, LAT0 + 0.0006),
                     (LON0 + 0.0008, LAT0 + 0.0009), (LON0 + 0.0002, LAT0 + 0.0009)])
        ]},
        crs="EPSG:4326",
    )
    result = score_segments_relative(inner, reference, path, medium_threshold=1.15, high_threshold=1.4)
    assert result.loc[0, "risk"] == "low"


def test_score_sightlines_high_risk(tmp_path):
    """Polygon over high-NDVI area → high risk."""
    path = _make_ndvi_raster(tmp_path, top_value=0.8, bottom_value=0.2)
    poly = Polygon([
        (LON0 + 0.0002, LAT0 + 0.0006), (LON0 + 0.0008, LAT0 + 0.0006),
        (LON0 + 0.0008, LAT0 + 0.0009), (LON0 + 0.0002, LAT0 + 0.0009),
    ])
    gdf = gpd.GeoDataFrame({"geometry": [poly]}, crs="EPSG:4326")
    result = score_sightlines(gdf, path, medium_threshold=0.3, high_threshold=0.5)
    assert result.iloc[0]["risk"] == "high"


def test_score_sightlines_low_risk(tmp_path):
    """Polygon over low-NDVI area (0.2) → low risk (below medium_threshold=0.3)."""
    path = _make_ndvi_raster(tmp_path, top_value=0.8, bottom_value=0.2)
    poly = Polygon([
        (LON0 + 0.0002, LAT0 + 0.0001), (LON0 + 0.0008, LAT0 + 0.0001),
        (LON0 + 0.0008, LAT0 + 0.0004), (LON0 + 0.0002, LAT0 + 0.0004),
    ])
    gdf = gpd.GeoDataFrame({"geometry": [poly]}, crs="EPSG:4326")
    result = score_sightlines(gdf, path, medium_threshold=0.3, high_threshold=0.5)
    assert result.iloc[0]["risk"] == "low"


def test_score_sightlines_empty():
    gdf = gpd.GeoDataFrame({"geometry": []}, crs="EPSG:4326")
    result = score_sightlines(gdf, "/nonexistent.tif")
    assert result.empty
    assert "risk" in result.columns


def test_pipeline_end_to_end(tmp_path):
    """zonal_ndvi → score_segments → flag_crossings on one buffered segment."""
    path = _make_ndvi_raster(tmp_path)
    # A line in the top (high-NDVI) half of the raster.
    line = gpd.GeoDataFrame(
        {
            "segment_id": [0],
            "geometry": [
                LineString(
                    [(LON0 + 0.0002, LAT0 + 0.00075), (LON0 + 0.0008, LAT0 + 0.00075)]
                )
            ],
        },
        crs="EPSG:4326",
    )
    buffered = buffer_corridor(line, meters=10.0)

    scored = score_segments(zonal_ndvi(buffered, path))
    assert scored.loc[0, "risk"] == "high"

    crossing = gpd.GeoDataFrame(
        {"id": [0], "geometry": [Point(LON0 + 0.0005, LAT0 + 0.00075)]},
        crs="EPSG:4326",
    )
    flagged = flag_crossings(crossing, scored, distance_m=100.0)
    assert flagged.loc[0, "risk"] == "high"
