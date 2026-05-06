"""Rail corridor buffering and segmentation."""

import geopandas as gpd
from shapely.ops import substring

BufPair = tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]


def buffer_corridor(gdf: gpd.GeoDataFrame, meters: float = 15.0) -> gpd.GeoDataFrame:
    """Buffer line geometries by `meters`. Returns polygons in EPSG:4326.

    CRS-agnostic on input — picks an appropriate UTM zone via `estimate_utm_crs`
    for accurate metric buffering, then reprojects back to 4326.
    """
    if gdf.empty:
        return gdf.copy()

    metric = gdf.to_crs(gdf.estimate_utm_crs())
    metric["geometry"] = metric.buffer(meters)
    return metric.to_crs("EPSG:4326")


def segment_centerlines(
    rail_gdf: gpd.GeoDataFrame, segment_m: float = 50.0
) -> gpd.GeoDataFrame:
    """Split rail centerlines into ~`segment_m`-metre chunks.

    Each segment inherits its parent way's tags and gets a sequential `segment_id`.
    Sub-1m remnants from float-boundary artifacts are dropped.
    Returns segments in EPSG:4326.
    """
    if rail_gdf.empty:
        out = rail_gdf.copy()
        out["segment_id"] = []
        return out

    metric_crs = rail_gdf.estimate_utm_crs()
    rail = rail_gdf.to_crs(metric_crs).explode(index_parts=False)

    rows = []
    for _, row in rail.iterrows():
        line = row.geometry
        d = 0.0
        while d < line.length:
            seg = substring(line, d, min(d + segment_m, line.length))
            new_row = row.copy()
            new_row.geometry = seg
            rows.append(new_row)
            d += segment_m

    out = gpd.GeoDataFrame(rows, crs=metric_crs).reset_index(drop=True)
    out = out[out.geometry.length >= 1.0].reset_index(drop=True)
    out["segment_id"] = range(len(out))
    return out.to_crs("EPSG:4326")


def ring_buffers(
    segments_gdf: gpd.GeoDataFrame,
    inner_m: float = 8.0,
    outer_m: float = 40.0,
) -> BufPair:
    """Build inner and reference ring buffer polygons for each segment.

    Returns (inner_gdf, reference_gdf), both in EPSG:4326:
    - inner_gdf:     0 – inner_m capsule around each segment centerline
    - reference_gdf: inner_m – outer_m donut (difference of outer and inner buffers)

    The donut captures background vegetation just outside the right-of-way,
    used as a reference signal for relative NDVI scoring.
    """
    if segments_gdf.empty:
        empty = segments_gdf.copy()
        return empty, empty

    metric_crs = segments_gdf.estimate_utm_crs()
    segs_m = segments_gdf.to_crs(metric_crs)

    inner = segs_m.copy()
    inner["geometry"] = segs_m.buffer(inner_m)

    outer_geom = segs_m.buffer(outer_m)
    reference = segs_m.copy()
    reference["geometry"] = outer_geom.difference(segs_m.buffer(inner_m))

    return inner.to_crs("EPSG:4326"), reference.to_crs("EPSG:4326")
