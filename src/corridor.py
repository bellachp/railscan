"""Rail corridor buffering and segmentation."""

import numpy as np
import geopandas as gpd
from shapely.geometry import Polygon
from shapely.ops import nearest_points, substring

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


def _sightline_rect(
    px: float, py: float, bearing_deg: float, depth_m: float, width_m: float
) -> Polygon:
    """Rectangle of depth_m × width_m extending from (px, py) along bearing_deg."""
    b = np.radians(bearing_deg)
    fwd = np.array([np.sin(b), np.cos(b)])    # unit vector along bearing
    rgt = np.array([np.cos(b), -np.sin(b)])   # unit vector 90° clockwise
    p = np.array([px, py])
    corners = [
        tuple(p - rgt * width_m / 2),
        tuple(p + rgt * width_m / 2),
        tuple(p + fwd * depth_m + rgt * width_m / 2),
        tuple(p + fwd * depth_m - rgt * width_m / 2),
    ]
    return Polygon(corners)


def build_sightline_polygons(
    crossings_gdf: gpd.GeoDataFrame,
    roads_gdf: gpd.GeoDataFrame,
    depth_m: float = 50.0,
    width_m: float = 15.0,
) -> gpd.GeoDataFrame:
    """Build rectangular sightline approach zones at level crossings.

    For each crossing, finds road ways within 10 m, computes the road bearing
    at the nearest point, and constructs two rectangles (one per approach
    direction) of depth_m × width_m.

    Returns a GeoDataFrame with columns: crossing_idx, bearing, geometry
    (EPSG:4326). Crossings with no nearby road produce no rows — the caller
    should render those as fallback circle markers.
    """
    _empty = gpd.GeoDataFrame(
        {"crossing_idx": [], "bearing": [], "geometry": []}, crs="EPSG:4326"
    )
    if crossings_gdf.empty or roads_gdf.empty:
        return _empty

    metric_crs = crossings_gdf.estimate_utm_crs()
    crossings_m = crossings_gdf.to_crs(metric_crs)
    roads_m = (
        roads_gdf.to_crs(metric_crs)
        .explode(index_parts=False)
        .reset_index(drop=True)
    )

    rows = []
    for cx_idx, cx_row in crossings_m.iterrows():
        cx_pt = cx_row.geometry
        nearby = roads_m[roads_m.intersects(cx_pt.buffer(10.0))]
        if nearby.empty:
            continue

        for _, road_row in nearby.iterrows():
            road_line = road_row.geometry
            if road_line.length < 4.0:
                continue

            _, near_pt = nearest_points(cx_pt, road_line)
            d = road_line.project(near_pt)
            p0 = road_line.interpolate(max(0.0, d - 2.0))
            p1 = road_line.interpolate(min(road_line.length, d + 2.0))
            dx, dy = p1.x - p0.x, p1.y - p0.y
            if dx == 0.0 and dy == 0.0:
                continue

            bearing = float(np.degrees(np.arctan2(dx, dy)) % 360)
            for approach in [bearing, (bearing + 180.0) % 360.0]:
                rows.append({
                    "crossing_idx": cx_idx,
                    "bearing": approach,
                    "geometry": _sightline_rect(cx_pt.x, cx_pt.y, approach, depth_m, width_m),
                })

    if not rows:
        return _empty

    return gpd.GeoDataFrame(rows, crs=metric_crs).to_crs("EPSG:4326")
