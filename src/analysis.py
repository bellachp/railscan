"""Zonal NDVI stats and risk scoring."""

from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterstats import zonal_stats


def zonal_ndvi(
    buffered_segments: gpd.GeoDataFrame, ndvi_path: Path | str
) -> gpd.GeoDataFrame:
    """Add a `mean_ndvi` column to buffered corridor segments.

    `buffered_segments` must be polygons in EPSG:4326 (use `corridor.buffer_corridor`
    on segmented centerlines first). The NDVI raster from `imagery.fetch_ndvi` is
    also EPSG:4326, so no reprojection is needed.

    Segments with no raster overlap (off-raster, fully cloud-masked) get NaN —
    `score_segments` maps those to `risk='unknown'`.
    """
    if buffered_segments.empty:
        out = buffered_segments.copy()
        out["mean_ndvi"] = []
        return out

    stats = zonal_stats(
        buffered_segments,
        str(ndvi_path),
        stats=["mean", "count"],
        all_touched=True,
    )
    out = buffered_segments.copy()
    out["mean_ndvi"] = [
        s["mean"] if s["count"] else float("nan") for s in stats
    ]
    return out


def score_segments(
    segments_gdf: gpd.GeoDataFrame, threshold: float = 0.6
) -> gpd.GeoDataFrame:
    """Add a `risk` column ('low' | 'high' | 'unknown') based on `mean_ndvi`.

    NaN `mean_ndvi` (no raster coverage) → 'unknown'. Otherwise, `>= threshold`
    is 'high' (vegetation encroachment), below is 'low'.
    """
    out = segments_gdf.copy()

    def classify(v: float | None) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "unknown"
        return "high" if v >= threshold else "low"

    out["risk"] = out["mean_ndvi"].apply(classify)
    return out


_RISK_RANK = {"high": 2, "low": 1, "unknown": 0}


def flag_crossings(
    crossings_gdf: gpd.GeoDataFrame,
    segments_gdf: gpd.GeoDataFrame,
    distance_m: float = 100.0,
) -> gpd.GeoDataFrame:
    """For each crossing, set `risk` to the max risk of segments within `distance_m`.

    `segments_gdf` must have a `risk` column (run `score_segments` first).
    Crossings with no segments in range are marked 'unknown'. Both inputs are
    EPSG:4326; result is EPSG:4326.
    """
    out = crossings_gdf.copy()
    if crossings_gdf.empty or segments_gdf.empty:
        out["risk"] = ["unknown"] * len(out)
        return out

    metric_crs = crossings_gdf.estimate_utm_crs()
    crossings_buf = crossings_gdf.to_crs(metric_crs).copy()
    crossings_buf["geometry"] = crossings_buf.buffer(distance_m)
    segments_m = segments_gdf.to_crs(metric_crs)[["geometry", "risk"]]

    joined = gpd.sjoin(
        crossings_buf,
        segments_m,
        how="left",
        predicate="intersects",
    )
    joined["_rank"] = joined["risk"].map(_RISK_RANK).fillna(-1)
    picked = joined.sort_values("_rank", ascending=False)
    picked = picked[~picked.index.duplicated(keep="first")]
    out["risk"] = picked["risk"].reindex(out.index).fillna("unknown").values
    return out
