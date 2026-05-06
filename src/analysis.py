"""Zonal NDVI stats and risk scoring."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask as rio_mask
from shapely.geometry import mapping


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

    with rasterio.open(str(ndvi_path)) as src:
        segs = (
            buffered_segments.to_crs(src.crs)
            if buffered_segments.crs != src.crs
            else buffered_segments
        )
        nodata = src.nodata
        means = []
        for geom in segs.geometry:
            try:
                arr, _ = rio_mask(src, [mapping(geom)], crop=True, all_touched=True)
                vals = arr[0].astype(np.float64)
                if nodata is not None:
                    vals = vals[vals != nodata]
                valid = vals[(vals >= -1.0) & (vals <= 1.0)]
                means.append(float(np.mean(valid)) if len(valid) > 0 else float("nan"))
            except Exception:
                means.append(float("nan"))

    out = buffered_segments.copy()
    out["mean_ndvi"] = means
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


_RISK_RANK = {"high": 3, "medium": 2, "low": 1, "unknown": 0}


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


def score_segments_relative(
    inner_gdf: gpd.GeoDataFrame,
    reference_gdf: gpd.GeoDataFrame,
    ndvi_path: Path | str,
    medium_threshold: float = 1.15,
    high_threshold: float = 1.4,
) -> gpd.GeoDataFrame:
    """Score segments by comparing inner-corridor NDVI to surrounding reference NDVI.

    Computes zonal mean NDVI for both the inner ring (0–inner_m) and the reference
    donut (inner_m–outer_m), then scores each segment on the ratio
    inner / reference:
      - ratio >= high_threshold   → 'high'   (significant encroachment)
      - ratio >= medium_threshold → 'medium' (moderate encroachment)
      - ratio <  medium_threshold → 'low'    (corridor clearer than surroundings)
      - NaN ratio (no coverage)  → 'unknown'

    Adds columns: `mean_ndvi` (inner), `reference_ndvi`, `ratio`, `risk`.
    Returns inner_gdf geometry (the encroachment zone polygons).
    """
    inner_scored = zonal_ndvi(inner_gdf, ndvi_path)
    ref_scored = zonal_ndvi(reference_gdf, ndvi_path)

    out = inner_scored.copy()
    inner_v = inner_scored["mean_ndvi"]
    ref_s = pd.Series(ref_scored["mean_ndvi"].values, index=inner_v.index)

    out["reference_ndvi"] = ref_s
    valid = inner_v.notna() & ref_s.notna() & (ref_s > 0)
    ratio = (inner_v / ref_s).where(valid)
    out["ratio"] = ratio

    out["risk"] = "unknown"
    out.loc[valid & (ratio < medium_threshold), "risk"] = "low"
    out.loc[valid & (ratio >= medium_threshold) & (ratio < high_threshold), "risk"] = "medium"
    out.loc[valid & (ratio >= high_threshold), "risk"] = "high"

    return out


def score_sightlines(
    sightlines_gdf: gpd.GeoDataFrame,
    ndvi_path: Path | str,
    medium_threshold: float = 0.3,
    high_threshold: float = 0.5,
) -> gpd.GeoDataFrame:
    """Score sightline polygons by absolute NDVI.

    Uses absolute NDVI (not ratio) — the question here is whether any meaningful
    vegetation exists in the approach zone, regardless of surrounding context.

      - mean_ndvi >= high_threshold   → 'high'
      - mean_ndvi >= medium_threshold → 'medium'
      - mean_ndvi <  medium_threshold → 'low'
      - NaN (no raster coverage)      → 'unknown'

    Adds columns: `mean_ndvi`, `risk`.
    """
    if sightlines_gdf.empty:
        out = sightlines_gdf.copy()
        out["mean_ndvi"] = pd.Series(dtype=float)
        out["risk"] = pd.Series(dtype=str)
        return out

    out = zonal_ndvi(sightlines_gdf, ndvi_path)
    ndvi = out["mean_ndvi"]
    valid = ndvi.notna()

    out["risk"] = "unknown"
    out.loc[valid & (ndvi < medium_threshold), "risk"] = "low"
    out.loc[valid & (ndvi >= medium_threshold) & (ndvi < high_threshold), "risk"] = "medium"
    out.loc[valid & (ndvi >= high_threshold), "risk"] = "high"

    return out
