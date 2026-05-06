"""GEE NDVI imagery fetching.

Caller must `ee.Initialize(project=...)` before calling `fetch_ndvi`.
"""

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import ee
import geemap

BBox = tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"

# SCL classes that should be masked: cloud shadow, mid/high cloud, cirrus, snow.
_SCL_MASK_CLASSES = [3, 8, 9, 10, 11]


def _cache_path(bbox: BBox, days_back: int, max_cloud: int, end_date: date) -> Path:
    payload = json.dumps(
        {"bbox": list(bbox), "days_back": days_back, "max_cloud": max_cloud, "end_date": end_date.isoformat()},
        sort_keys=True,
    )
    h = hashlib.sha256(payload.encode()).hexdigest()[:12]
    return CACHE_DIR / f"ndvi_{h}.tif"


def _mask_clouds(image: ee.Image) -> ee.Image:
    scl = image.select("SCL")
    mask = scl.remap(_SCL_MASK_CLASSES, [0] * len(_SCL_MASK_CLASSES), 1)
    return image.updateMask(mask)


def fetch_ndvi(
    bbox: BBox,
    days_back: int = 30,
    max_cloud: int = 20,
    end_date: date | None = None,
) -> Path:
    """Fetch a Sentinel-2 L2A median NDVI composite for `bbox`.

    Filters S2_SR_HARMONIZED scenes from `days_back` days before `end_date`
    (defaults to today) with at most `max_cloud` percent scene-level cloud cover,
    applies SCL pixel masking for cloud/shadow/cirrus/snow, computes
    NDVI = (B8 - B4) / (B8 + B4), and writes a 10m GeoTIFF clipped to bbox
    into `data/cache/`.

    Cached by hash of (bbox, days_back, max_cloud, end_date) — re-runs with
    same inputs return the cached path instantly.
    """
    effective_end = end_date or date.today()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _cache_path(bbox, days_back, max_cloud, effective_end)
    if out_path.exists():
        return out_path

    min_lon, min_lat, max_lon, max_lat = bbox
    region = ee.Geometry.BBox(min_lon, min_lat, max_lon, max_lat)

    start = (effective_end - timedelta(days=days_back)).isoformat()
    end = effective_end.isoformat()

    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
        .map(_mask_clouds)
    )

    n_scenes = collection.size().getInfo()
    if n_scenes == 0:
        raise ValueError(
            f"No Sentinel-2 scenes for bbox={bbox} in last {days_back} days "
            f"with CLOUDY_PIXEL_PERCENTAGE <= {max_cloud}."
        )

    composite = collection.median()
    ndvi = composite.normalizedDifference(["B8", "B4"]).rename("NDVI")

    geemap.ee_export_image(
        ndvi,
        filename=str(out_path),
        scale=10,
        region=region,
        crs="EPSG:4326",
    )
    return out_path
