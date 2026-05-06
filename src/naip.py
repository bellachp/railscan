"""NAIP high-res RGB imagery via Microsoft Planetary Computer STAC.

COG windowed reads — no full-file download. Mosaic handles bbox straddling
multiple NAIP tiles. Output is downsampled to ≤1000px on the long axis and
cached indefinitely (NAIP updates every few years).
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import planetary_computer
import pystac_client
import rasterio
import rasterio.merge
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject

BBox = tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
_MAX_PX = 1000  # max pixels on the longer axis after downsampling


def _cache_path(bbox: BBox) -> Path:
    h = hashlib.sha256(json.dumps(list(bbox)).encode()).hexdigest()[:12]
    return CACHE_DIR / f"naip_{h}.tif"


def fetch_naip_rgb(bbox: BBox) -> Path | None:
    """Fetch and cache a downsampled NAIP RGB GeoTIFF clipped to bbox.

    Returns None if no NAIP coverage exists for bbox (non-CONUS, etc.).
    Raises RuntimeError if Planetary Computer access fails (rate limit, network).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _cache_path(bbox)
    if out_path.exists():
        return out_path

    min_lon, min_lat, max_lon, max_lat = bbox

    # ── STAC discovery ───────────────────────────────────────────────────────
    try:
        catalog = pystac_client.Client.open(
            _STAC_URL,
            modifier=planetary_computer.sign_inplace,
        )
        search = catalog.search(
            collections=["naip"],
            bbox=list(bbox),
            sortby="-datetime",
            max_items=10,  # most bboxes span 1-4 tiles; cap as a safety measure
        )
        items = list(search.items())
    except Exception as exc:
        raise RuntimeError(
            f"Planetary Computer STAC query failed — check network or rate limits: {exc}"
        ) from exc

    if not items:
        return None

    # ── COG windowed read + mosaic ───────────────────────────────────────────
    try:
        datasets = [rasterio.open(item.assets["image"].href) for item in items]
        native_crs = datasets[0].crs

        # Bounds must be in the native CRS for rasterio.merge to clip correctly.
        t = Transformer.from_crs("EPSG:4326", native_crs, always_xy=True)
        native_bounds = t.transform_bounds(min_lon, min_lat, max_lon, max_lat)

        # Request data at the target display resolution so rasterio selects a
        # COG overview tier instead of reading native 1m data. For a 3.5km bbox
        # this drops the read from ~3500×2700 px to ~1000×750 px.
        native_extent = max(
            abs(native_bounds[2] - native_bounds[0]),
            abs(native_bounds[3] - native_bounds[1]),
        )
        target_res = native_extent / _MAX_PX

        mosaic, mosaic_transform = rasterio.merge.merge(
            datasets,
            bounds=native_bounds,
            indexes=[1, 2, 3],  # RGB only; band 4 is infrared
            res=target_res,
            resampling=Resampling.bilinear,
            nodata=0,
        )
        for ds in datasets:
            ds.close()
    except Exception as exc:
        raise RuntimeError(
            f"Planetary Computer COG read failed — possible rate limit or signing expiry. "
            f"Details: {exc}"
        ) from exc

    # ── Reproject to EPSG:4326 ───────────────────────────────────────────────
    # mosaic is already at ~_MAX_PX resolution; reproject just handles CRS conversion.
    _, new_h, new_w = mosaic.shape
    dst_transform = from_bounds(min_lon, min_lat, max_lon, max_lat, new_w, new_h)

    output = np.zeros((3, new_h, new_w), dtype=np.uint8)
    for i in range(3):
        reproject(
            mosaic[i],
            output[i],
            src_transform=mosaic_transform,
            src_crs=native_crs,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            resampling=Resampling.bilinear,
        )

    # ── Write cached GeoTIFF ─────────────────────────────────────────────────
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=new_h,
        width=new_w,
        count=3,
        dtype=np.uint8,
        crs="EPSG:4326",
        transform=dst_transform,
    ) as dst:
        dst.write(output)

    return out_path
