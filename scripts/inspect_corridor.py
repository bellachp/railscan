"""Inspect src.corridor functions with synthetic data — for quick CLI review.

Run from project root:
    uv run python scripts/inspect_corridor.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import geopandas as gpd
from shapely.geometry import LineString

from src.corridor import buffer_corridor, segment_centerlines


def _show(label: str, gdf: gpd.GeoDataFrame) -> None:
    print(f"\n=== {label} ===")
    print(f"  rows:       {len(gdf)}")
    print(f"  columns:    {list(gdf.columns)}")
    print(f"  CRS:        {gdf.crs}")
    if not gdf.empty:
        print(f"  geom types: {gdf.geometry.type.unique().tolist()}")
    print(gdf.head().to_string(max_colwidth=60))


def main() -> None:
    # 200m east-west synthetic rail line near Kirkwood, MO (lat 38.585)
    delta_lon = 200 / 87100  # rough degrees-per-metre at this latitude
    line = LineString([(-90.40, 38.585), (-90.40 + delta_lon, 38.585)])
    rail = gpd.GeoDataFrame(
        {"name": ["test_track"], "operator": ["UP"], "geometry": [line]},
        crs="EPSG:4326",
    )
    _show("INPUT — 1 row, single 200m LineString", rail)

    segments = segment_centerlines(rail, segment_m=50.0)
    _show("AFTER segment_centerlines(segment_m=50)", segments)

    corridor = buffer_corridor(segments, meters=15.0)
    _show("AFTER buffer_corridor(meters=15)", corridor)


if __name__ == "__main__":
    main()
