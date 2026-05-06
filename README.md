# Railscan — Rail Corridor Risk Scanner

A geospatial web app that analyzes vegetation encroachment along railway corridors using Sentinel-2 satellite imagery. Draw a bounding box over any rail corridor, run the analysis, and get a risk map showing where vegetation is encroaching into the right-of-way and obstructing crossing sightlines.

Built as a 2D satellite-imagery analogue of LiDAR-based corridor inspection — same conceptual problem (vegetation encroachment, crossing safety), different data source.

## How it works

1. Fetches rail centerlines and level crossings from OpenStreetMap
2. Pulls a 30-day Sentinel-2 L2A median NDVI composite via Google Earth Engine
3. Scores each corridor segment by comparing vegetation inside the right-of-way to the surrounding reference area (relative NDVI ratio)
4. Constructs approach sightline zones at each level crossing and scores them independently
5. Displays results on an interactive map with risk-colored polygons and a GeoPackage export

## Stack

- **GeoPandas / Shapely** — vector data, buffering, spatial joins, corridor segmentation
- **Rasterio** — NDVI raster I/O and zonal statistics
- **Google Earth Engine** — Sentinel-2 imagery fetch and NDVI computation
- **OSMnx / Overpass** — rail network and road network from OpenStreetMap
- **Folium / streamlit-folium** — interactive map rendering
- **Streamlit** — web app frontend

## Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- A Google Cloud project with the Earth Engine API enabled
- GEE authenticated locally (`earthengine authenticate`)

## Setup

```bash
# Clone and enter the repo
git clone <repo-url>
cd railscan

# Install dependencies
uv sync

# Authenticate with Google Earth Engine (one-time)
uv run earthengine authenticate
```

## Running locally

```bash
export GCP_PROJECT_ID=your-gcp-project-id

uv run streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

1. Draw a rectangle over a rail corridor on the picker map
2. Optionally change the imagery end date (defaults to today, pulls the prior 30 days)
3. Click **Execute**

![Railscan sample output](sample.png)

## Running tests

```bash
uv run pytest
```

Tests use synthetic data only — no OSM or GEE calls required.
