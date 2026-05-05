# Railscan — Claude collaboration notes

Pair with `CONTEXT.md` (project brief — gitignored) and `PROJPLAN.md` (7-chunk plan with status — gitignored). This file covers conventions that aren't visible from code.

## How we work
- **Review-then-build per chunk.** Surface decisions in plain prose, get confirmation, then write code. Don't jump to implementation.
- **Prototype, not production.** Minimal tests on synthetic data. No premature abstractions, error handling for impossible cases, or backwards-compat shims.
- Don't run tests unless asked, the user can do that and save coin.


## Color palette (load-bearing for chunks 5+)
| Role | Color |
|---|---|
| Rail centerline | `#6b8e6b` grayish green |
| Corridor buffer | `#9e9ac8` / `#7e7eb5` alternating purples |
| Crossings | `#1f77b4` blue |
| Risk: low | `#ffd700` gold |
| Risk: medium | `#fd8d3c` orange |
| Risk: high | `#d62728` red |

## Code conventions
- **Public functions return `EPSG:4326`.** Metric ops reproject internally via `gdf.estimate_utm_crs()`.
- **Caches under `data/cache/`** with hash-of-inputs filenames (see `src/imagery.py::_cache_path`). `data/` is gitignored.
- **GEE init is the caller's responsibility.** `src/imagery.py` does not call `ee.Initialize` — the notebook does.
- **Test bbox:** `(-90.42, 38.57, -90.38, 38.60)` — Kirkwood, MO (active UP/Amtrak corridor with crossings).
- **Sub-1m segment remnants are filtered** in `segment_centerlines` to drop float-boundary artifacts.

## Notebook gotchas
- `notebooks/exploration.ipynb` is **gitignored** (auto-save churn). Edit freely, no commits needed.
- Jupyter Lab in-memory auto-save can clobber `NotebookEdit` writes from disk. Before re-editing a cell, ask the user to **"Reload Notebook from Disk"** (Cmd-Shift-C in JupyterLab) or close the notebook first.
- The first cell after intro adds project root to `sys.path` so `from src.X import Y` resolves from the `notebooks/` working directory.

## Tooling
- **uv** for env management. Do not suggest conda or `requirements.txt`.
- Tests: `uv run pytest`. Pytest is configured in `pyproject.toml` with `pythonpath = ["."]` so `from src.X import Y` works from `tests/`.
- Tests use synthetic data only — no live OSM/GEE calls in the test suite.
- CLI exploration scripts live in `scripts/inspect_<module>.py` (synthetic-data dumps showing function I/O).
