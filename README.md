# Multi Channel River Bathymetry (MChRBI)

Python toolkit for building channel bathymetry in **multichannel river networks** from surveyed cross-sections, channel centerlines, and bank breaklines.

The workflow:

1. **Routes** — enumerate all full upstream→downstream paths through a directed channel network (including parallel branches).
2. **In-bank regions** — construct corridor polygons between left/right bank breaklines along each route.
3. **Banks** — extract oriented left and right bank lines from each corridor polygon.
4. **Bathymetry** — interpolate bed elevations with `channelToDEM` (longitudinal cross-section morphing), clipped to each in-bank polygon.
5. **DTM merge** — burn the channel bathymetry raster onto a topographic DEM.

## Installation

```bash
cd ~/python_codes/multi_channel_river_bathymetry
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Input data model

Provide a GeoPackage with three vector layers and a reference DTM GeoTIFF.

| Layer | Geometry | Required fields | Description |
|-------|----------|-----------------|-------------|
| `koryta` | LineString | `FromNode`, `ToNode`, `HydroID` | Directed channel centerline reaches (upstream → downstream) |
| `breaklines` | LineString | — | Bank breaklines used to delimit the active channel corridor |
| `cross_sections` | Point | `Z`, grouping field (e.g. `xs_id`) | Surveyed cross-section bed points |

All layers must share a common projected CRS. The DTM defines the output raster grid.

## Quick start (synthetic example)

The repository includes a fully synthetic example — no real project data:

```bash
cd examples
python run_synthetic_example.py
```

This creates:

- `examples/data/synthetic_input.gpkg`
- `examples/data/synthetic_dtm.tif`
- `examples/output/development_shapes.gpkg`
- `examples/output/channel_only_bathymetry.tif`
- `examples/output/dtm_with_channel_bathymetry.tif`

## Python API

```python
from multi_channel_river_bathymetry import run_bathymetry_pipeline

summary = run_bathymetry_pipeline(
    input_gpkg="path/to/input.gpkg",
    dtm_raster="path/to/dtm.tif",
    output_gpkg="path/to/output.gpkg",
    channel_bathy_output="path/to/channel_bathymetry.tif",
    merged_dtm_output="path/to/dtm_with_bathymetry.tif",
    grouping_field="CrossSectioGrouping",  # your cross-section ID column
    c_interpolation_step=1.0,
)
```

Lower-level building blocks are also exported:

```python
from multi_channel_river_bathymetry import (
    find_all_possible_routes,
    find_in_bank_regions,
    extract_banks_from_regions,
    interpolate_channel_bathymetry,
)
```

## Project layout

```
multi_channel_river_bathymetry/
├── multi_channel_river_bathymetry/
│   ├── routes.py              # upstream→downstream route enumeration
│   ├── in_bank_regions.py     # corridor polygon construction
│   ├── banks.py               # left/right bank extraction
│   ├── bathymetry.py          # channelToDEM interpolation per region
│   ├── cross_section_tools.py # cross-section orientation & channelToDEM core
│   ├── raster_io.py           # GeoTIFF load/save helpers
│   ├── raster_utils.py        # polygon masking and DTM burn
│   └── pipeline.py            # end-to-end orchestration
└── examples/
    ├── create_synthetic_data.py
    └── run_synthetic_example.py
```

## Method notes

- **Routes**: graph traversal on directed centerline reaches; all simple edge paths between network terminals are returned.
- **In-bank regions**: closest parallel breakline points are selected per route station, smoothed, and closed into a polygon.
- **Interpolation**: `channelToDEM` morphs surveyed cross-sections along the route centerline, then assigns elevations to nearby raster cells. Results are **clipped to the in-bank polygon** so bathymetry does not extend beyond the corridor. Overlapping routes are merged with the minimum bed elevation.

## Dependencies

- geopandas, shapely, networkx, numpy, scipy, rasterio, pandas

## License

MIT — see `LICENSE`.

## Author

Adam Kiczko — [akiczko@gmail.com](mailto:akiczko@gmail.com)