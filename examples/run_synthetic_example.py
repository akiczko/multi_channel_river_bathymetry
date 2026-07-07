#!/usr/bin/env python3
"""End-to-end example using synthetic data only."""

from pathlib import Path

from create_synthetic_data import create_synthetic_gpkg

from multi_channel_river_bathymetry import run_bathymetry_pipeline

EXAMPLE_DIR = Path(__file__).resolve().parent
DATA_DIR = EXAMPLE_DIR / "data"
OUTPUT_DIR = EXAMPLE_DIR / "output"


def main():
    gpkg_path, dtm_path = create_synthetic_gpkg(DATA_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = run_bathymetry_pipeline(
        input_gpkg=str(gpkg_path),
        dtm_raster=str(dtm_path),
        output_gpkg=str(OUTPUT_DIR / "development_shapes.gpkg"),
        channel_bathy_output=str(OUTPUT_DIR / "channel_only_bathymetry.tif"),
        merged_dtm_output=str(OUTPUT_DIR / "dtm_with_channel_bathymetry.tif"),
        grouping_field="xs_id",
        c_interpolation_step=2.0,
    )

    print("Synthetic example completed.")
    print(f"  Routes found: {len(summary['routes_gdf'])}")
    print(f"  In-bank regions: {len(summary['inbank_gdf'])}")
    print(f"  Regions interpolated: {summary['n_regions_processed']}")
    print(f"  Valid bathymetry cells: {summary['valid_cells']}")
    print(f"  Vector output: {summary['output_gpkg']}")
    print(f"  Channel bathymetry: {summary['channel_bathy_output']}")
    print(f"  Merged DTM: {summary['merged_dtm_output']}")


if __name__ == "__main__":
    main()