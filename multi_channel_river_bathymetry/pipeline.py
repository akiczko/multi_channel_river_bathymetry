"""High-level pipeline that mirrors the Narew development workflow."""

import os
from typing import Optional

import geopandas as gpd
import numpy as np

from .banks import extract_banks_from_regions
from .bathymetry import interpolate_channel_bathymetry
from .in_bank_regions import find_in_bank_regions
from .raster_utils import apply_channel_bathymetry_to_dtm, save_channel_bathymetry_raster
from .routes import find_all_possible_routes


def run_bathymetry_pipeline(
    input_gpkg: str,
    dtm_raster: str,
    output_gpkg: str,
    channel_bathy_output: str,
    merged_dtm_output: str,
    *,
    koryta_layer: str = "koryta",
    breaklines_layer: str = "breaklines",
    cross_sections_layer: str = "cross_sections",
    routes_layer: str = "all_possible_paths",
    inbank_layer: str = "in_bank_regions",
    banks_layer: str = "banks",
    grouping_field: str = "xs_id",
    c_interpolation_step: float = 1.0,
    src_fid_field: str = "route_id",
    save_vectors: bool = True,
) -> dict:
    """
    Run the full multichannel bathymetry workflow.

    1. Enumerate all upstream-to-downstream routes through the channel network.
    2. Build in-bank corridor polygons from bank breaklines.
    3. Extract left/right bank lines from each corridor.
    4. Interpolate bathymetry with channelToDEM, clipped to corridors.
    5. Burn bathymetry onto the input DTM.

    Returns a summary dict with GeoDataFrames and output paths.
    """
    koryta = gpd.read_file(input_gpkg, layer=koryta_layer)
    routes_gdf = find_all_possible_routes(koryta)
    routes_gdf["route_id"] = range(len(routes_gdf))

    breaklines_gdf = gpd.read_file(input_gpkg, layer=breaklines_layer)
    inbank_gdf = find_in_bank_regions(routes_gdf, breaklines_gdf, src_fid_field=src_fid_field)
    banks_gdf = extract_banks_from_regions(inbank_gdf, routes_gdf)

    if save_vectors:
        os.makedirs(os.path.dirname(output_gpkg) or ".", exist_ok=True)
        routes_gdf.to_file(output_gpkg, layer=routes_layer, driver="GPKG")
        inbank_gdf.to_file(output_gpkg, layer=inbank_layer, driver="GPKG")
        banks_gdf.to_file(output_gpkg, layer=banks_layer, driver="GPKG")

    xs_gdf = gpd.read_file(input_gpkg, layer=cross_sections_layer)
    bathy_array, bathy_meta, bathy_transform, bathy_crs, n_regions = (
        interpolate_channel_bathymetry(
            inbank_gdf,
            routes_gdf,
            xs_gdf,
            dtm_raster,
            grouping_field=grouping_field,
            c_interpolation_step=c_interpolation_step,
            src_fid_field="src_fid",
            route_id_field="route_id",
        )
    )

    os.makedirs(os.path.dirname(channel_bathy_output) or ".", exist_ok=True)
    save_channel_bathymetry_raster(
        bathy_array,
        bathy_meta,
        bathy_transform,
        channel_bathy_output,
    )

    os.makedirs(os.path.dirname(merged_dtm_output) or ".", exist_ok=True)
    apply_channel_bathymetry_to_dtm(dtm_raster, channel_bathy_output, merged_dtm_output)

    valid_cells = int(np.sum(np.isfinite(bathy_array)))
    return {
        "routes_gdf": routes_gdf,
        "inbank_gdf": inbank_gdf,
        "banks_gdf": banks_gdf,
        "n_regions_processed": n_regions,
        "valid_cells": valid_cells,
        "channel_bathy_output": channel_bathy_output,
        "merged_dtm_output": merged_dtm_output,
        "output_gpkg": output_gpkg,
    }