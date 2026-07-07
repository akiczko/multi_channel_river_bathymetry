"""Multi-channel river bathymetry interpolation for branched channel networks."""

from .banks import extract_banks_from_regions
from .bathymetry import interpolate_channel_bathymetry
from .in_bank_regions import find_in_bank_regions
from .pipeline import run_bathymetry_pipeline
from .raster_io import load_raster, save_raster
from .raster_utils import (
    apply_channel_bathymetry_to_dtm,
    rasterize_polygon_mask,
    save_channel_bathymetry_raster,
)
from .routes import find_all_possible_routes

__all__ = [
    "find_all_possible_routes",
    "find_in_bank_regions",
    "extract_banks_from_regions",
    "interpolate_channel_bathymetry",
    "run_bathymetry_pipeline",
    "load_raster",
    "save_raster",
    "rasterize_polygon_mask",
    "save_channel_bathymetry_raster",
    "apply_channel_bathymetry_to_dtm",
]

__version__ = "0.1.0"