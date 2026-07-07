"""Raster I/O helpers (adapted from rasterioTools)."""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import xy


def load_raster(
    fname: str,
    band: int = 1,
    masked: bool = True,
) -> Tuple[np.ma.MaskedArray, np.ndarray, np.ndarray, Dict[str, Any], Any]:
    """
    Load a GeoTIFF and return elevation, pixel-center meshgrids, metadata and CRS.
    """
    with rasterio.open(fname) as src:
        z = src.read(band)

        if masked and src.nodata is not None:
            z = np.ma.masked_equal(z, src.nodata)
        else:
            z = np.array(z)

        rows, cols = z.shape
        xs, ys = np.meshgrid(np.arange(cols), np.arange(rows), indexing="xy")
        x, y = xy(src.transform, ys, xs, offset="center")

        return z, x.reshape((rows, cols)), y.reshape((rows, cols)), src.meta.copy(), src.crs


def save_raster(
    z: np.ndarray,
    meta: Dict[str, Any],
    fname: str,
    nodata: Optional[float] = None,
    compress: str = "deflate",
) -> None:
    """Save a 2D array as a georeferenced GeoTIFF."""
    meta = meta.copy()
    meta.update(
        {
            "driver": "GTiff",
            "dtype": rasterio.float32,
            "compress": compress,
            "predictor": 3,
            "tiled": False,
        }
    )

    if nodata is not None:
        meta["nodata"] = float(nodata)
    elif meta.get("nodata") is None:
        meta["nodata"] = -9999.0

    if np.ma.is_masked(z):
        z_write = z.filled(meta["nodata"])
    else:
        z_write = np.asarray(z)

    if z_write.dtype != np.float32:
        z_write = z_write.astype(np.float32)

    with rasterio.open(fname, "w", **meta) as dst:
        dst.write(z_write, 1)