"""Raster masking and DTM merge utilities."""

import numpy as np
import rasterio
from rasterio.features import rasterize


def rasterize_polygon_mask(polygon, out_shape, transform):
    """Return a boolean mask for raster cells whose centers fall inside a polygon."""
    return rasterize(
        [(polygon, 1)],
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
    ).astype(bool)


def save_channel_bathymetry_raster(array, meta, transform, output_path):
    """Write a channel-only bathymetry raster (NaN nodata)."""
    meta = meta.copy()
    meta.update({"transform": transform, "nodata": np.nan})
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(array.astype(np.float32), 1)
    return output_path


def apply_channel_bathymetry_to_dtm(dtm_raster_path, channel_bathy_raster_path, output_path):
    """Burn channel bathymetry onto the DTM where bathymetry values are valid."""
    with rasterio.open(dtm_raster_path) as dtm_src:
        dtm = dtm_src.read(1).astype(np.float32)
        meta = dtm_src.meta.copy()
        nodata = dtm_src.nodata

    with rasterio.open(channel_bathy_raster_path) as bathy_src:
        bathy = bathy_src.read(1).astype(np.float32)
        if bathy.shape != dtm.shape:
            raise ValueError(
                f"Raster shape mismatch: DTM {dtm.shape} vs bathymetry {bathy.shape}"
            )

    channel_mask = np.isfinite(bathy)
    merged = dtm.copy()
    merged[channel_mask] = bathy[channel_mask]

    meta.update({"dtype": "float32", "nodata": nodata})
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(merged, 1)

    return output_path, int(channel_mask.sum())