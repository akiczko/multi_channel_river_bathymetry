"""Channel bathymetry interpolation using channelToDEM, clipped to in-bank regions."""

import numpy as np

from .cross_section_tools import channelToDEM, filter_and_orient_cross_sections
from .raster_io import load_raster
from .raster_utils import rasterize_polygon_mask


def interpolate_channel_bathymetry(
    inbank_gdf,
    routes_gdf,
    xs_gdf,
    template_raster_path,
    grouping_field="xs_id",
    c_interpolation_step=1.0,
    src_fid_field="src_fid",
    route_id_field="route_id",
    polygon_buffer=2.0,
):
    """
    Interpolate channel bathymetry per in-bank region with channelToDEM.

    Each region is processed independently. Cross-sections are filtered to the
    region polygon, interpolated along the matching route centerline, then
    clipped to the in-bank polygon. Overlapping regions are merged with min.

    Returns
    -------
    bathy_array, meta, transform, crs, n_regions_processed
    """
    z, x, y, meta, crs = load_raster(template_raster_path)
    transform = meta["transform"]
    fill_value = float(z.fill_value)

    xs_reproj = xs_gdf.to_crs(crs)
    routes_reproj = routes_gdf.to_crs(crs)
    inbank_reproj = inbank_gdf.to_crs(crs)
    routes_by_id = routes_reproj.set_index(route_id_field)

    bathy_array = np.full(z.shape, np.nan, dtype=np.float32)
    n_regions_processed = 0

    for _, region_row in inbank_reproj.iterrows():
        polygon = region_row.geometry
        if polygon is None or polygon.is_empty:
            continue

        src_fid = region_row[src_fid_field]
        if src_fid not in routes_by_id.index:
            continue

        channel = routes_by_id.loc[src_fid].geometry
        if channel is None or channel.is_empty:
            continue

        xs_candidates = xs_reproj[xs_reproj.geometry.intersects(polygon.buffer(polygon_buffer))]
        if xs_candidates.empty:
            continue

        group_sizes = xs_candidates.groupby(grouping_field).size()
        valid_groups = group_sizes[group_sizes >= 2].index
        xs_in_region = xs_candidates[xs_candidates[grouping_field].isin(valid_groups)]
        if xs_in_region.empty:
            continue

        corrected_xs = filter_and_orient_cross_sections(xs_in_region, channel, grouping_field)
        if corrected_xs.empty:
            continue

        route_bathy = channelToDEM(
            channel,
            corrected_xs,
            grouping_field,
            x,
            y,
            fill_value,
            c_interpolation_step,
        )
        valid = route_bathy != fill_value
        if not np.any(valid):
            continue

        region_mask = rasterize_polygon_mask(polygon, z.shape, transform)
        route_vals = np.where(valid, route_bathy, np.nan).astype(np.float32)
        route_vals[~region_mask] = np.nan
        if not np.any(np.isfinite(route_vals)):
            continue

        both_valid = np.isfinite(bathy_array) & np.isfinite(route_vals)
        only_route = ~np.isfinite(bathy_array) & np.isfinite(route_vals)
        bathy_array[only_route] = route_vals[only_route]
        bathy_array[both_valid] = np.minimum(bathy_array[both_valid], route_vals[both_valid])
        n_regions_processed += 1

    meta = meta.copy()
    meta.update({"dtype": "float32", "count": 1, "nodata": np.nan})
    return bathy_array, meta, transform, crs, n_regions_processed