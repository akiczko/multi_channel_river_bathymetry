import matplotlib.pyplot as plt
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
from shapely.ops import nearest_points # in future from shapely import nearest_points?

from scipy.interpolate import interp1d
import scipy as scp

import numpy as np
from typing import Union, Sequence



import numpy as np
from shapely.geometry import LineString, Point
from typing import List, Literal



def filter_and_orient_cross_sections(
    crossSections: gpd.GeoDataFrame,
    channel: LineString,
    groupingField: str,
    stationField: str = "station",
    z_field: str = "Z",
    buffer_dist: float = 50.0,
    inplace: bool = False,
) -> gpd.GeoDataFrame:
    """
    Filter and correctly orient river cross-sections.

    Returns a new GeoDataFrame containing only cross-sections that:
      1. Intersect the supplied channel centerline (as a LineString made of the points)
      2. Are oriented from **left bank → right bank** (looking downstream)
      3. Have points sorted along the profile (stationing increasing)

    Parameters
    ----------
    crossSections : gpd.GeoDataFrame
        Input table with point geometries. One row = one surveyed point.
        Must contain a column with elevations (default "Z") and the grouping column.

    channel : shapely.geometry.LineString
        River centerline / thalweg. Flow direction = from start → end of the LineString.

    groupingField : str
        Column name that identifies which points belong to the same cross-section
        (e.g. "XS_ID", "riverCrossID", "NrPrzekroju").

    stationField : str, default "station"
        Name of the column that will store cumulative distance along each XS.
        Will be created/overwritten.

    z_field : str, default "Z"
        Name of the elevation column (used only for sanity checks).

    buffer_dist : float, default 50.0
        Buffer distance (metres) around the channel for a fast pre-filter.
        Increase if some cross-sections are far from the line.

    inplace : bool, default False
        If True, modify the input GeoDataFrame and return it.
        Otherwise return a new copy (recommended).

    Returns
    -------
    gpd.GeoDataFrame
        Filtered + correctly oriented cross-sections.
        New column `stationField` contains stationing (0 at left bank).
    """
    if not inplace:
        crossSections = crossSections.copy()

    # ------------------------------------------------------------------
    # 1. Fast spatial pre-filter – only points near the channel
    # ------------------------------------------------------------------
    channel_buffer = channel.buffer(buffer_dist)
    candidates = crossSections[crossSections.geometry.within(channel_buffer)]
    if candidates.empty:
        print("Warning: No points inside buffer – returning empty GeoDataFrame")
        return gpd.GeoDataFrame(columns=crossSections.columns, crs=crossSections.crs)

    # ------------------------------------------------------------------
    # 2. Build a LineString for every cross-section and test intersection
    # ------------------------------------------------------------------
    def xs_intersects_channel(group):
        """Return True if the cross-section line crosses the channel."""
        # Build ordered LineString (we use the already sorted points later,
        # but for intersection test any order is fine)
        line = LineString(group.geometry.tolist())
        return line.intersects(channel)

    # Group + test intersection
    intersecting_ids = (
        candidates.groupby(groupingField)
        .filter(xs_intersects_channel)[groupingField]
        .unique()
    )

    filtered = crossSections[crossSections[groupingField].isin(intersecting_ids)].copy()

    if filtered.empty:
        print("Warning: No cross-section intersects the channel after precise test.")
        return gpd.GeoDataFrame(columns=crossSections.columns, crs=crossSections.crs)

    # ------------------------------------------------------------------
    # 3. Sort points inside every cross-section (nearest-neighbour chain)
    # ------------------------------------------------------------------
    sorted_xs = sortCrossSectionsGPD(
        pointTab=filtered,
        featureIdField=groupingField,
        geomField="geometry",
        stationField=stationField,
    )

    # ------------------------------------------------------------------
    # 4. Orient every cross-section so that the first point is on the LEFT bank
    #    (looking downstream)
    # ------------------------------------------------------------------
    def orient_left_bank(group):
        """
        Decide if the current order is left→right.
        We test the first and last point relative to the channel direction.
        """
        if len(group) < 2:
            return group  # nothing to orient

        first_pt = group.iloc[0].geometry
        last_pt  = group.iloc[-1].geometry

        # Find nearest points on the channel
        nearest_first = channel.interpolate(channel.project(first_pt))
        nearest_last  = channel.interpolate(channel.project(last_pt))

        # Vector along channel at the approximate location
        # (take a small segment around the nearest point)
        eps = 1e-6
        p1 = channel.interpolate(max(0, channel.project(nearest_first) - eps))
        p2 = channel.interpolate(channel.project(nearest_first) + eps)
        channel_dir = np.array([p2.x - p1.x, p2.y - p1.y])

        # Vector from first XS point → last XS point
        xs_dir = np.array([last_pt.x - first_pt.x, last_pt.y - first_pt.y])

        # 2-D cross product tells us the side (positive = left when looking downstream)
        cross = channel_dir[0] * xs_dir[1] - channel_dir[1] * xs_dir[0]

        if cross < 0:                     # right → left → reverse!
            group = group.iloc[::-1].reset_index(drop=True)
            # recompute stationing after reversal
            distances = group.geometry.distance(group.geometry.shift(1))
            distances.iloc[0] = 0.0
            group[stationField] = distances.cumsum().to_numpy()

        return group

    # Apply orientation group-wise
    oriented_list: List[gpd.GeoDataFrame] = []
    for _, grp in sorted_xs.groupby(groupingField):
        oriented_list.append(orient_left_bank(grp))

    result = gpd.pd.concat(oriented_list, ignore_index=True)

    # Ensure correct CRS
    result = result.set_crs(crossSections.crs)

    return result




def channelToDEM(channel:LineString,crossSections:gpd.GeoDataFrame,groupingField:str,X:np.ndarray,Y:np.ndarray,fill_value:float,cInterpolationStep:float):
    '''
    **`channelToDEM` – Help & Documentation**  
    `crossSectionTools.py`

    ```python
    def channelToDEM(
        channel: LineString,
        crossSections: gpd.GeoDataFrame,
        groupingField: str,
        X: np.ndarray,
        Y: np.ndarray,
        fill_value: float,
        cInterpolationStep: float
    ) -> np.ndarray:
    ```

    ### Purpose
    Creates a **2-D raster (DEM-style grid)** of river-bed / channel-bottom elevations by interpolating a set of surveyed cross-sections along a river centerline.  
    The result is perfectly aligned with your existing raster meshgrids `X` and `Y` (as returned by `loadRaster` from `rasterioTools.py`) and is ready for direct use in 2-D hydraulic models (ANUGA, HEC-RAS 2D, BASEMENT, etc.).

    ### Parameters

    | Parameter               | Type                     | Description                                                                                                                                                 |
    |-------------------------|--------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|
    | `channel`               | `shapely.geometry.LineString` | River centerline (thalweg or centre line). Chainage is measured along this line.                                                                      |
    | `crossSections`         | `geopandas.GeoDataFrame` | Table that contains **all points** of every cross-section. Must have at least a geometry column (Points) and a Z (elevation) column.                       |
    | `groupingField`         | `str`                    | Name of the column that identifies which points belong to the same cross-section (e.g. `"riverCrossID"`, `"XS_ID"`, `"NrPrzekroju"`).                         |
    | `X`, `Y`                | `np.ndarray` (2-D)       | Meshgrids of pixel-centre coordinates (exactly the ones you get from `loadRaster`). Shape = (rows, cols).                                                |
    | `fill_value`            | `float`                  | Value to write in grid cells that receive no data (usually the nodata value of your original DEM, e.g. `-9999.0`).                                         |
    | `cInterpolationStep`    | `float`                  | Longitudinal spacing (in metres) at which new interpolated cross-sections are generated between the original surveyed sections (typical values: 5–25 m). |

    ### Returns
    `np.ndarray` – 2-D array of the same shape as `X` and `Y` containing interpolated channel-bottom elevations.  
    Outside the interpolated channel the array is filled with `fill_value`.

    ### Workflow (what the function does internally)

    1. **Find where every original cross-section intersects the centerline** → `chainage_m` along the channel.
    2. **Compute stationing** (offset perpendicular to the centreline) for every point of each original cross-section.
    3. **Longitudinally interpolate** new cross-sections at regular intervals `cInterpolationStep` using a robust linear-morphing algorithm (`cross_interpolate_multiple_sections` + `cross_interpolate_single_section`). This preserves the exact shape of each surveyed section and correctly handles different numbers of points and duplicate stations.
    4. **Convert every interpolated cross-section** (station + Z) into real-world (X, Y, Z) coordinates that are perfectly perpendicular to the centerline (`cross_sections_to_coordinates`).
    5. **Fast nearest-neighbour search** with a cKDTree limited to a radius of `2 × cInterpolationStep`. Every grid cell inside that radius receives the interpolated Z value; everything else stays `fill_value`.

    The whole pipeline is vectorised and very fast even for tens of thousands of cross-section points and large raster domains.

    ### Typical usage example

    ```python
    import geopandas as gpd
    from shapely.geometry import LineString
    from rasterioTools import loadRaster
    from crossSectionTools import channelToDEM

    # 1. Load your background DEM (only needed for X/Y grids and nodata value)
    Z_dem, X, Y, meta, crs = loadRaster("dem.tif", masked=False)

    # 2. Load cross-section points (must contain a Z column!)
    xs_gdf = gpd.read_file("cross_sections_points.gpkg")          # geometry = POINT, column "Z"
    centerline = gpd.read_file("centerline.gpkg").iloc[0].geometry  # single LineString

    # 3. Run the interpolation
    channel_elev = channelToDEM(
        channel=centerline,
        crossSections=xs_gdf,
        groupingField="XS_ID",          # column that groups points of the same XS
        X=X,
        Y=Y,
        fill_value=meta.get("nodata", -9999.0),
        cInterpolationStep=10.0         # 10 m longitudinal resolution → good balance
    )

    # 4. Merge with original DEM (e.g. burn the channel)
    Z_final = Z_dem.copy()
    mask = channel_elev != meta.get("nodata", -9999.0)
    Z_final[mask] = channel_elev[mask]

    # 5. Save the new DEM
    from rasterioTools import saveRaster
    saveRaster(Z_final, X, Y, meta, crs, "dem_with_channel.tif", nodata=meta.get("nodata"))
    ```

    ### Tips & best practice

    - Run `sortCrossSectionsGPD` first if your cross-section points are unsorted.
    - The function automatically uses **“middle”** intersection mode (centerline goes through the centre of the stationing range). Change to `"lowest"` (thalweg-aligned) by editing the call to `cross_sections_to_coordinates` inside the function if needed.
    - For very wide floodplains you can increase the search radius (`radius = cInterpolationStep*2`) – the current factor 2 works well for most natural channels.
    - The output raster is **float32** and uses the same georeferencing as your input DEM → perfect overlay in GIS and hydraulic models.

    ### Dependencies
    ```python
    geopandas, shapely, numpy, scipy, pandas
    ```
    
    '''


    newCrossSectionStations = "crossSectionStations"
    # stations along the channel
    cs_along_channel = get_cross_sections_along_channel(
    channel_line=channel,
    cross_sections_gdf=crossSections,
    groupingField=groupingField)


    # n cross sections
    nc = cs_along_channel.shape[0]

    oC = []
    oChainage = cs_along_channel["chainage_m"].to_numpy()



    crossSections[newCrossSectionStations] = 0.0
    for csId in cs_along_channel["crossSectionID"]:
        mask = crossSections[groupingField]==csId
        geom = crossSections["geometry"][mask]
        distVals = add_cumulative_distance(geom)
        crossSections.loc[geom.index,newCrossSectionStations] = distVals
        
        y = crossSections["Z"][mask].to_numpy()
        
        oC.append(np.stack([distVals,y],axis=1))
    


    # extractng cross-sections to np.arrays
    iChainage, iC = cross_interpolate_multiple_sections(oChainage,oC,cInterpolationStep)

    ## Interpolation of example cross section

    cRes = cross_sections_to_coordinates(channel,iChainage,iC,include_z=True,intersection="middle")
    dat = np.vstack(cRes)


    ## interpolacja
    # scp.interpolate.griddata(dat[:,0:2], dat[:,2], [X,Y], method='nearest', fill_value=np.nan, rescale=False)
    # # interpolate geometry from Cres
    # fill_value =Z.fill_value
    rows, cols = X.shape
    radius = cInterpolationStep*2

    z_values = dat[:,2]

    tree = scp.spatial.cKDTree(dat[:,0:2])
    xy_grid = np.column_stack((X.ravel(), Y.ravel()))






    distances, indices = tree.query(xy_grid, k=1, distance_upper_bound=radius)

    # Build output grid
    Z_grid = np.full(rows * cols, fill_value, dtype=np.float32)

    # Only fill where a neighbor was found within radius
    valid = (distances != np.inf) & (distances <= radius)   # cKDTree returns inf if none
    Z_grid[valid] = z_values[indices[valid]]

    iZ = Z_grid.reshape((rows,cols))


    return iZ

# https://grok.com/share/bGVnYWN5_e0564c66-e32c-40da-92bb-c4cc19bf58f7

def to_gdf_list(coords_list, chainages, intersection_mode):
    gdfs = []
    for ch, pts in zip(chainages, coords_list):
        geom = [Point(x, y, z) if pts.shape[1] == 3 else Point(x, y) for x, y, *z in pts]
        gdf = gpd.GeoDataFrame(
            {
                'chainage': ch,
                'station_raw': pts[:, 0] - pts[:, 0].mean(),  # just for checking
                'Z': pts[:, 2] if pts.shape[1] == 3 else np.nan,
                'intersection': intersection_mode
            },
            geometry=geom,
            crs="EPSG:your_crs"
        )
        gdfs.append(gdf)
    return gdfs

def cross_sections_to_coordinates(
    channel: LineString,
    iChainage: np.ndarray,
    iC: List[np.ndarray],
    include_z: bool = True,
    intersection: Literal["middle", "lowest"] = "middle"
) -> List[np.ndarray]:
    """
    Convert interpolated cross-sections (station + elevation) into real-world (X, Y, [Z]) points
    that are perpendicular to a river centerline (shapely LineString).

    Parameters
    ----------
    channel : shapely.geometry.LineString
        The river centerline. Chainage is measured along this line.

    iChainage : np.ndarray
        1D array of chainage values (distances along the centerline) for each cross-section.

    iC : list[np.ndarray]
        List of cross-section arrays: each has shape (n_points, 2)
        column 0 = stationing (offset), column 1 = elevation Z.

    include_z : bool, default True
        Return (X, Y, Z) if True, otherwise (X, Y).

    intersection : {"middle", "lowest"}, default "middle"
        Where the centerline intersects the cross-section:
        - "middle": centerline passes through the middle of the stationing range (default)
        - "lowest": centerline passes through the point with lowest elevation (thalweg-aligned)

    Returns
    -------
    list[np.ndarray]
        List of arrays with shape (n_points, 3) or (n_points, 2): X, Y, [Z]
    """
    if len(iChainage) != len(iC):
        raise ValueError("iChainage and iC must have the same length")

    result = []
    total_length = channel.length
    iChainage = np.asarray(iChainage)

    for ch, sec in zip(iChainage, iC):
        if ch < 0 or ch > total_length + 1e-8:
            raise ValueError(f"Chainage {ch} is outside channel length {total_length}")

        # Point on centerline at this chainage
        point_on_line = channel.interpolate(ch)

        # Local tangent direction (robust numerical derivative)
        eps = 1e-6
        p1 = channel.interpolate(max(0, ch - eps))
        p2 = channel.interpolate(min(total_length, ch + eps))
        tangent = np.array([p2.x - p1.x, p2.y - p1.y])
        tangent_len = np.linalg.norm(tangent)
        if tangent_len < 1e-12:
            raise ValueError(f"Zero tangent at chainage {ch}")
        tangent = tangent / tangent_len

        # Perpendicular vector (90° CCW → positive toward left bank)
        perp = np.array([-tangent[1], tangent[0]])

        # Extract stationing and Z
        stations = sec[:, 0]
        z_values = sec[:, 1]

        # Determine offset so that centerline intersects at desired point
        if intersection == "middle":
            station_center = (stations.min() + stations.max()) * 0.5
        elif intersection == "lowest":
            station_center = stations[np.argmin(z_values)]
        else:
            raise ValueError("intersection must be 'middle' or 'lowest'")

        # Shift stationing so that centerline point is at station_center
        shifted_stations = stations - station_center

        # Apply offset in perpendicular direction
        offsets = shifted_stations[:, np.newaxis] * perp
        xs = point_on_line.x + offsets[:, 0]
        ys = point_on_line.y + offsets[:, 1]

        if include_z:
            points = np.column_stack([xs, ys, z_values])
        else:
            points = np.column_stack([xs, ys])

        result.append(points)

    return result


def cross_interpolate_multiple_sections(oChainage:np.ndarray,oC:list[np.ndarray],cInterpolationStep:float = 10):
    """
    Interpolates multiple river cross-sections along a reach, creating new sections at regular intervals.

    This function processes a series of original cross-sections (oC) positioned at chainages (oChainage)
    and generates interpolated cross-sections between each pair of consecutive original sections using
    the `cross_interpolate_single_section` function. It adds interpolated sections at steps defined by
    `cInterpolationStep`, while including all original sections in the output.

    Parameters
    ----------
    oChainage : np.ndarray
        1D array of chainage values (distances along the river reach) for the original cross-sections.
        Shape: (n_sections,), where n_sections is the number of original cross-sections.
        Assumes sorted in increasing order.

    oC : list[np.ndarray]
        List of original cross-section data. Each element is a 2D NumPy array with shape (n_points, 2),
        where column 0 is stationing (x, chainage along the cross-section) and column 1 is elevation (y, Z).
        Length: n_sections (must match len(oChainage)).
        Use list of arrays for variable-length cross-sections; convert from GeoPandas/Shapely if needed.

    cInterpolationStep : float, optional
        Step size for interpolation distances between original sections (default: 10).
        Interpolated sections are created at multiples of this step up to but not including the next original.

    Returns
    -------
    iChainage : np.ndarray
        1D array of chainage values for all sections (original + interpolated).
        Sorted in increasing order.

    iC : list[np.ndarray]
        List of cross-section arrays (original + interpolated). Each is a 2D NumPy array with
        shape (n_points, 2): column 0 = stationing, column 1 = elevation.

    Notes
    -----
    - Relies on `cross_interpolate_single_section` for pairwise interpolation.
    - Includes all original sections in the output.
    - If using GeoPandas or Shapely for spatial data, convert inputs from GeoDataFrames (e.g., extract
      x = gdf['station'].values, y = gdf['Z'].values) and convert outputs back if needed,
      e.g., gpd.GeoDataFrame({'station': sec[:,0], 'Z': sec[:,1]}, geometry=gpd.points_from_xy(...)).
    - Assumes oChainage is sorted; sort beforehand if needed.
    - For large n_sections, consider vectorizing or parallelizing if performance is an issue.

    Example
    -------
    >>> oChainage = np.array([0.0, 100.0, 200.0])
    >>> oC = [
    ...     np.array([[0,100],[10,98],[20,96]]),  # section 1
    ...     np.array([[0,99],[15,97],[25,95]]),  # section 2
    ...     np.array([[0,98],[20,96],[30,94]])   # section 3
    ... ]
    >>> iChainage, iC = cross_interpolate_multiple_sections(oChainage, oC, cInterpolationStep=25)
    >>> print(iChainage.shape, len(iC))  # e.g., (9,), 9
    """

    nc = oChainage.shape[0]

    iC = []
    iChainage0 = []

    for k2 in range(1,nc):
        k1 = k2-1

        D = oChainage[k2]-oChainage[k1]
        di = np.arange(cInterpolationStep,D,cInterpolationStep)

        x1 = oC[k1][:,0]
        x2 = oC[k2][:,0]

        y1 = oC[k1][:,1]
        y2 = oC[k2][:,1]

        if k1 ==0: # stores also first original cross-section
            iC.append(oC[k1])
            iChainage0.append(oChainage[k1])

        iC += cross_interpolate_single_section(x1,y1,x2,y2, D, di)

        iChainage0 += (di+ oChainage[k1]).tolist()
        
        # adding last cross section
        iC.append(oC[k2])
        iChainage0.append(oChainage[k2])


    iChainage = np.asarray(iChainage0)

    return iChainage, iC

def cross_interpolate_single_section(x1, y1, x2, y2, D, di):
    """
    Exact, robust, and professional port of the original MATLAB cross-section interpolation.
    
    Features:
    • Handles duplicates anywhere (beginning, middle, end)
    • Preserves exact non-uniform geometry (no linspace!)
    • Works with y as 1D (Z only) or 2D (Z, roughness, material, etc.)
    • Handles (n,), (n,1), (1,n) shapes correctly
    • Different number of points between sections → correct linear morphing
    • No NaNs, no hacks, no distortion
    
    Returns:
        list of arrays: each is [station, values] at distance di
    """
    di = np.atleast_1d(di)

    # ==============================================================
    # 1. Clean and align original cross-sections (critical!)
    # ==============================================================
    def clean_section(x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y)
        
        # Remove duplicates, keep first occurrence, preserve order
        _, unique_idx = np.unique(x, return_index=True)
        unique_idx = np.sort(unique_idx)
        
        x_clean = x[unique_idx]
        
        # Align y correctly — works for 1D and 2D
        if y.ndim == 1:
            y_clean = y[unique_idx]
        else:
            # Align y based on orientation
            if y.shape[0] == len(x):
                y_clean = y[unique_idx, :]
            else:
                y_clean = y[:, unique_idx]
        
        return x_clean, y_clean

    x1, y1 = clean_section(x1, y1)
    x2, y2 = clean_section(x2, y2)

    # ==============================================================
    # 2. Normalize y → always (n_points, n_vars)
    # ==============================================================
    def normalize_y(y):
        y = np.atleast_2d(y)
        if y.shape[0] == 1 and y.shape[1] > 1:
            y = y.T                                    # (1, n) → (n, 1)
        # Now y is either (n, 1) or (n, n_vars)
        return y

    y1 = normalize_y(y1)
    y2 = normalize_y(y2)

    # ==============================================================
    # 3. Map endpoints (project ends of one section onto the other)
    # ==============================================================
    if len(x1) < 2 or len(x2) < 2:
        raise ValueError("Each section must have at least 2 points after cleaning")

    x12 = np.interp(x1, x1[[0, -1]], x2[[0, -1]])   # where x1 ends go in x2 space
    x21 = np.interp(x2, x2[[0, -1]], x1[[0, -1]])

    # ==============================================================
    # 4. Build common stationing grids (allow different lengths)
    # ==============================================================
    X1 = np.sort(np.concatenate([x1, x21]))
    X2 = np.sort(np.concatenate([x2, x12]))

    # Tiny nudge only if duplicates remain (due to floating point)
    def nudge(arr, eps=1e-10):
        arr = arr.copy()
        for i in range(1, len(arr)):
            if arr[i] <= arr[i-1]:
                arr[i] = arr[i-1] + eps
        return arr

    X1 = nudge(X1)
    X2 = nudge(X2)

    # ==============================================================
    # 5. Interpolate values onto common grids
    # ==============================================================
    f1 = interp1d(x1, y1, axis=0, kind='linear',
                  bounds_error=False, fill_value='extrapolate')
    f2 = interp1d(x2, y2, axis=0, kind='linear',
                  bounds_error=False, fill_value='extrapolate')

    Y1 = f1(X1)   # (len(X1), n_vars)
    Y2 = f2(X2)   # (len(X2), n_vars)

    # ==============================================================
    # 6. Longitudinal interpolation: linear morphing (gold standard)
    # ==============================================================
    results = []
    for d in di:
        w = 0.0 if D == 0 else np.clip(d / D, 0.0, 1.0)

        # Linearly blend stationing and values — different lengths OK!
        Xd = (1 - w) * X1 + w * X2
        Yd = (1 - w) * Y1 + w * Y2

        # Return as (n_points, 1 + n_vars): [station, Z, roughness, ...]
        section = np.column_stack([Xd, Yd])
        results.append(section)

    return results


def cross_interpolate_single_sectionRaw(x1, y1, x2, y2, D, di):
    """
    Direct Python port of the original MATLAB function.
    
    Parameters
    ----------
    x1, x2 : 1D np.array
        Chainage (stationing) along cross-section 1 and 2
    y1, y2 : 1D or 2D np.array
        Values to interpolate (e.g. Z, roughness, etc.)
        If 2D: rows = points along XS, columns = different variables
    D : float
        Distance between the two cross-sections
    di : float or 1D array-like
        Distances from section 1 where interpolation is desired (0 <= di <= D)
    
    Returns
    -------
    list of length len(di)
        Each element is a 2D array: (n_points, n_variables) at that di
    """
    smallValues = 1e-4



    x1, unique_idx_in_sorted1 = np.unique(np.asarray(x1), return_index=True)

    x2, unique_idx_in_sorted2 = np.unique(np.asarray(x2), return_index=True)


    y1 = np.asarray(y1)
    if y1.ndim == 1:
        y1 = y1[unique_idx_in_sorted1]
    else:
        y1 = y1[:,unique_idx_in_sorted1]


    y2 = np.asarray(y2)
    if y2.ndim == 1:
        y2 = y2[unique_idx_in_sorted2]
    else:
        y2 = y2[:,unique_idx_in_sorted2]

    di = np.atleast_1d(di)

    # Map endpoints
    x12 = np.interp(x1, x1[[0, -1]], x2[[0, -1]])   # x1 endpoints → x2 space
    x21 = np.interp(x2, x2[[0, -1]], x1[[0, -1]])   # x2 endpoints → x1 space

    # fix to avoid nonunique values


    # might not work if next point closer than ksmall

    # Combine and sort → common stationing grid
    X1 = np.sort(np.concatenate([x1, x21]))
    X2 = np.sort(np.concatenate([x2, x12]))

    dX1 = np.diff(X1)
    dX2 = np.diff(X2)

    ind1 = np.where(dX1==0)[0]
    ind2 = np.where(dX2==0)[0]

    for k in range(len(ind1)):
        X1[ind1[k]+1] = X1[ind1[k]+1] + (k+1) *smallValues


    for k in range(len(ind2)):
        X2[ind2[k]+1] = X2[ind2[k]+1] + (k+1) *smallValues


    # Interpolate y values onto the common grid
    Y1 = interp1d(x1, y1, axis=0, kind='linear',
                  bounds_error=False, fill_value="extrapolate")(X1)
    Y2 = interp1d(x2, y2, axis=0, kind='linear',
                  bounds_error=False, fill_value="extrapolate")(X2)

    # Stack sections at distances 0 and D
    dist_stack = np.array([0.0, D])

    # Interpolator along the reach (longitudinal direction)
    interp_func = interp1d(dist_stack,
                           np.stack([Y1, Y2], axis=-1),  # shape: (n_points, n_vars, 2)
                           axis=-1,
                           kind='linear',
                           bounds_error=False,
                           fill_value="extrapolate")

    # Evaluate at all di
    result_at_di = interp_func(di)  # shape: (n_points, n_vars, len(di))

    # Return as list of arrays: one per di
    return result_at_di #[result_at_di[:, :, i] for i in range(len(di))]


def add_cumulative_distance(gdf_or_series):
    """
    Add a 'cum_dist' column with cumulative distance (chainage) along the point sequence.
    
    Parameters
    ----------
    gdf_or_series : geopandas.GeoDataFrame or geopandas.GeoSeries
        Must contain Point geometries and be ordered from upstream to downstream
        (or start to end of the desired path).
    inplace : bool, default False
        If True and input is a GeoDataFrame, modify it in place.
    
    Returns
    -------
    Np.Array as cumulated distanes
    """
    geoms = gdf_or_series.geometry

    # Extract coordinates as numpy arrays (faster than iterating)
    coords = np.array([(p.x, p.y) for p in geoms])

    # Vectorised distance calculation between consecutive points
    diffs = np.diff(coords, axis=0)               # shape (n-1, 2)
    segment_lengths = np.sqrt((diffs ** 2).sum(axis=1))  # Euclidean distances

    # Cumulative sum, prepend 0.0 for the first point
    cum_dist = np.concatenate([[0.0], np.cumsum(segment_lengths)])

    return cum_dist







# =============================================================================
# FUNCTION: Find cross-sections intersecting a given channel centerline
# =============================================================================
def get_cross_sections_along_channel(
    channel_line: LineString,
    cross_sections_gdf: gpd.GeoDataFrame,
    groupingField:str,
    channel_name: str = None
) -> gpd.GeoDataFrame:
    """
    GROK: https://grok.com/share/bGVnYWN5_cd79df10-c56b-4e3f-bc20-6d7afa76e12c
    For a given channel centerline (LINESTRING), find all cross-section points
    that belong to this reach and compute:
        - intersection point with the centerline
        - distance along the centerline (chainage in meters)
        - original cross-section data

    Parameters
    ----------
    channel_line : shapely.LineString
        The centerline of the river reach (e.g. przebiegKoryta.iloc[0].geometry)
    cross_sections_gdf : gpd.GeoDataFrame
        Full cross-sections GeoDataFrame (with multiple points per groupingField)
    groupingField : str
        field name for grouping cross-section points, e.g. [C1,C1,C1,... Cn,Cn,..]
    channel_name : str, optional
        If provided, filters cross-sections by river name (e.g. from NazwaCieku)
        Useful when cross-section points don't have river name but we know it.

    Returns
    -------
    gpd.GeoDataFrame
        One row per unique newCrossID, with columns:
            - newCrossID
            - chainage_m     : distance from start of the line [m]
            - interp_x, interp_y : coordinates of intersection on centerline
            - intersection_point : shapely Point
            - geometry       : same as intersection_point (for plotting)
            + all original columns from crossSections (e.g. Z values via grouping)
    """
    
    # Step 1: Spatial filter - keep only cross-section points near the channel
    # Using a small buffer (e.g. 50-100 m) speeds up processing dramatically
    buffer_dist = 100.0  # meters - adjust based on your data
    channel_buffer = channel_line.buffer(buffer_dist)
    candidates = cross_sections_gdf[cross_sections_gdf.geometry.within(channel_buffer)].copy()
    
    if candidates.empty:
        print("Warning: No cross-section points found near the channel (within buffer).")
        return gpd.GeoDataFrame()

    # Step 2: Group points by newCrossID to treat each profile as one entity
    # We will use the centroid/mean position of all points in a cross-section
    # This is robust even if cross-sections are not perfectly perpendicular
    grouped = candidates.groupby(groupingField)
    
    results = []
    
    for cs_id, group in grouped:
        # Average location of all points in this cross-section
        # (more stable than taking just one point)
        points = group.geometry.tolist()
        centroid_x = np.mean([p.x for p in points])
        centroid_y = np.mean([p.y for p in points])
        approx_loc = Point(centroid_x, centroid_y)
        
        # Find closest point on the actual centerline
        nearest = nearest_points(channel_line, approx_loc)[0]
        
        # Compute distance along the line (chainage)
        dist_along = channel_line.project(nearest)
        
        results.append({
            "crossSectionID": cs_id,
            "chainage_m": dist_along,
            "interp_x": nearest.x,
            "interp_y": nearest.y,
            "intersection_point": nearest,
            "n_points": len(group),        # for QC
            "original_group": group        # keep full points if needed later
        })
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Create final GeoDataFrame with proper geometry column
    result_gdf = gpd.GeoDataFrame(
        df.drop(columns=["intersection_point", "original_group"]),
        geometry=df["intersection_point"],
        crs=cross_sections_gdf.crs
    )
    
    # Sort by chainage (upstream to downstream)
    result_gdf = result_gdf.sort_values("chainage_m").reset_index(drop=True)
    
    return result_gdf




# Nearest neighbor algorithm to sort points
def nearest_neighbor(points) -> list:
    '''
        
        nearest_neighbor(points) -> order
        points = [[x1,y1], [x2,y2], ..., [xn,yn]]

        returns sorting order for points
    
    '''


    unvisited = set(range(1, len(points)))  # Start with index 1, 0 is the starting point
    current = 0  # Start at the first point
    order = [current]  # List to store the sorted order
    
    while unvisited:
        # Calculate distances from the current point to all unvisited points
        distances = np.linalg.norm(points[list(unvisited)] - points[current], axis=1)
        next_point = list(unvisited)[np.argmin(distances)]  # Find the closest point
        order.append(next_point)
        unvisited.remove(next_point)
        current = next_point
    
    return order


def sortCrossSectionsGPD(pointTab: gpd.GeoDataFrame,featureIdField:str,geomField:str='geometry',stationField:str='station') -> gpd.GeoDataFrame:
    '''
    Sorts cross-sections stored in pointTab: geopandas.GeoDataFrame. Cross-sections points are identified using
    a field: featureIdField, x,y is taken from geometry: 'geometry' (assuming points)

    adds a new station field: stationField

        -> returns a new, sorted version of original table, preserving other fields


    Example of pointTab:

        index        riverCrossID                     geometry
        0      Nysa Luzycka : 197  POINT (218653.04 408384.17)
        1      Nysa Luzycka : 197  POINT (218654.05 408385.01)
        2      Nysa Luzycka : 197  POINT (218654.58 408386.03)
        3      Nysa Luzycka : 197  POINT (218654.03 408388.68)
        4      Nysa Luzycka : 197  POINT (218654.56 408390.96)
        ...                   ...                          ...
        19984           Wkra : 63  POINT (578748.32 563433.75)
        19985           Wkra : 63  POINT (578748.35 563432.76)
        19986           Wkra : 63  POINT (578748.35 563432.57)
        19987           Wkra : 63  POINT (578748.39 563431.23)
        19988           Wkra : 63  POINT (578748.53 563426.05)

    
    '''


    uniqueRiverCrossIdsPT = pointTab[featureIdField].unique()

    listOfCrossTables = []

    for idCR in uniqueRiverCrossIdsPT:
        crossMask = pointTab[featureIdField] == idCR
        crossTab = pointTab[crossMask]


        # sortuje po współrzędnych

        coords = [(point.x, point.y) for point in crossTab[geomField]]

        sorted_indices = nearest_neighbor(np.array(coords))
        # sorting:

        crossTabSorted = crossTab.iloc[sorted_indices] #.reset_index(drop=True)


        distances = crossTabSorted.geometry.distance(crossTabSorted.geometry.shift(1))
        distances.iloc[0]=0.0

        stations = distances.cumsum().to_numpy()


        # copy of tabel:

        crossTabSortedCopy = crossTabSorted.reset_index(drop=True)
        crossTabSortedCopy[stationField] = stations

        listOfCrossTables.append(crossTabSortedCopy)#crossTabSorted.reset_index(drop=True))


    # res

    return pd.concat (listOfCrossTables, ignore_index=True)


# import matplotlib.pyplot as plt
# import pandas as pd
# import geopandas as gpd
# from shapely.geometry import Point
# import numpy as np
# import uuid

class CrossSectionPlotter:
    def __init__(self, gdf, feature_id, geom_field, elev_field, station_field, banks_field):
        self.gdf = gdf
        self.feature_id = feature_id
        self.geom_field = geom_field
        self.elev_field = elev_field
        self.station_field = station_field
        self.banks_field = banks_field
        self.unique_features = sorted(gdf[feature_id].unique())
        self.current_index = 0
        self.problematic_features = []  # List to store problematic feature IDs
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.points = []  # Store digitized points
        # Ensure banks_field exists and is initialized with False
        if banks_field not in self.gdf.columns:
            self.gdf[banks_field] = False
        self.plot_cross_section()
        self.connect_events()
    
    def plot_cross_section(self):
        """Plot the cross-section for the current feature."""
        self.ax.clear()
        current_feature = self.unique_features[self.current_index]
        mask = self.gdf[self.feature_id] == current_feature
        cross_section = self.gdf[mask]
        
        # Plot station vs elevation
        self.ax.plot(cross_section[self.station_field], cross_section[self.elev_field], 'b-', label='Cross-section')
        self.ax.scatter(cross_section[self.station_field], cross_section[self.elev_field], color='blue', s=50)
        
        # Plot points marked as banks (True in banks_field)
        bank_points = cross_section[cross_section[self.banks_field]]
        if not bank_points.empty:
            self.ax.plot(bank_points[self.station_field], bank_points[self.elev_field], 'ro', label='Bank Points')
        
        # Plot digitized points if any
        if self.points:
            points_array = np.array(self.points)
            self.ax.scatter(points_array[:, 0], points_array[:, 1], color='green', s=100, label='Digitized Points')
        
        self.ax.set_xlabel('Station')
        self.ax.set_ylabel('Elevation (Z)')
        self.ax.set_title(f'Cross-section: {current_feature}')
        self.ax.legend()
        self.ax.grid(True)
        
        # Add keybinding explanation in the bottom-right corner
        keybind_text = (
            "Keybindings:\n"
            "← : Previous cross-section\n"
            "→ : Next cross-section\n"
            "m : Mark as problematic\n"
            "c : Clear bank points"
        )
        self.ax.text(
            0.98, 0.02, keybind_text,
            transform=self.ax.transAxes,
            fontsize=10, verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='black')
        )
        
        self.fig.canvas.draw()
    
    def find_closest_point(self, click_x, click_y, cross_section):
        """Find the index of the point in cross_section closest to the clicked point."""
        distances = np.sqrt(
            (cross_section[self.station_field] - click_x)**2 +
            (cross_section[self.elev_field] - click_y)**2
        )
        return distances.idxmin()
    
    def on_key(self, event):
        """Handle keyboard events to navigate cross-sections or perform actions."""
        current_feature = self.unique_features[self.current_index]
        mask = self.gdf[self.feature_id] == current_feature
        cross_section = self.gdf[mask]
        
        if event.key == 'right' and self.current_index < len(self.unique_features) - 1:
            self.current_index += 1
            self.points = []  # Clear digitized points when changing cross-section
            self.plot_cross_section()
        elif event.key == 'left' and self.current_index > 0:
            self.current_index -= 1
            self.points = []  # Clear digitized points when changing cross-section
            self.plot_cross_section()
        elif event.key == 'c':
            # Clear all bank points for the current cross-section
            self.gdf.loc[mask, self.banks_field] = False
            self.points = []  # Clear digitized points
            print(f"Cleared all bank points for cross-section: {current_feature}")
            self.plot_cross_section()
        elif event.key == 'm':
            # Save current featureId to problematic_features
            if current_feature not in self.problematic_features:
                self.problematic_features.append(current_feature)
                print(f"Marked cross-section as problematic: {current_feature}")
            else:
                print(f"Cross-section already marked as problematic: {current_feature}")
    
    def on_click(self, event):
        """Handle mouse click events to digitize points and update banks_field."""
        if event.inaxes != self.ax:
            return
        
        click_x, click_y = event.xdata, event.ydata
        self.points.append([click_x, click_y])
        print(f"Digitized point: ({click_x:.2f}, {click_y:.2f})")
        
        current_feature = self.unique_features[self.current_index]
        mask = self.gdf[self.feature_id] == current_feature
        cross_section = self.gdf[mask]
        
        # Find the closest point to the click
        closest_idx = self.find_closest_point(click_x, click_y, cross_section)
        
        # Update banks_field
        self.gdf.loc[closest_idx, self.banks_field] = True
        
        # Check if two or more points are True in banks_field
        bank_points = cross_section[cross_section[self.banks_field]]
        if bank_points[self.banks_field].sum() >= 2:
            # Find the former True point closest to the new True point
            new_point = self.gdf.loc[closest_idx, [self.station_field, self.elev_field]]
            bank_points = cross_section[cross_section[self.banks_field] & (cross_section.index != closest_idx)]
            distances = np.sqrt(
                (bank_points[self.station_field] - new_point[self.station_field])**2 +
                (bank_points[self.elev_field] - new_point[self.elev_field])**2
            )
            remove_idx = distances.idxmin()
            self.gdf.loc[remove_idx, self.banks_field] = False
            print(f"Removed former bank point at index {remove_idx}")
        
        self.plot_cross_section()
    
    def on_close(self, event):
        """Handle plot window close event."""
        print("Plot window closed. Digitized points:", self.points)
        print(f"Updated banks_field for {self.banks_field}:")
        print(self.gdf[[self.feature_id, self.station_field, self.elev_field, self.banks_field]])
        print("Problematic features:", self.problematic_features)
        plt.close(self.fig)
    
    def connect_events(self):
        """Connect Matplotlib event handlers."""
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('close_event', self.on_close)
    
    def show(self):
        """Display the plot."""
        plt.show()

# # Example usage with sample GeoDataFrame
# if __name__ == "__main__":
#     # Create sample GeoDataFrame
#     data = {
#         'Nazwa': ['Nysa Luzycka'] * 5,
#         'Nr_pkt': ['197.02', '197.01', '197.03', '197.04', '197.05'],
#         'Z': [123.30, 123.56, 121.41, 120.60, 120.48],
#         'Kod_pkt': ['1', None, 'ZWW', None, None],
#         'geometry': [Point(218653.04, 408384.17), Point(218652.65, 408383.5),
#                     Point(218654.05, 408385.01), Point(218654.58, 408386.03),
#                     Point(218654.03, 408388.68)],
#         'isBank': [False] * 5,
#         'IdCross': [197] * 5,
#         'OrderCross': ['02', '01', '03', '04', '05'],
#         'OrderCrNum': [2, 1, 3, 4, 5],
#         'riverCrossID': ['Nysa Luzycka : 197'] * 5,
#         'station': [0.0, 0.775242, 2.834392, 3.983870, 6.690344]
#     }
#     gdf = gpd.GeoDataFrame(data)
    
#     # Initialize plotter
#     plotter = CrossSectionPlotter(
#         gdf=gdf,
#         feature_id='riverCrossID',
#         geom_field='geometry',
#         elev_field='Z',
#         station_field='station',
#         banks_field='isBank'
#     )
    
#     # Show plot
#     plotter.show()


