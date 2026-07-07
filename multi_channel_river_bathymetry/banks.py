import math

import geopandas as gpd
from shapely.geometry import LineString, Point


def _route_tangent(route, distance):
    d0 = max(0.0, distance - 1.0)
    d1 = min(route.length, distance + 1.0)
    if d1 <= d0:
        d0 = max(0.0, distance - 0.5)
        d1 = min(route.length, distance + 0.5)

    p0 = route.interpolate(d0)
    p1 = route.interpolate(d1)
    tx = p1.x - p0.x
    ty = p1.y - p0.y
    norm = math.hypot(tx, ty)
    if norm < 1e-9:
        return 1.0, 0.0
    return tx / norm, ty / norm


def _classify_side(route, point):
    s = route.project(point)
    tx, ty = _route_tangent(route, s)
    proj = route.interpolate(s)
    vx = point.x - proj.x
    vy = point.y - proj.y
    cross = tx * vy - ty * vx
    return "left" if cross > 0 else "right"


def _ring_coords(polygon):
    return list(polygon.exterior.coords[:-1])


def _arc_indices(ring, i_start, i_end):
    n = len(ring)
    if i_start <= i_end:
        return list(range(i_start, i_end + 1))
    return list(range(i_start, n)) + list(range(0, i_end + 1))


def _coords_from_indices(ring, indices):
    return [ring[i] for i in indices]


def _trim_cap_vertices(coords, route, tol=0.05):
    """Remove upstream/downstream cap vertices that coincide with route ends."""
    if len(coords) < 2:
        return coords

    route_start = Point(route.coords[0])
    route_end = Point(route.coords[-1])
    trimmed = list(coords)

    while len(trimmed) > 2 and (
        Point(trimmed[0]).distance(route_start) <= tol
        or Point(trimmed[0]).distance(route_end) <= tol
    ):
        trimmed = trimmed[1:]

    while len(trimmed) > 2 and (
        Point(trimmed[-1]).distance(route_start) <= tol
        or Point(trimmed[-1]).distance(route_end) <= tol
    ):
        trimmed = trimmed[:-1]

    return trimmed


def _orient_upstream_to_downstream(route, coords):
    """Ensure bank line direction matches route flow from upstream to downstream."""
    if len(coords) < 2:
        return coords

    start_s = route.project(Point(coords[0]))
    end_s = route.project(Point(coords[-1]))
    if end_s < start_s:
        return list(reversed(coords))
    return coords


def _bank_line_from_chain(route, chain_coords):
    coords = _trim_cap_vertices(chain_coords, route)
    if len(coords) < 2:
        return None
    coords = _orient_upstream_to_downstream(route, coords)
    return LineString(coords)


def _extract_banks_for_region(polygon, route):
    ring = _ring_coords(polygon)
    if len(ring) < 4:
        return None, None

    route_start = Point(route.coords[0])
    route_end = Point(route.coords[-1])

    i_start = min(range(len(ring)), key=lambda i: Point(ring[i]).distance(route_start))
    i_end = min(range(len(ring)), key=lambda i: Point(ring[i]).distance(route_end))

    if i_start == i_end:
        return None, None

    chain_a = _coords_from_indices(ring, _arc_indices(ring, i_start, i_end))
    chain_b = _coords_from_indices(ring, _arc_indices(ring, i_end, i_start))

    bank_a = _bank_line_from_chain(route, chain_a)
    bank_b = _bank_line_from_chain(route, chain_b)
    if bank_a is None or bank_b is None:
        return None, None

    mid_a = bank_a.interpolate(0.5, normalized=True)
    side_a = _classify_side(route, mid_a)

    if side_a == "left":
        return bank_a, bank_b
    return bank_b, bank_a


def extract_banks_from_regions(
    regions_gdf,
    routes_gdf,
    src_fid_field="src_fid",
    route_id_field="route_id",
):
    """
    Extract left and right bank lines from in-bank region polygons.

    Upstream and downstream cap segments are removed using the matching route.
    Both banks are oriented from upstream to downstream.
    """
    if regions_gdf.empty:
        return gpd.GeoDataFrame(columns=["src_fid", "bank_type", "geometry"], crs=regions_gdf.crs)

    routes = routes_gdf.set_index(route_id_field)
    records = []

    for _, row in regions_gdf.iterrows():
        src_fid = row[src_fid_field]
        polygon = row.geometry
        if polygon is None or polygon.is_empty:
            continue
        if src_fid not in routes.index:
            continue

        route = routes.loc[src_fid, "geometry"]
        left_bank, right_bank = _extract_banks_for_region(polygon, route)
        if left_bank is None or right_bank is None:
            continue

        records.append({"src_fid": src_fid, "bank_type": "left", "geometry": left_bank})
        records.append({"src_fid": src_fid, "bank_type": "right", "geometry": right_bank})

    if not records:
        return gpd.GeoDataFrame(columns=["src_fid", "bank_type", "geometry"], crs=regions_gdf.crs)

    return gpd.GeoDataFrame(records, crs=regions_gdf.crs)