import math

import geopandas as gpd
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree


def _route_tangent(route, distance):
    """Unit tangent of the route at a given distance along the line."""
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


def _line_tangent(line, distance):
    """Unit tangent of a line at a given distance along the line."""
    d0 = max(0.0, distance - 1.0)
    d1 = min(line.length, distance + 1.0)
    if d1 <= d0:
        d0 = max(0.0, distance - 0.5)
        d1 = min(line.length, distance + 0.5)

    p0 = line.interpolate(d0)
    p1 = line.interpolate(d1)
    tx = p1.x - p0.x
    ty = p1.y - p0.y
    norm = math.hypot(tx, ty)
    if norm < 1e-9:
        return 1.0, 0.0
    return tx / norm, ty / norm


def _angle_degrees(v1, v2):
    dot = abs(v1[0] * v2[0] + v1[1] * v2[1])
    dot = min(1.0, max(-1.0, dot))
    return math.degrees(math.acos(dot))


def _classify_side(route_tangent, route_point, bank_point):
    """Return 'left' or 'right' relative to the downstream route direction."""
    tx, ty = route_tangent
    vx = bank_point.x - route_point.x
    vy = bank_point.y - route_point.y
    cross = tx * vy - ty * vx
    return "left" if cross > 0 else "right"


def _smooth_values(values, window):
    values = np.asarray(values, dtype=float)
    if len(values) < 3 or window < 3:
        return values

    window = min(int(window), len(values))
    if window % 2 == 0:
        window -= 1
    if window < 3:
        return values

    kernel = np.ones(window, dtype=float) / window
    smoothed = np.convolve(values, kernel, mode="same")
    half = window // 2
    for i in range(half):
        smoothed[i] = np.mean(values[: i + half + 1])
        smoothed[-(i + 1)] = np.mean(values[-(i + half + 1) :])
    return smoothed


def _limit_step(values, max_step):
    values = np.asarray(values, dtype=float)
    for i in range(1, len(values)):
        delta = values[i] - values[i - 1]
        if abs(delta) > max_step:
            values[i] = values[i - 1] + np.sign(delta) * max_step
    return values


def _smooth_coords_along_profile(points, window=9, preserve=2):
    if len(points) < preserve * 2 + 1:
        return points

    arr = np.asarray(points, dtype=float)
    x = _smooth_values(arr[:, 0], window)
    y = _smooth_values(arr[:, 1], window)
    x[:preserve] = arr[:preserve, 0]
    y[:preserve] = arr[:preserve, 1]
    x[-preserve:] = arr[-preserve:, 0]
    y[-preserve:] = arr[-preserve:, 1]
    return list(zip(x, y))


def _offset_at_station(route, station, point):
    route_point = route.interpolate(station)
    tx, ty = _route_tangent(route, station)
    nx, ny = -ty, tx
    vx = point[0] - route_point.x
    vy = point[1] - route_point.y
    return abs(vx * nx + vy * ny)


def _point_from_offset(route, station, offset, side):
    route_point = route.interpolate(station)
    tx, ty = _route_tangent(route, station)
    nx, ny = -ty, tx
    sign = 1.0 if side == "left" else -1.0
    return (
        route_point.x + sign * nx * offset,
        route_point.y + sign * ny * offset,
    )


def _iter_breakline_points(breakline, step=5.0):
    """Yield (point, distance_along_line) samples from a breakline."""
    if breakline is None or breakline.is_empty or breakline.length < 1e-6:
        return

    yield breakline.interpolate(0.0), 0.0
    d = step
    while d < breakline.length:
        yield breakline.interpolate(d), d
        d += step
    if breakline.length > 0:
        yield breakline.interpolate(breakline.length), breakline.length


def _collect_parallel_bank_candidates(
    route,
    nearby_breaklines,
    parallel_deviation_deg=30.0,
    along_step=5.0,
    max_bank_dist=40.0,
    bank_sample_step=5.0,
):
    """Collect bank points that are close to the route and approximately parallel."""
    candidates = {"left": [], "right": []}

    for breakline in nearby_breaklines:
        for bank_point, bank_s in _iter_breakline_points(breakline, step=bank_sample_step):
            dist = bank_point.distance(route)
            if dist > max_bank_dist:
                continue

            s = route.project(bank_point)
            route_point = route.interpolate(s)
            route_tangent = _route_tangent(route, s)
            bank_tangent = _line_tangent(breakline, bank_s)
            if _angle_degrees(route_tangent, bank_tangent) > parallel_deviation_deg:
                continue

            side = _classify_side(route_tangent, route_point, bank_point)
            candidates[side].append((s, dist, (bank_point.x, bank_point.y)))

    return candidates


def _select_bank_profile(route, candidates, along_step=5.0, fallback_half_width=8.0):
    """Pick the closest parallel bank point in each along-route bin."""
    stations = np.arange(0.0, route.length + along_step, along_step)
    if stations[-1] < route.length:
        stations = np.append(stations, route.length)

    left_points = []
    right_points = []

    for s in stations:
        route_point = route.interpolate(s)
        route_tangent = _route_tangent(route, s)
        tx, ty = route_tangent
        nx, ny = -ty, tx

        for side, points, collected in (
            ("left", left_points, candidates["left"]),
            ("right", right_points, candidates["right"]),
        ):
            in_bin = [item for item in collected if abs(item[0] - s) <= along_step]
            if in_bin:
                best = min(in_bin, key=lambda item: item[1])
                points.append(best[2])
            else:
                sign = 1.0 if side == "left" else -1.0
                points.append(
                    (
                        route_point.x + sign * nx * fallback_half_width,
                        route_point.y + sign * ny * fallback_half_width,
                    )
                )

    return stations, left_points, right_points


def _smooth_bank_profiles(
    route,
    stations,
    left_points,
    right_points,
    smooth_window=11,
    dense_step=2.5,
    fallback_half_width=8.0,
):
    """Smooth bank offsets along the route and rebuild a dense corridor profile."""
    left_raw = np.asarray(
        [_offset_at_station(route, s, point) for s, point in zip(stations, left_points)],
        dtype=float,
    )
    right_raw = np.asarray(
        [_offset_at_station(route, s, point) for s, point in zip(stations, right_points)],
        dtype=float,
    )

    station_step = float(np.median(np.diff(stations))) if len(stations) > 1 else 5.0
    max_step = max(0.35, station_step * 0.22)

    left_offsets = _limit_step(left_raw, max_step * 1.5)
    right_offsets = _limit_step(right_raw, max_step * 1.5)
    left_offsets = _smooth_values(left_offsets, smooth_window)
    right_offsets = _smooth_values(right_offsets, smooth_window)
    left_offsets = _limit_step(left_offsets, max_step)
    right_offsets = _limit_step(right_offsets, max_step)

    floor = fallback_half_width * 0.5
    left_offsets = np.maximum(left_offsets, np.maximum(left_raw * 0.92, floor))
    right_offsets = np.maximum(right_offsets, np.maximum(right_raw * 0.92, floor))

    dense_stations = np.arange(0.0, route.length + dense_step, dense_step)
    if dense_stations[-1] < route.length:
        dense_stations = np.append(dense_stations, route.length)

    dense_left = np.interp(dense_stations, stations, left_offsets)
    dense_right = np.interp(dense_stations, stations, right_offsets)

    left_smooth = [
        _point_from_offset(route, s, offset, "left")
        for s, offset in zip(dense_stations, dense_left)
    ]
    right_smooth = [
        _point_from_offset(route, s, offset, "right")
        for s, offset in zip(dense_stations, dense_right)
    ]

    left_smooth = _smooth_coords_along_profile(left_smooth, window=9)
    right_smooth = _smooth_coords_along_profile(right_smooth, window=9)
    left_smooth = _smooth_coords_along_profile(left_smooth, window=5)
    right_smooth = _smooth_coords_along_profile(right_smooth, window=5)

    return left_smooth, right_smooth


def _largest_polygon(geometry):
    if geometry.geom_type == "Polygon":
        return geometry
    if geometry.geom_type == "MultiPolygon":
        return max(geometry.geoms, key=lambda geom: geom.area)
    if geometry.geom_type == "GeometryCollection":
        polygons = [
            geom
            for geom in geometry.geoms
            if geom.geom_type in ("Polygon", "MultiPolygon")
        ]
        if not polygons:
            return None
        return _largest_polygon(max(polygons, key=lambda geom: geom.area))
    return None


def _polish_polygon(polygon, route=None):
    """Apply minimal topology cleanup to the corridor polygon."""
    if polygon is None or polygon.is_empty:
        return None

    needs_fix = not polygon.is_valid
    if polygon.geom_type == "Polygon" and not polygon.exterior.is_simple:
        needs_fix = True

    if needs_fix:
        polygon = polygon.buffer(0)
        polygon = _largest_polygon(polygon)
        if polygon is None or polygon.is_empty:
            return None

    if route is not None and not route.is_empty:
        if not polygon.covers(route.buffer(0.05)):
            expanded = polygon.union(route.buffer(0.5))
            expanded = _largest_polygon(expanded.buffer(0))
            if expanded is not None and not expanded.is_empty:
                polygon = expanded

    if polygon is None or polygon.is_empty:
        return None
    return polygon


def _polygon_from_banks(left_points, right_points, route=None):
    """Build a corridor polygon from smoothed bank profiles."""
    if len(left_points) < 2 or len(right_points) < 2:
        return None

    n = min(len(left_points), len(right_points))
    ring = list(left_points[:n])
    ring.extend(reversed(right_points[:n]))
    if ring[0] != ring[-1]:
        ring.append(ring[0])

    return _polish_polygon(Polygon(ring), route=route)


def _nearby_breaklines(route, breaklines_gdf, breakline_tree, search_dist):
    route_buffer = route.buffer(search_dist)
    idx = breakline_tree.query(route_buffer)
    if len(idx) == 0:
        return []
    return [
        breaklines_gdf.geometry.iloc[i]
        for i in idx
        if breaklines_gdf.geometry.iloc[i].intersects(route_buffer)
    ]


def _inbank_polygon_for_route(
    route,
    breaklines_gdf,
    breakline_tree,
    search_dist=80.0,
    parallel_deviation_deg=30.0,
    along_step=5.0,
    max_bank_dist=40.0,
    bank_sample_step=5.0,
    smooth_window=15,
    dense_step=2.5,
    fallback_half_width=8.0,
):
    nearby = _nearby_breaklines(route, breaklines_gdf, breakline_tree, search_dist)
    candidates = _collect_parallel_bank_candidates(
        route,
        nearby,
        parallel_deviation_deg=parallel_deviation_deg,
        along_step=along_step,
        max_bank_dist=max_bank_dist,
        bank_sample_step=bank_sample_step,
    )
    stations, left_points, right_points = _select_bank_profile(
        route,
        candidates,
        along_step=along_step,
        fallback_half_width=fallback_half_width,
    )
    left_points, right_points = _smooth_bank_profiles(
        route,
        stations,
        left_points,
        right_points,
        smooth_window=smooth_window,
        dense_step=dense_step,
        fallback_half_width=fallback_half_width,
    )
    return _polygon_from_banks(left_points, right_points, route=route)


def find_in_bank_regions(
    routes_gdf,
    breaklines_gdf,
    src_fid_field="route_id",
    search_dist=80.0,
    parallel_deviation_deg=30.0,
    along_step=5.0,
    max_bank_dist=40.0,
    bank_sample_step=5.0,
    smooth_window=15,
    dense_step=2.5,
):
    """
    Build the smallest in-bank polygon for each route line.

    Polygons are formed from the closest left and right bank breakline points
    that are approximately parallel to the route. Bank offsets are smoothed
    along the route to produce continuous boundaries. Each output feature keeps
    the route identifier in `src_fid` for joining back to the input routes.
    """
    if routes_gdf.empty:
        return gpd.GeoDataFrame(columns=["src_fid", "geometry"], crs=routes_gdf.crs)

    if src_fid_field not in routes_gdf.columns:
        routes_gdf = routes_gdf.copy()
        routes_gdf[src_fid_field] = routes_gdf.index

    breakline_tree = STRtree(breaklines_gdf.geometry.values)

    records = []
    for _, row in routes_gdf.iterrows():
        route = row.geometry
        if route is None or route.is_empty:
            continue

        polygon = _inbank_polygon_for_route(
            route,
            breaklines_gdf,
            breakline_tree,
            search_dist=search_dist,
            parallel_deviation_deg=parallel_deviation_deg,
            along_step=along_step,
            max_bank_dist=max_bank_dist,
            bank_sample_step=bank_sample_step,
            smooth_window=smooth_window,
            dense_step=dense_step,
        )
        if polygon is None:
            continue

        records.append(
            {
                "src_fid": row[src_fid_field],
                "geometry": polygon,
            }
        )

    if not records:
        return gpd.GeoDataFrame(columns=["src_fid", "geometry"], crs=routes_gdf.crs)

    return gpd.GeoDataFrame(records, crs=routes_gdf.crs)