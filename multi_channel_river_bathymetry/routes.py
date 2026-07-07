import os

import geopandas as gpd
import networkx as nx
from shapely.geometry import LineString


def _build_directed_graph(koryta_gdf):
    """Build a directed multigraph from channel centerlines (upstream to downstream)."""
    graph = nx.MultiDiGraph()

    for idx, row in koryta_gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue

        hydro_id = row["HydroID"] if "HydroID" in row else idx
        graph.add_edge(
            row["FromNode"],
            row["ToNode"],
            key=hydro_id,
            hydro_id=hydro_id,
            length=geom.length,
            geometry=geom,
        )

    return graph


def _get_upstream_terminals(graph):
    """Most upstream network endpoints (no incoming reaches)."""
    return [n for n in graph.nodes if graph.in_degree(n) == 0]


def _get_downstream_terminals(graph):
    """Most downstream network endpoints (no outgoing reaches)."""
    return [n for n in graph.nodes if graph.out_degree(n) == 0]


def _edge_geometry(edge_data):
    geom = edge_data["geometry"]
    if geom.geom_type == "MultiLineString":
        return max(geom.geoms, key=lambda g: g.length)
    return geom


def _edge_path_to_linestring(graph, edge_path):
    """Merge an explicit edge sequence into one continuous route."""
    coords = []
    for u, v, key in edge_path:
        edge_data = graph[u][v][key]
        line = _edge_geometry(edge_data)
        line_coords = list(line.coords)
        if coords:
            coords.extend(line_coords[1:])
        else:
            coords.extend(line_coords)

    if len(coords) < 2:
        return None
    return LineString(coords)


def _all_edge_paths(graph, source, target):
    """Enumerate all simple edge paths between nodes (captures parallel channels)."""
    paths = []

    def dfs(node, path, visited_edges):
        if node == target:
            paths.append(list(path))
            return

        for next_node in graph.successors(node):
            for key in graph[node][next_node]:
                edge_id = (node, next_node, key)
                if edge_id in visited_edges:
                    continue
                visited_edges.add(edge_id)
                path.append(edge_id)
                dfs(next_node, path, visited_edges)
                path.pop()
                visited_edges.remove(edge_id)

    dfs(source, [], set())
    return paths


def find_all_possible_routes(koryta_gdf):
    """
    Generate full continuous routes from upstream to downstream network ends.

    Channel centerlines are treated as directed reaches from upstream to downstream
    using FromNode and ToNode. Returns all unique full routes between the most
    upstream and most downstream terminals, including alternative paths through
    parallel channels in a multichannel network.
    """
    graph = _build_directed_graph(koryta_gdf)
    if graph.number_of_edges() == 0:
        return gpd.GeoDataFrame(geometry=[], crs=koryta_gdf.crs)

    upstream_terminals = _get_upstream_terminals(graph)
    downstream_terminals = _get_downstream_terminals(graph)
    candidate_routes = []

    for source in upstream_terminals:
        for target in downstream_terminals:
            if source == target:
                continue

            for edge_path in _all_edge_paths(graph, source, target):
                route = _edge_path_to_linestring(graph, edge_path)
                if route is not None:
                    candidate_routes.append((route, source, target))

    unique_routes = {}
    for route, source, target in candidate_routes:
        key = route.wkt
        if key not in unique_routes:
            unique_routes[key] = {
                "geometry": route,
                "from_node": source,
                "to_node": target,
                "length_m": route.length,
            }

    if not unique_routes:
        return gpd.GeoDataFrame(geometry=[], crs=koryta_gdf.crs)

    routes_gdf = gpd.GeoDataFrame(list(unique_routes.values()), crs=koryta_gdf.crs)
    routes_gdf = routes_gdf.sort_values("length_m", ascending=False).reset_index(drop=True)
    routes_gdf["route_id"] = range(len(routes_gdf))
    return routes_gdf


if __name__ == "__main__":
    input_gpkg = "gis/przekrojeNPN.gpkg"
    input_layer = "koryta"
    output_gpkg = "out_gis/developmentShapes.gpkg"
    output_layer = "all_possible_paths"

    koryta = gpd.read_file(input_gpkg, layer=input_layer)
    routes_gdf = find_all_possible_routes(koryta)

    os.makedirs(os.path.dirname(output_gpkg), exist_ok=True)
    routes_gdf.to_file(output_gpkg, layer=output_layer, driver="GPKG")

    print(f"Saved {len(routes_gdf)} routes to {output_gpkg} ({output_layer})")