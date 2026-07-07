"""Create a small synthetic multichannel dataset for testing (no project data)."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point

CRS = "EPSG:32633"
ORIGIN_X = 500_000.0
ORIGIN_Y = 5_500_000.0
CELL_SIZE = 2.0
N_COLS = 200
N_ROWS = 100
SURFACE_ELEVATION = 100.0
CHANNEL_DEPTH = 3.0


def _channel_reaches():
    """Two parallel upstream reaches that merge downstream."""
    return [
        {
            "HydroID": 1,
            "FromNode": 1,
            "ToNode": 2,
            "geometry": LineString([(ORIGIN_X + 50, ORIGIN_Y + 80), (ORIGIN_X + 180, ORIGIN_Y + 80)]),
        },
        {
            "HydroID": 2,
            "FromNode": 1,
            "ToNode": 3,
            "geometry": LineString([(ORIGIN_X + 50, ORIGIN_Y + 60), (ORIGIN_X + 180, ORIGIN_Y + 60)]),
        },
        {
            "HydroID": 3,
            "FromNode": 2,
            "ToNode": 4,
            "geometry": LineString([(ORIGIN_X + 180, ORIGIN_Y + 80), (ORIGIN_X + 320, ORIGIN_Y + 40)]),
        },
        {
            "HydroID": 4,
            "FromNode": 3,
            "ToNode": 4,
            "geometry": LineString([(ORIGIN_X + 180, ORIGIN_Y + 60), (ORIGIN_X + 320, ORIGIN_Y + 40)]),
        },
    ]


def _offset_line(line, offset):
    return LineString(
        [(x, y + offset) for x, y in line.coords]
    )


def _breaklines_for_reaches(reaches):
    records = []
    for reach in reaches:
        line = reach["geometry"]
        records.append({"geometry": _offset_line(line, 8.0)})
        records.append({"geometry": _offset_line(line, -8.0)})
    return records


def _cross_section_points(reaches):
    records = []
    xs_id = 1
    for reach in reaches:
        line = reach["geometry"]
        for dist in np.arange(20.0, line.length - 10.0, 40.0):
            center = line.interpolate(dist)
            for lateral in (-6.0, -2.0, 2.0, 6.0):
                records.append(
                    {
                        "xs_id": xs_id,
                        "Z": SURFACE_ELEVATION - CHANNEL_DEPTH + abs(lateral) * 0.05,
                        "geometry": Point(center.x, center.y + lateral),
                    }
                )
            xs_id += 1
    return records


def _write_dtm(path):
    transform = from_origin(ORIGIN_X, ORIGIN_Y + N_ROWS * CELL_SIZE, CELL_SIZE, CELL_SIZE)
    elevation = np.full((N_ROWS, N_COLS), SURFACE_ELEVATION, dtype=np.float32)

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=N_ROWS,
        width=N_COLS,
        count=1,
        dtype="float32",
        crs=CRS,
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(elevation, 1)


def create_synthetic_gpkg(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reaches = _channel_reaches()
    koryta = gpd.GeoDataFrame(reaches, crs=CRS)
    breaklines = gpd.GeoDataFrame(_breaklines_for_reaches(reaches), crs=CRS)
    cross_sections = gpd.GeoDataFrame(_cross_section_points(reaches), crs=CRS)

    gpkg_path = output_dir / "synthetic_input.gpkg"
    koryta.to_file(gpkg_path, layer="koryta", driver="GPKG")
    breaklines.to_file(gpkg_path, layer="breaklines", driver="GPKG")
    cross_sections.to_file(gpkg_path, layer="cross_sections", driver="GPKG")

    dtm_path = output_dir / "synthetic_dtm.tif"
    _write_dtm(dtm_path)

    return gpkg_path, dtm_path


if __name__ == "__main__":
    gpkg, dtm = create_synthetic_gpkg(Path(__file__).resolve().parent / "data")
    print(f"Created {gpkg}")
    print(f"Created {dtm}")