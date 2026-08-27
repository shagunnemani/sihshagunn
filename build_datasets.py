import json
import os
import numpy as np
import rasterio
from rasterio.transform import from_bounds

DAMS = {
    "morbi": {
        "bbox": [22.65, 70.75, 22.85, 70.95],
        "center": [22.7567, 70.8653],
        "name": "Morbi Valley Dam",
    },
    "dam_2": {
        "bbox": [31.35, 76.30, 31.55, 76.50],
        "center": [31.412, 76.435],
        "name": "Bhakra Region Reservoir",
    },
    "dam_3": {
        "bbox": [21.50, 83.75, 21.70, 83.95],
        "center": [21.570, 83.870],
        "name": "Hirakud Complex Dam",
    },
}


def build_local_dataset(dam_id, config):
    folder = os.path.join("datasets", dam_id)
    os.makedirs(folder, exist_ok=True)
    south, west, north, east = config["bbox"]

    print(f"\n--- Generating Local Dataset for {dam_id} ---")

    # 1. Generate Valid Local dem.tif Array
    dem_path = os.path.join(folder, "dem.tif")
    rows, cols = 200, 200
    x = np.linspace(0, 10, cols)
    y = np.linspace(0, 10, rows)
    X, Y = np.meshgrid(x, y)

    # Unique terrain slopes for each dam location
    if dam_id == "morbi":
        elevation = 120.0 - (X * 2.5 + Y * 1.8) + np.sin(X) * 3.0
    elif dam_id == "dam_2":
        elevation = 250.0 - (X * 4.0 + Y * 3.0) + np.cos(Y) * 5.0
    else:
        elevation = 80.0 - (X * 1.2 + Y * 1.0) + np.sin(Y) * 2.0

    elevation = np.nan_to_num(elevation, nan=0.0).astype(np.float32)

    transform = from_bounds(west, south, east, north, cols, rows)
    with rasterio.open(
        dem_path,
        "w",
        driver="GTiff",
        height=rows,
        width=cols,
        count=1,
        dtype=elevation.dtype,
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(elevation, 1)
    print(f"[{dam_id}] Successfully generated: {dem_path}")

    # 2. Generate Valid Local osm.json Spatial File
    osm_path = os.path.join(folder, "osm.json")
    roads_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [round(west + 0.02, 4), round(south + 0.02, 4)],
                        [round(east - 0.02, 4), round(north - 0.02, 4)],
                    ],
                },
                "properties": {"edge_id": f"{dam_id}_arterial_road"},
            }
        ],
    }

    villages = [
        {
            "name": f"{config['name']} Town",
            "lat": round(config["center"][0], 4),
            "lon": round(config["center"][1], 4),
            "population": 22000,
        }
    ]

    shelters = [
        {
            "name": f"{dam_id.capitalize()} Relief Center",
            "lat": round(north - 0.03, 4),
            "lon": round(east - 0.03, 4),
        }
    ]

    osm_payload = {
        "roads_geojson": roads_geojson,
        "villages": villages,
        "shelters": shelters,
    }

    with open(osm_path, "w") as f:
        json.dump(osm_payload, f, indent=2)
    print(f"[{dam_id}] Successfully generated: {osm_path}")


if __name__ == "__main__":
    for dam_id, config in DAMS.items():
        build_local_dataset(dam_id, config)
    print("\n All 3 dam datasets created cleanly! Run `python main.py` now.")