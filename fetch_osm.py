import json
import os


def fetch_osm_dataset(dam_id: str = "morbi", bbox: list = None):
    osm_path = os.path.join("datasets", dam_id, "osm.json")

    if os.path.exists(osm_path):
        print(f"[OSM] Loading real/local spatial dataset for dam: {dam_id}")
        with open(osm_path, "r") as f:
            data = json.load(f)
            return (
                data.get("roads_geojson", {}),
                data.get("villages", []),
                data.get("shelters", []),
            )

    print(
        f"[OSM Warning] No dataset found at '{osm_path}'. Using local structured fallback."
    )
    south, west, north, east = (
        bbox[0] if bbox else 22.6,
        bbox[1] if bbox else 70.7,
        bbox[2] if bbox else 22.9,
        bbox[3] if bbox else 71.0,
    )

    roads_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [round(west + 0.05, 4), round(south + 0.05, 4)],
                        [round(east - 0.05, 4), round(north - 0.05, 4)],
                    ],
                },
                "properties": {"edge_id": "main_road_1"},
            }
        ],
    }
    villages = [
        {
            "name": f"{dam_id.capitalize()} Town Centre",
            "lat": round((south + north) / 2, 4),
            "lon": round((west + east) / 2, 4),
            "population": 15000,
        }
    ]
    shelters = [
        {
            "name": "Central High School Shelter",
            "lat": round(north - 0.02, 4),
            "lon": round(east - 0.02, 4),
        }
    ]

    return roads_geojson, villages, shelters