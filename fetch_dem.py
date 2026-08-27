import os
import numpy as np
import rasterio


def fetch_dem_dataset(dam_id: str = "morbi"):
    dem_path = os.path.join("datasets", dam_id, "dem.tif")

    if os.path.exists(dem_path):
        print(f"[DEM] Loading real/local satellite DEM for dam: {dam_id}")
        with rasterio.open(dem_path) as src:
            elevation_grid = src.read(1).astype(np.float64)
            bounds = [
                src.bounds.bottom,
                src.bounds.left,
                src.bounds.top,
                src.bounds.right,
            ]
            return elevation_grid, bounds, str(src.crs)

    print(
        f"[DEM Warning] No local dataset found at '{dem_path}'. Using fallback."
    )
    rows, cols = 200, 200
    x, y = np.linspace(0, 10, cols), np.linspace(0, 10, rows)
    X, Y = np.meshgrid(x, y)
    elevation_grid = 100.0 - (X * 2.0 + Y * 1.5) + np.sin(X) * 2.0
    return elevation_grid, [22.6, 70.7, 22.9, 71.0], "EPSG:4326"