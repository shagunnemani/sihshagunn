from fastapi import FastAPI, HTTPException
import numpy as np
from pydantic import BaseModel

from fetch_dem import fetch_dem_dataset
from fetch_osm import fetch_osm_dataset
from physics_engine import run_inertial_step, run_simulation

app = FastAPI(title="AquaSentinel Domain 1 Engine")


@app.on_event("startup")
def warmup_numba():
    print("[Startup] Warming up Numba JIT compiler...")
    dummy = np.zeros((10, 10), dtype=np.float64)
    run_inertial_step(dummy, dummy, dummy, dummy, dt=1.0)
    print("[Startup] Numba ready! Dataset mode active.")


class SimulationRequest(BaseModel):
    dam_id: str = "morbi"
    breach_width_m: float = 100.0
    volume_m3: float = 1e8


@app.post("/simulate")
def simulate_dam_breach(request: SimulationRequest):
    try:
        elevation_grid, bbox, crs = fetch_dem_dataset(dam_id=request.dam_id)
        roads_geojson, villages, shelters = fetch_osm_dataset(
            dam_id=request.dam_id, bbox=bbox
        )

        flood_timeseries = run_simulation(
            elevation_grid=elevation_grid,
            bbox=bbox,
            breach_r=10,
            breach_c=10,
            breach_depth=15.0,
            target_minutes=[0, 15, 30, 60, 120],
            dt=2.0,  # max timestep - the engine internally shrinks this
            dx=30.0,  # further under a CFL condition to stay numerically stable
        )

        return {
            "status": "success",
            "dam_selected": request.dam_id,
            "grid_metadata": {
                "rows": elevation_grid.shape[0],
                "cols": elevation_grid.shape[1],
                "cell_size_m": 30.0,
                "bbox": bbox,
                "crs": crs,
            },
            "villages": villages,
            "shelters": shelters,
            "roads_geojson": roads_geojson,
            "flood_timeseries": flood_timeseries,
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Simulation Engine Error: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)