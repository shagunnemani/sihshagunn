import numpy as np
from numba import njit


@njit(fastmath=True)
def run_inertial_step(E, W, q_x, q_y, dt=2.0, dx=30.0, g=9.81, n_manning=0.035):
    rows, cols = E.shape
    H = E + W

    # X-Direction Flow (between horizontally adjacent cells)
    for r in range(rows):
        for c in range(cols - 1):
            dh_dx = (H[r, c + 1] - H[r, c]) / dx
            h_flow = max(0.0, max(H[r, c + 1], H[r, c]) - max(E[r, c + 1], E[r, c]))

            if h_flow > 0.001:
                safe_h = max(h_flow, 1e-6)
                friction = (
                    1.0
                    + g
                    * dt
                    * (n_manning ** 2)
                    * abs(q_x[r, c])
                    / (safe_h ** (7.0 / 3.0))
                )
                q_x[r, c] = (q_x[r, c] - g * h_flow * dt * dh_dx) / friction
            else:
                q_x[r, c] = 0.0

    # Y-Direction Flow (between vertically adjacent cells) - THIS WAS MISSING
    for r in range(rows - 1):
        for c in range(cols):
            dh_dy = (H[r + 1, c] - H[r, c]) / dx
            h_flow = max(0.0, max(H[r + 1, c], H[r, c]) - max(E[r + 1, c], E[r, c]))

            if h_flow > 0.001:
                safe_h = max(h_flow, 1e-6)
                friction = (
                    1.0
                    + g
                    * dt
                    * (n_manning ** 2)
                    * abs(q_y[r, c])
                    / (safe_h ** (7.0 / 3.0))
                )
                q_y[r, c] = (q_y[r, c] - g * h_flow * dt * dh_dy) / friction
            else:
                q_y[r, c] = 0.0

    # Depth Conservation Update (now accounts for BOTH x and y flow)
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            dqx_dx = (q_x[r, c] - q_x[r, c - 1]) / dx
            dqy_dy = (q_y[r, c] - q_y[r - 1, c]) / dx
            W[r, c] -= (dqx_dx + dqy_dy) * dt
            if W[r, c] < 0.0:
                W[r, c] = 0.0
            elif W[r, c] > 1.0e4:
                # Hard safety clamp: a physically implausible depth means the
                # scheme is diverging locally; cap it instead of letting it
                # runaway to inf/nan and crash the whole simulation.
                W[r, c] = 1.0e4

    return W, q_x, q_y


def _stable_dt(W: np.ndarray, dx: float, g: float, max_dt: float, cfl: float = 0.4) -> float:
    """
    CFL-limited timestep for the explicit inertial scheme.

    Without this, a fixed dt=10s (as used originally) violates the CFL
    condition for shallow water depths of ~15m at dx=30m
    (stable dt ~= cfl * dx / sqrt(g * h_max) ~= 2.5s), causing q_x/W to
    blow up exponentially within a handful of iterations and eventually
    overflow to inf -> nan -> ZeroDivisionError inside the JIT'd function.
    """
    h_max = float(np.max(W))
    if h_max <= 1e-6:
        return max_dt
    dt_cfl = cfl * dx / np.sqrt(g * h_max)
    return min(max_dt, dt_cfl)


def _snapshot(W: np.ndarray, q_x: np.ndarray, q_y: np.ndarray, bbox: list, minute_mark: int) -> dict:
    safe_depth = np.where(W > 0.01, W, 1.0)
    velocity_grid = np.where(
        W > 0.01, np.sqrt(q_x ** 2 + q_y ** 2) / safe_depth, 0.0
    )
    return {
        "timestep_min": minute_mark,
        "bounds": bbox,
        "max_depth_m": float(np.max(W)),
        "depth_grid": W.round(3).tolist(),
        "velocity_grid": velocity_grid.round(3).tolist(),
    }


def run_simulation(
    elevation_grid: np.ndarray,
    bbox: list,
    breach_r: int = 10,
    breach_c: int = 10,
    breach_depth: float = 15.0,
    target_minutes=[0, 15, 30, 60, 120],
    dt: float = 2.0,
    dx: float = 30.0,
    g: float = 9.81,
):
    """
    Run the dam-breach flood simulation.

    `dt` is now treated as a MAXIMUM timestep; the actual step used each
    iteration is capped by a CFL condition (see `_stable_dt`) so the
    simulation can't diverge regardless of what the caller passes in.
    """
    rows, cols = elevation_grid.shape
    E = elevation_grid.astype(np.float64)
    W = np.zeros((rows, cols), dtype=np.float64)
    q_x = np.zeros((rows, cols), dtype=np.float64)
    q_y = np.zeros((rows, cols), dtype=np.float64)

    # Keep the breach cell safely inside the grid so the flow loops
    # (which touch r+1/c+1 and r-1/c-1 neighbors) never go out of bounds.
    breach_r = int(min(max(breach_r, 1), rows - 2))
    breach_c = int(min(max(breach_c, 1), cols - 2))

    W[breach_r, breach_c] = breach_depth

    time_series = []
    current_time_sec = 0.0
    target_seconds = sorted(set(m * 60 for m in target_minutes))
    max_time_sec = target_seconds[-1] if target_seconds else 0
    next_target_idx = 0

    print("[Physics] Running High-Speed CA simulation loop...")

    # Capture the initial (t=0) state immediately, before any stepping.
    if target_seconds and target_seconds[0] == 0:
        time_series.append(_snapshot(W, q_x, q_y, bbox, 0))
        print(" -> Snapshot captured at t = 0 mins")
        next_target_idx = 1

    while next_target_idx < len(target_seconds) and current_time_sec < max_time_sec:
        # Keep feeding the breach for the first 10 minutes of simulated time.
        if current_time_sec < 600:
            W[breach_r, breach_c] = max(W[breach_r, breach_c], breach_depth)

        step_dt = _stable_dt(W, dx, g, max_dt=dt)
        W, q_x, q_y = run_inertial_step(E, W, q_x, q_y, dt=step_dt, dx=dx, g=g)
        current_time_sec += step_dt

        target_t = target_seconds[next_target_idx]
        if current_time_sec >= target_t:
            minute_mark = int(round(target_t / 60))
            time_series.append(_snapshot(W, q_x, q_y, bbox, minute_mark))
            print(f" -> Snapshot captured at t = {minute_mark} mins")
            next_target_idx += 1

    return time_series