"""2D heat-transfer pallet simulator and reefer transit simulator (ground truth).

All data generated here is synthetic. The 2D pallet model uses explicit finite
differences on a 15x15 grid with sub-stepping to satisfy the CFL stability
condition.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class ColdStorageStep:
    step: int
    time_h: float
    wall_temp_c: float       # Observable noisy wall/air sensor
    door_open: bool          # Observable door state
    true_core_c: float       # Ground-truth center of 2D pallet (hidden from estimator)
    true_mean_c: float       # Ground-truth mean pallet temperature


@dataclass
class ReeferStep:
    step: int
    time_h: float
    supply_air_c: float      # Observable noisy supply air sensor
    door_open: bool          # Observable door state
    true_core_c: float       # Ground-truth cargo core temperature
    true_event: str          # "NONE", "DOOR_OPEN", "SENSOR_FAULT", "COMPRESSOR_OFF"


def simulate_pallet_2d(
    hours: float = 8.0,
    dt_h: float = 0.25,
    grid_n: int = 15,
    seed: Optional[int] = 42,
    door_windows_h: Optional[list[tuple[float, float]]] = None,
    occlusion: float = 0.35,
    noise_std: float = 0.15,
    initial_core_c: float = 4.2,
    ambient_c: float = 28.0,
    return_final_grid: bool = False,
) -> tuple[list[ColdStorageStep], Optional[np.ndarray]]:
    """Simulate a 2D pallet cross-section using explicit finite differences.

    Parameters
    ----------
    hours : float
        Total simulation duration in hours.
    dt_h : float
        Reporting/observation step in hours (default 0.25 h = 15 min).
    grid_n : int
        Number of grid cells along each axis (grid_n x grid_n).
    seed : int | None
        Random seed for sensor noise.
    door_windows_h : list[tuple[float, float]] | None
        List of (start_h, end_h) intervals when the loading bay door is open.
        Defaults to [(1.5, 3.0)] if None.
    occlusion : float
        Airflow occlusion factor in [0, 1]. Higher means inner faces cool
        more slowly and trap heat.
    noise_std : float
        Standard deviation (C) of Gaussian noise on the wall sensor.
    """
    rng = np.random.default_rng(seed)
    if door_windows_h is None:
        door_windows_h = [(1.5, 3.0)]

    # Physical domain: 1.2 m x 1.2 m pallet cross-section
    length_m = 1.2
    dx = length_m / (grid_n - 1)
    # Effective thermal diffusivity (m^2/s) for packed produce/cartons
    alpha = 2.8e-5
    # CFL stability limit for 2D explicit Euler: alpha * dt / dx^2 <= 0.25
    dt_max_s = 0.20 * (dx * dx) / alpha
    dt_step_s = dt_h * 3600.0
    n_sub = max(1, int(np.ceil(dt_step_s / dt_max_s)))
    dt_sub_s = dt_step_s / n_sub

    grid = np.full((grid_n, grid_n), initial_core_c, dtype=np.float64)
    wall_air_c = 4.0
    steps: list[ColdStorageStep] = []
    n_steps = int(round(hours / dt_h))

    for s in range(1, n_steps + 1):
        t_h = s * dt_h
        door_open = any(start <= t_h <= end for start, end in door_windows_h)

        # Wall/room air temperature responds to door opening & evaporator
        target_air = 12.5 if door_open else 3.8
        air_rate = 0.45 if door_open else 0.35
        wall_air_c = wall_air_c + air_rate * (target_air - wall_air_c)

        # Convective boundary coupling (reduced by airflow occlusion)
        # When door is open, warm air infiltrates and heats the pallet exterior
        h_conv = (1.0 - 0.5 * occlusion) * (0.0018 if door_open else 0.0012)
        # Internal respiration + occluded heat buildup when door is open
        q_int = (0.00045 + 0.00055 * occlusion) if door_open else 0.00004

        for _ in range(n_sub):
            lap = np.zeros_like(grid)
            lap[1:-1, 1:-1] = (
                grid[:-2, 1:-1]
                + grid[2:, 1:-1]
                + grid[1:-1, :-2]
                + grid[1:-1, 2:]
                - 4.0 * grid[1:-1, 1:-1]
            ) / (dx * dx)

            grid[1:-1, 1:-1] += dt_sub_s * (alpha * lap[1:-1, 1:-1] + q_int)

            # Convective boundary conditions on all 4 edges
            for idx in (0, -1):
                grid[idx, :] += dt_sub_s * h_conv * (wall_air_c - grid[idx, :])
                grid[:, idx] += dt_sub_s * h_conv * (wall_air_c - grid[:, idx])

        # Slight warm infiltration bias from ambient when door is open
        if door_open:
            grid += 0.015 * (ambient_c - grid) * dt_h * (0.4 + 0.6 * occlusion)

        noisy_wall = float(wall_air_c + rng.normal(0.0, noise_std))
        mid = grid_n // 2
        steps.append(
            ColdStorageStep(
                step=s,
                time_h=round(t_h, 4),
                wall_temp_c=noisy_wall,
                door_open=door_open,
                true_core_c=float(grid[mid, mid]),
                true_mean_c=float(np.mean(grid)),
            )
        )

    return steps, (grid.copy() if return_final_grid else None)


def generate_cold_storage_scenarios(
    n_scenarios: int = 30,
    hours: float = 8.0,
    dt_h: float = 0.25,
    seed: int = 42,
) -> list[list[ColdStorageStep]]:
    """Generate randomized 2D cold-storage scenarios for training/evaluation."""
    rng = np.random.default_rng(seed)
    scenarios: list[list[ColdStorageStep]] = []
    for i in range(n_scenarios):
        n_doors = int(rng.integers(1, 3))
        windows: list[tuple[float, float]] = []
        for _ in range(n_doors):
            start = float(rng.uniform(0.5, hours - 2.0))
            dur = float(rng.uniform(0.5, 1.75))
            windows.append((start, min(hours, start + dur)))
        occlusion = float(rng.uniform(0.1, 0.7))
        init_core = float(rng.uniform(3.5, 5.2))
        ambient = float(rng.uniform(22.0, 38.0))
        steps, _ = simulate_pallet_2d(
            hours=hours,
            dt_h=dt_h,
            seed=int(rng.integers(0, 1_000_000)) + i,
            door_windows_h=windows,
            occlusion=occlusion,
            initial_core_c=init_core,
            ambient_c=ambient,
        )
        scenarios.append(steps)
    return scenarios


def simulate_reefer_transit(
    hours: float = 8.0,
    dt_h: float = 0.25,
    seed: Optional[int] = 42,
    door_windows_h: Optional[list[tuple[float, float]]] = None,
    compressor_off_after_h: Optional[float] = 5.0,
    sensor_fault_windows_h: Optional[list[tuple[float, float]]] = None,
    ambient_c: float = 40.0,
    noise_std: float = 0.15,
) -> list[ReeferStep]:
    """Simulate a reefer truck with distinct door, sensor-fault, and compressor-off events."""
    rng = np.random.default_rng(seed)
    if door_windows_h is None:
        door_windows_h = [(2.0, 2.5)]
    if sensor_fault_windows_h is None:
        sensor_fault_windows_h = [(3.5, 4.0)]

    supply_air_c = 4.0
    core_c = 4.4
    steps: list[ReeferStep] = []
    n_steps = int(round(hours / dt_h))

    for s in range(1, n_steps + 1):
        t_h = s * dt_h
        door_open = any(a <= t_h <= b for a, b in door_windows_h)
        sensor_fault = any(a <= t_h <= b for a, b in sensor_fault_windows_h)
        compressor_on = compressor_off_after_h is None or t_h < compressor_off_after_h

        if not compressor_on:
            supply_air_c += 0.18 * (ambient_c - supply_air_c) * dt_h * 2.5
        elif door_open:
            supply_air_c += 0.45 * (14.0 - supply_air_c) * dt_h * 3.0
        else:
            supply_air_c += 0.55 * (4.0 - supply_air_c) * dt_h * 3.0

        # Cargo core follows true supply air with thermal lag
        core_c += 0.18 * (supply_air_c - core_c) * dt_h * 2.0

        observed_air = supply_air_c + float(rng.normal(0.0, noise_std))
        if sensor_fault:
            # Sensor fault: sudden unphysical jump (+28C spike)
            observed_air += 28.0

        if sensor_fault:
            event = "SENSOR_FAULT"
        elif not compressor_on:
            event = "COMPRESSOR_OFF"
        elif door_open:
            event = "DOOR_OPEN"
        else:
            event = "NONE"

        steps.append(
            ReeferStep(
                step=s,
                time_h=round(t_h, 4),
                supply_air_c=float(observed_air),
                door_open=door_open,
                true_core_c=float(core_c),
                true_event=event,
            )
        )

    return steps
