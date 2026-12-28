"""Core temperature estimators using only observable wall/door telemetry."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from pranachain.simulator import ColdStorageStep


class PhysicsBaselineEstimator:
    """Lumped-capacitance observer driven only by wall_temp_c and door_open."""

    def __init__(self, k_wall: float = 0.08, q_door: float = 0.28, init_core_c: float = 4.2):
        self.k_wall = k_wall
        self.q_door = q_door
        self.init_core_c = init_core_c

    def predict_series(self, steps: list[ColdStorageStep]) -> np.ndarray:
        preds = np.empty(len(steps), dtype=np.float64)
        core_est = self.init_core_c
        for i, st in enumerate(steps):
            core_est += self.k_wall * (st.wall_temp_c - core_est)
            if st.door_open:
                core_est += self.q_door
            preds[i] = core_est
        return preds


def build_features(steps: list[ColdStorageStep]) -> np.ndarray:
    """Build causal observable features from wall_temp_c and door_open only."""
    n = len(steps)
    walls = np.array([s.wall_temp_c for s in steps], dtype=np.float64)
    doors = np.array([1.0 if s.door_open else 0.0 for s in steps], dtype=np.float64)

    feats = np.zeros((n, 7), dtype=np.float64)
    for i in range(n):
        w_cur = walls[i]
        w_prev1 = walls[i - 1] if i >= 1 else w_cur
        w_prev2 = walls[i - 2] if i >= 2 else w_prev1
        w_mean4 = float(np.mean(walls[max(0, i - 3) : i + 1]))
        d_cur = doors[i]
        d_sum4 = float(np.sum(doors[max(0, i - 3) : i + 1]))
        d_cum = float(np.sum(doors[: i + 1]))
        feats[i] = [w_cur, w_prev1, w_prev2, w_mean4, d_cur, d_sum4, d_cum]
    return feats


class GradientBoostingCoreEstimator:
    """CPU-only HistGradientBoostingRegressor for pallet core temperature."""

    def __init__(self, random_state: int = 42):
        self.model = HistGradientBoostingRegressor(
            max_iter=120,
            max_depth=5,
            learning_rate=0.08,
            random_state=random_state,
        )

    def fit(self, scenarios: list[list[ColdStorageStep]]) -> "GradientBoostingCoreEstimator":
        X_list = [build_features(sc) for sc in scenarios]
        y_list = [np.array([s.true_core_c for s in sc], dtype=np.float64) for sc in scenarios]
        X = np.vstack(X_list)
        y = np.concatenate(y_list)
        self.model.fit(X, y)
        return self

    def predict_series(self, steps: list[ColdStorageStep]) -> np.ndarray:
        X = build_features(steps)
        return self.model.predict(X)
