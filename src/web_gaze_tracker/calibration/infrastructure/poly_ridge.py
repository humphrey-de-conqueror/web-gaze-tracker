from typing import Sequence
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from web_gaze_tracker.calibration.api.contracts import (
    CalibrationSampleDTO,
    GazePointDTO,
)
from web_gaze_tracker.calibration.entities.one_euro_filter import OneEuroFilter


class PolyRidgeCalibrator:
    """Leak-free GroupKFold PolyRidge (L2CS-Net + delta-head) with 1€ Filter."""

    def __init__(
        self,
        alphas: Sequence[float] = (0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0),
        min_cutoff: float = 1.0,
        beta: float = 0.007,
    ) -> None:
        self._alphas = np.array(alphas, dtype=np.float64)
        self._gaze_scaler = StandardScaler()
        self._poly = PolynomialFeatures(degree=2, include_bias=False)
        self._head_scaler = StandardScaler()
        self._model_x: Ridge | None = None
        self._model_y: Ridge | None = None
        self._base_head_yaw = 0.0
        self._base_head_pitch = 0.0
        self._filter_x = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._filter_y = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._is_fitted = False
        self.chosen_alpha_x: float | None = None
        self.chosen_alpha_y: float | None = None

    def _build_X(
        self,
        gaze_yaw: np.ndarray,
        gaze_pitch: np.ndarray,
        head_yaw: np.ndarray,
        head_pitch: np.ndarray,
        fit: bool = False,
    ) -> np.ndarray:
        gaze = np.column_stack([gaze_yaw, gaze_pitch])
        head = np.column_stack([
            head_yaw - self._base_head_yaw,
            head_pitch - self._base_head_pitch,
        ])
        if fit:
            gaze_poly = self._poly.fit_transform(self._gaze_scaler.fit_transform(gaze))
            head_scaled = self._head_scaler.fit_transform(head)
        else:
            gaze_poly = self._poly.transform(self._gaze_scaler.transform(gaze))
            head_scaled = self._head_scaler.transform(head)
        return np.hstack([gaze_poly, head_scaled])

    def _select_alpha(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
        unique_groups = np.unique(groups)
        n_splits = min(5, len(unique_groups))
        if n_splits < 2:
            return 2.0
        gkf = GroupKFold(n_splits=n_splits)
        best_alpha, best_mse = float(self._alphas[0]), float("inf")
        for alpha in self._alphas:
            mses = []
            for tr, va in gkf.split(X, y, groups):
                m = Ridge(alpha=float(alpha)).fit(X[tr], y[tr])
                mses.append(float(np.mean((m.predict(X[va]) - y[va]) ** 2)))
            mean_mse = float(np.mean(mses))
            if mean_mse < best_mse:
                best_mse = mean_mse
                best_alpha = float(alpha)
        return best_alpha

    def fit(self, samples: Sequence[CalibrationSampleDTO]) -> None:
        if len(samples) < 10:
            raise ValueError(f"Need at least 10 calibration samples, got {len(samples)}")

        self._base_head_yaw = float(np.median([s.head_yaw_deg for s in samples]))
        self._base_head_pitch = float(np.median([s.head_pitch_deg for s in samples]))

        X = self._build_X(
            np.array([s.gaze_yaw_deg for s in samples], dtype=np.float64),
            np.array([s.gaze_pitch_deg for s in samples], dtype=np.float64),
            np.array([s.head_yaw_deg for s in samples], dtype=np.float64),
            np.array([s.head_pitch_deg for s in samples], dtype=np.float64),
            fit=True,
        )
        y_x = np.array([s.target_x_px for s in samples], dtype=np.float64)
        y_y = np.array([s.target_y_px for s in samples], dtype=np.float64)

        # Group by target coordinate so duplicate pause frames never leak across CV folds
        groups = np.array([f"{round(s.target_x_px)}_{round(s.target_y_px)}" for s in samples])

        self.chosen_alpha_x = self._select_alpha(X, y_x, groups)
        self.chosen_alpha_y = self._select_alpha(X, y_y, groups)

        self._model_x = Ridge(alpha=self.chosen_alpha_x).fit(X, y_x)
        self._model_y = Ridge(alpha=self.chosen_alpha_y).fit(X, y_y)

        self._filter_x.reset()
        self._filter_y.reset()
        self._is_fitted = True

    def map_to_screen(
        self,
        gaze_yaw_deg: float,
        gaze_pitch_deg: float,
        head_yaw_deg: float,
        head_pitch_deg: float,
        head_roll_deg: float,
        face_distance_cm: float,
        timestamp_ms: float,
        left_iris_dx: float = 0.0,
        left_iris_dy: float = 0.0,
        right_iris_dx: float = 0.0,
        right_iris_dy: float = 0.0,
    ) -> GazePointDTO:
        if not self._is_fitted or self._model_x is None or self._model_y is None:
            raise RuntimeError("Calibrator must be fitted before mapping to screen.")

        X = self._build_X(
            np.array([gaze_yaw_deg], dtype=np.float64),
            np.array([gaze_pitch_deg], dtype=np.float64),
            np.array([head_yaw_deg], dtype=np.float64),
            np.array([head_pitch_deg], dtype=np.float64),
            fit=False,
        )

        raw_x = float(self._model_x.predict(X)[0])
        raw_y = float(self._model_y.predict(X)[0])

        t_sec = timestamp_ms / 1000.0
        smooth_x = self._filter_x(raw_x, t_sec)
        smooth_y = self._filter_y(raw_y, t_sec)

        return GazePointDTO(x_px=smooth_x, y_px=smooth_y, timestamp_ms=timestamp_ms)
