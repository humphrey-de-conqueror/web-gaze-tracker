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
    """Leak-free GroupKFold PolyRidge (ETH-XGaze + linear delta-head + iris_dy) with 1€ Filter."""

    def __init__(
        self,
        alphas: Sequence[float] = (0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0),
        min_cutoff: float = 1.0,
        beta: float = 0.007,
    ) -> None:
        self._alphas = np.array(alphas, dtype=np.float64)
        self._gaze_scaler = StandardScaler()
        self._poly = PolynomialFeatures(degree=2, include_bias=False)
        self._iris_scaler = StandardScaler()
        self._model_x: Ridge | None = None
        self._model_y: Ridge | None = None
        self._base_head_yaw = 0.0
        self._base_head_pitch = 0.0
        self._y_center = 540.0
        self._y_gain = 1.0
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
        iris_dy: np.ndarray,
        fit: bool = False,
    ) -> np.ndarray:
        gaze = np.column_stack([gaze_yaw, gaze_pitch])
        if fit:
            gaze_poly = self._poly.fit_transform(self._gaze_scaler.fit_transform(gaze))
        else:
            gaze_poly = self._poly.transform(self._gaze_scaler.transform(gaze))

        # Centered head pose with fixed physical scale (avoids amplifying still-head jitter)
        d_hy = np.clip((head_yaw - self._base_head_yaw) / 10.0, -3.0, 3.0)
        d_hp = np.clip((head_pitch - self._base_head_pitch) / 10.0, -3.0, 3.0)

        iris_col = iris_dy.reshape(-1, 1)
        if fit:
            iris_scaled = self._iris_scaler.fit_transform(iris_col)
            # Floor variance so near-constant iris readings never explode
            if self._iris_scaler.scale_[0] < 1e-4:
                iris_scaled = np.zeros_like(iris_col)
        else:
            if self._iris_scaler.scale_[0] < 1e-4:
                iris_scaled = np.zeros_like(iris_col)
            else:
                iris_scaled = np.clip(self._iris_scaler.transform(iris_col), -3.0, 3.0)

        return np.column_stack([gaze_poly, d_hy * 0.25, d_hp * 0.25, iris_scaled[:, 0] * 0.25])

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
            np.array([(s.left_iris_dy + s.right_iris_dy) * 0.5 for s in samples], dtype=np.float64),
            fit=True,
        )
        y_x = np.array([s.target_x_px for s in samples], dtype=np.float64)
        y_y = np.array([s.target_y_px for s in samples], dtype=np.float64)

        groups = np.array([f"{round(s.target_x_px)}_{round(s.target_y_px)}" for s in samples])

        self.chosen_alpha_x = self._select_alpha(X, y_x, groups)
        # Prevent excessive Ridge shrinkage on Y from compressing top/bottom reach
        self.chosen_alpha_y = min(self._select_alpha(X, y_y, groups), 10.0)

        self._model_x = Ridge(alpha=self.chosen_alpha_x).fit(X, y_x)
        self._model_y = Ridge(alpha=self.chosen_alpha_y).fit(X, y_y)
        pred_y_tr = self._model_y.predict(X)
        self._y_center = float(np.mean(y_y))
        std_true = float(np.std(y_y))
        std_pred = float(np.std(pred_y_tr))
        self._y_gain = float(np.clip(std_true / max(std_pred, 1e-3), 1.0, 1.8))

        print(
            f"[calibrate] alpha_x={self.chosen_alpha_x} alpha_y={self.chosen_alpha_y} "
            f"| y_gain={self._y_gain:.2f} | head_y_coef=(hy={self._model_y.coef_[-3]:.1f}, hp={self._model_y.coef_[-2]:.1f}, iris={self._model_y.coef_[-1]:.1f})"
        )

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
            np.array([(left_iris_dy + right_iris_dy) * 0.5], dtype=np.float64),
            fit=False,
        )

        raw_x = float(self._model_x.predict(X)[0])
        raw_y_base = float(self._model_y.predict(X)[0])
        raw_y = self._y_center + (raw_y_base - self._y_center) * self._y_gain

        t_sec = timestamp_ms / 1000.0
        smooth_x = self._filter_x(raw_x, t_sec)
        smooth_y = self._filter_y(raw_y, t_sec)

        return GazePointDTO(x_px=smooth_x, y_px=smooth_y, timestamp_ms=timestamp_ms)
