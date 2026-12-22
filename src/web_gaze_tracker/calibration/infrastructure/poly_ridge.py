from typing import Sequence
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from web_gaze_tracker.calibration.api.contracts import (
    CalibrationSampleDTO,
    GazePointDTO,
)
from web_gaze_tracker.calibration.entities.one_euro_filter import OneEuroFilter


class PolyRidgeCalibrator:
    """Quadratic gaze mapping (RidgeCV) + linear delta-head compensation + 1€ Filter."""

    def __init__(
        self,
        alphas: Sequence[float] = (0.5, 1.0, 2.0, 5.0, 10.0),
        min_cutoff: float = 1.0,
        beta: float = 0.007,
    ) -> None:
        self._alphas = np.array(alphas, dtype=np.float64)
        self._gaze_scaler = StandardScaler()
        self._poly = PolynomialFeatures(degree=2, include_bias=False)
        self._head_scaler = StandardScaler()
        self._model_x = RidgeCV(alphas=self._alphas)
        self._model_y = RidgeCV(alphas=self._alphas)
        self._base_head_yaw = 0.0
        self._base_head_pitch = 0.0
        self._filter_x = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._filter_y = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._is_fitted = False
        self.chosen_alpha_x: float | None = None
        self.chosen_alpha_y: float | None = None

    def fit(self, samples: Sequence[CalibrationSampleDTO]) -> None:
        if len(samples) < 6:
            raise ValueError(f"Need at least 6 calibration samples, got {len(samples)}")

        # Reference head pose during calibration
        self._base_head_yaw = float(np.median([s.head_yaw_deg for s in samples]))
        self._base_head_pitch = float(np.median([s.head_pitch_deg for s in samples]))

        gaze_X = np.array([[s.gaze_yaw_deg, s.gaze_pitch_deg] for s in samples], dtype=np.float64)
        head_X = np.array(
            [
                [
                    s.head_yaw_deg - self._base_head_yaw,
                    s.head_pitch_deg - self._base_head_pitch,
                ]
                for s in samples
            ],
            dtype=np.float64,
        )

        # 5 quadratic gaze features + 2 linear delta-head features = 7 total (safe on 9 dots)
        gaze_poly = self._poly.fit_transform(self._gaze_scaler.fit_transform(gaze_X))
        head_scaled = self._head_scaler.fit_transform(head_X)
        X = np.hstack([gaze_poly, head_scaled])

        y_x = np.array([s.target_x_px for s in samples], dtype=np.float64)
        y_y = np.array([s.target_y_px for s in samples], dtype=np.float64)

        self._model_x.fit(X, y_x)
        self._model_y.fit(X, y_y)
        self.chosen_alpha_x = float(self._model_x.alpha_)
        self.chosen_alpha_y = float(self._model_y.alpha_)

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
    ) -> GazePointDTO:
        if not self._is_fitted:
            raise RuntimeError("Calibrator must be fitted before mapping to screen.")

        gaze_X = np.array([[gaze_yaw_deg, gaze_pitch_deg]], dtype=np.float64)
        head_X = np.array(
            [[head_yaw_deg - self._base_head_yaw, head_pitch_deg - self._base_head_pitch]],
            dtype=np.float64,
        )
        gaze_poly = self._poly.transform(self._gaze_scaler.transform(gaze_X))
        head_scaled = self._head_scaler.transform(head_X)
        X = np.hstack([gaze_poly, head_scaled])

        raw_x = float(self._model_x.predict(X)[0])
        raw_y = float(self._model_y.predict(X)[0])

        t_sec = timestamp_ms / 1000.0
        smooth_x = self._filter_x(raw_x, t_sec)
        smooth_y = self._filter_y(raw_y, t_sec)

        return GazePointDTO(x_px=smooth_x, y_px=smooth_y, timestamp_ms=timestamp_ms)
