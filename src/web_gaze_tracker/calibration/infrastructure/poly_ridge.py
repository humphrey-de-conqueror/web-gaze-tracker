from typing import Sequence
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from web_gaze_tracker.calibration.api.contracts import (
    CalibrationSampleDTO,
    GazePointDTO,
)
from web_gaze_tracker.calibration.entities.one_euro_filter import OneEuroFilter


class PolyRidgeCalibrator:
    """2nd-degree Polynomial Ridge regression with 1€ Filter smoothing."""

    def __init__(self, alpha: float = 1.0, min_cutoff: float = 1.0, beta: float = 0.007) -> None:
        self._model_x = Pipeline([
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("ridge", Ridge(alpha=alpha)),
        ])
        self._model_y = Pipeline([
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("ridge", Ridge(alpha=alpha)),
        ])
        self._filter_x = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._filter_y = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._is_fitted = False

    def _to_features(
        self,
        gaze_yaw_deg: float,
        gaze_pitch_deg: float,
        head_yaw_deg: float,
        head_pitch_deg: float,
        head_roll_deg: float,
        face_distance_cm: float,
    ) -> list[float]:
        return [
            gaze_yaw_deg,
            gaze_pitch_deg,
            head_yaw_deg,
            head_pitch_deg,
            head_roll_deg,
            face_distance_cm,
        ]

    def fit(self, samples: Sequence[CalibrationSampleDTO]) -> None:
        if len(samples) < 6:
            raise ValueError(f"Need at least 6 calibration samples, got {len(samples)}")

        X = np.array(
            [
                self._to_features(
                    s.gaze_yaw_deg,
                    s.gaze_pitch_deg,
                    s.head_yaw_deg,
                    s.head_pitch_deg,
                    s.head_roll_deg,
                    s.face_distance_cm,
                )
                for s in samples
            ],
            dtype=np.float64,
        )
        y_x = np.array([s.target_x_px for s in samples], dtype=np.float64)
        y_y = np.array([s.target_y_px for s in samples], dtype=np.float64)

        self._model_x.fit(X, y_x)
        self._model_y.fit(X, y_y)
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

        X = np.array(
            [
                self._to_features(
                    gaze_yaw_deg,
                    gaze_pitch_deg,
                    head_yaw_deg,
                    head_pitch_deg,
                    head_roll_deg,
                    face_distance_cm,
                )
            ],
            dtype=np.float64,
        )
        raw_x = float(self._model_x.predict(X)[0])
        raw_y = float(self._model_y.predict(X)[0])

        t_sec = timestamp_ms / 1000.0
        smooth_x = self._filter_x(raw_x, t_sec)
        smooth_y = self._filter_y(raw_y, t_sec)

        return GazePointDTO(x_px=smooth_x, y_px=smooth_y, timestamp_ms=timestamp_ms)
