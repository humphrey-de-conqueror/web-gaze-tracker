from typing import Sequence
from web_gaze_tracker.calibration.api.contracts import (
    CalibrationSampleDTO,
    GazePointDTO,
)


class DummyCalibrator:
    """Maps (yaw, pitch) linearly around the center of a 1920x1080 screen."""

    def fit(self, samples: Sequence[CalibrationSampleDTO]) -> None:
        pass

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
        x_px = 960.0 + gaze_yaw_deg * 40.0
        y_px = 540.0 + gaze_pitch_deg * 35.0
        return GazePointDTO(x_px=x_px, y_px=y_px, timestamp_ms=timestamp_ms)
