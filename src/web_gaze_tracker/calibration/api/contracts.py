from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class CalibrationSampleDTO:
    gaze_yaw_deg: float
    gaze_pitch_deg: float
    head_yaw_deg: float
    head_pitch_deg: float
    head_roll_deg: float
    face_distance_cm: float
    target_x_px: float
    target_y_px: float
    left_iris_dx: float = 0.0
    left_iris_dy: float = 0.0
    right_iris_dx: float = 0.0
    right_iris_dy: float = 0.0


@dataclass(frozen=True)
class GazePointDTO:
    x_px: float
    y_px: float
    timestamp_ms: float


class Calibrator(Protocol):
    def fit(self, samples: Sequence[CalibrationSampleDTO]) -> None: ...
    def map_to_screen(
        self,
        gaze_yaw_deg: float,
        gaze_pitch_deg: float,
        head_yaw_deg: float,
        head_pitch_deg: float,
        head_roll_deg: float,
        face_distance_cm: float,
        timestamp_ms: float,
    ) -> GazePointDTO: ...


def calibrate_v1(calibrator: Calibrator, samples: Sequence[CalibrationSampleDTO]) -> None:
    """Public v1 API: fits per-user calibration from screen target samples."""
    calibrator.fit(samples)


def map_to_screen_v1(
    calibrator: Calibrator,
    gaze_yaw_deg: float,
    gaze_pitch_deg: float,
    head_yaw_deg: float,
    head_pitch_deg: float,
    head_roll_deg: float,
    face_distance_cm: float,
    timestamp_ms: float,
) -> GazePointDTO:
    """Public v1 API: maps gaze + head pose to smoothed screen (x, y) pixels."""
    return calibrator.map_to_screen(
        gaze_yaw_deg,
        gaze_pitch_deg,
        head_yaw_deg,
        head_pitch_deg,
        head_roll_deg,
        face_distance_cm,
        timestamp_ms,
    )
