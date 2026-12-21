from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class GazeAngleDTO:
    yaw_deg: float
    pitch_deg: float
    confidence: float


class GazePredictor(Protocol):
    def predict(self, crop_bytes: bytes, width: int, height: int, channels: int) -> GazeAngleDTO: ...


def predict_gaze_v1(
    predictor: GazePredictor,
    crop_bytes: bytes,
    width: int,
    height: int,
    channels: int,
) -> GazeAngleDTO:
    """Public v1 API: maps an image crop to 3D gaze (yaw, pitch) angles."""
    return predictor.predict(crop_bytes, width, height, channels)
