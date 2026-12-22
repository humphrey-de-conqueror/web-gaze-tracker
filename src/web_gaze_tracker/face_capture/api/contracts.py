from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class HeadPoseDTO:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    face_distance_cm: float
    left_iris_dx: float = 0.0
    left_iris_dy: float = 0.0
    right_iris_dx: float = 0.0
    right_iris_dy: float = 0.0
    norm_rot: tuple[float, ...] | None = None


@dataclass(frozen=True)
class EyeCropDTO:
    """Flat metadata for a cropped eye/face image; raw bytes stay lightweight."""
    width: int
    height: int
    channels: int
    data: bytes


@dataclass(frozen=True)
class FrameCaptureDTO:
    timestamp_ms: float
    head_pose: HeadPoseDTO
    face_crop: EyeCropDTO


class FrameCapturer(Protocol):
    def capture(self) -> FrameCaptureDTO | None: ...


def capture_frame_v1(capturer: FrameCapturer) -> FrameCaptureDTO | None:
    """Public v1 API: returns the latest frame DTO or None if no face is detected."""
    return capturer.capture()
