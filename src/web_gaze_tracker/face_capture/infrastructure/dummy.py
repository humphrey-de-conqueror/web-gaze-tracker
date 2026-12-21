import time
from web_gaze_tracker.face_capture.api.contracts import (
    EyeCropDTO,
    FrameCaptureDTO,
    HeadPoseDTO,
)


class DummyFrameCapturer:
    """Simulated webcam capturer for end-to-end pipeline verification."""

    def capture(self) -> FrameCaptureDTO:
        return FrameCaptureDTO(
            timestamp_ms=time.time() * 1000.0,
            head_pose=HeadPoseDTO(
                yaw_deg=0.0,
                pitch_deg=0.0,
                roll_deg=0.0,
                face_distance_cm=60.0,
            ),
            face_crop=EyeCropDTO(width=64, height=64, channels=3, data=b""),
        )
