import math
import time
from web_gaze_tracker.gaze_inference.api.contracts import GazeAngleDTO


class DummyGazePredictor:
    """Smooth sinusoidal gaze predictor for testing WebSocket streaming."""

    def predict(
        self, crop_bytes: bytes, width: int, height: int, channels: int
    ) -> GazeAngleDTO:
        t = time.time()
        return GazeAngleDTO(
            yaw_deg=10.0 * math.sin(t * 1.5),
            pitch_deg=6.0 * math.cos(t * 1.2),
            confidence=0.99,
        )
