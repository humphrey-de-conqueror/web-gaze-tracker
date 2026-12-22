import io
import json
import urllib.request

import numpy as np
from PIL import Image

from web_gaze_tracker.gaze_inference.api.contracts import GazeAngleDTO


class RemoteNPUGazePredictor:
    """Calls the remote OpenVINO NPU FastAPI server (/predict) over HTTP."""

    def __init__(self, base_url: str = "http://192.168.0.221:8000", timeout_s: float = 2.0) -> None:
        self._predict_url = f"{base_url.rstrip('/')}/predict"
        self._timeout_s = timeout_s
        self._boundary = "----wgtboundary"

    def predict(
        self,
        crop_bytes: bytes,
        width: int,
        height: int,
        channels: int,
        norm_rot: tuple[float, ...] | None = None,
    ) -> GazeAngleDTO:
        arr = np.frombuffer(crop_bytes, dtype=np.uint8).reshape((height, width, channels))
        buf = io.BytesIO()
        Image.fromarray(arr).convert("RGB").save(buf, format="JPEG", quality=90)
        img_bytes = buf.getvalue()

        parts: list[bytes] = [
            (
                f"--{self._boundary}\r\n"
                'Content-Disposition: form-data; name="file"; filename="crop.jpg"\r\n'
                "Content-Type: image/jpeg\r\n\r\n"
            ).encode()
            + img_bytes
            + b"\r\n"
        ]
        if norm_rot is not None and len(norm_rot) == 9:
            parts.append(
                (
                    f"--{self._boundary}\r\n"
                    'Content-Disposition: form-data; name="norm_rot"\r\n\r\n'
                    f"{json.dumps(list(norm_rot))}\r\n"
                ).encode()
            )
        parts.append(f"--{self._boundary}--\r\n".encode())
        body = b"".join(parts)

        req = urllib.request.Request(
            self._predict_url,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={self._boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
            data = json.loads(resp.read().decode())

        return GazeAngleDTO(
            yaw_deg=float(data["yaw_deg"]),
            pitch_deg=float(data["pitch_deg"]),
            confidence=float(data.get("confidence", 1.0)),
        )
