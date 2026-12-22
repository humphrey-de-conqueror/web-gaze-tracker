import time
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from web_gaze_tracker.face_capture.api.contracts import (
    EyeCropDTO,
    FrameCaptureDTO,
    HeadPoseDTO,
)


class MediaPipeFrameCapturer:
    """Captures webcam frames, crops a tight 224x224 RGB face patch, and estimates head pose."""

    def __init__(
        self,
        camera_index: int = 0,
        crop_size: int = 224,
        model_path: str = "models/face_landmarker.task",
    ) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"MediaPipe model not found at: {model_path}")

        self._cap = cv2.VideoCapture(camera_index)
        self._crop_size = crop_size

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def capture(self) -> FrameCaptureDTO | None:
        ok, frame_bgr = self._cap.read()
        if not ok or frame_bgr is None:
            return None

        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = self._landmarker.detect(mp_image)

        if not results.face_landmarks:
            return None

        lm = results.face_landmarks[0]

        # 1. Bounding box from all landmarks with a small margin
        xs = [p.x * w for p in lm]
        ys = [p.y * h for p in lm]
        x1, x2 = int(max(min(xs), 0)), int(min(max(xs), w))
        y1, y2 = int(max(min(ys), 0)), int(min(max(ys), h))

        bw, bh = x2 - x1, y2 - y1
        if bw < 20 or bh < 20:
            return None

        pad_x, pad_y = int(bw * 0.15), int(bh * 0.15)
        x1, x2 = max(x1 - pad_x, 0), min(x2 + pad_x, w)
        y1, y2 = max(y1 - pad_y, 0), min(y2 + pad_y, h)

        crop = frame_rgb[y1:y2, x1:x2]
        crop_resized = cv2.resize(crop, (self._crop_size, self._crop_size))

        # 2. Fast head-pose & distance approximation from key landmarks
        nose = lm[1]
        left_eye = lm[33]
        right_eye = lm[263]
        chin = lm[152]

        eye_dist_px = max(abs((right_eye.x - left_eye.x) * w), 1.0)
        face_distance_cm = float(np.clip(3800.0 / eye_dist_px, 25.0, 120.0))

        eye_mid_x = (left_eye.x + right_eye.x) / 2.0
        eye_mid_y = (left_eye.y + right_eye.y) / 2.0
        yaw_deg = float((nose.x - eye_mid_x) * 180.0)
        pitch_deg = float((nose.y - (eye_mid_y + chin.y) / 2.0) * 180.0)
        roll_deg = float(
            np.degrees(np.arctan2((right_eye.y - left_eye.y) * h, (right_eye.x - left_eye.x) * w))
        )

        # 3. Normalized iris-center offsets (sub-pixel eye geometry)
        def _iris_offset(iris_idx, outer_idx, inner_idx, top_idx, bot_idx):
            iris = lm[iris_idx]
            cx = (lm[outer_idx].x + lm[inner_idx].x) / 2.0
            cy = (lm[top_idx].y + lm[bot_idx].y) / 2.0
            ew = max(abs(lm[inner_idx].x - lm[outer_idx].x), 1e-5)
            eh = max(abs(lm[bot_idx].y - lm[top_idx].y), 1e-5)
            return float((iris.x - cx) / ew), float((iris.y - cy) / eh)

        l_dx, l_dy = _iris_offset(468, 33, 133, 159, 145)
        r_dx, r_dy = _iris_offset(473, 362, 263, 386, 374)

        return FrameCaptureDTO(
            timestamp_ms=time.time() * 1000.0,
            head_pose=HeadPoseDTO(
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
                face_distance_cm=face_distance_cm,
                left_iris_dx=l_dx,
                left_iris_dy=l_dy,
                right_iris_dx=r_dx,
                right_iris_dy=r_dy,
            ),
            face_crop=EyeCropDTO(
                width=self._crop_size,
                height=self._crop_size,
                channels=3,
                data=crop_resized.tobytes(),
            ),
        )

    def release(self) -> None:
        self._cap.release()
        self._landmarker.close()
