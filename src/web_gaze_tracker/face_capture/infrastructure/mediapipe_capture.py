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

        self._camera_index = camera_index
        self._cap = cv2.VideoCapture(camera_index)
        self._last_reopen_at = 0.0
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

    def _ensure_camera(self) -> bool:
        if self._cap is not None and self._cap.isOpened():
            return True
        now = time.monotonic()
        if now - self._last_reopen_at < 1.0:
            return False
        self._last_reopen_at = now
        if self._cap is not None:
            self._cap.release()
        self._cap = cv2.VideoCapture(self._camera_index)
        return self._cap.isOpened()

    def capture(self) -> FrameCaptureDTO | None:
        if not self._ensure_camera():
            return None
        ok, frame_bgr = self._cap.read()
        if not ok or frame_bgr is None:
            self._cap.release()
            return None

        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = self._landmarker.detect(mp_image)

        if not results.face_landmarks:
            return None

        lm = results.face_landmarks[0]

        # 1. ETH-XGaze 3D head-pose normalized perspective warp (no double detector!)
        # 6 canonical face landmarks in mm (nose, chin, L eye outer, R eye outer, L mouth, R mouth)
        model_pts = np.array([
            [0.0, 0.0, 0.0],          # Nose tip (1)
            [0.0, -63.6, -12.5],      # Chin (152)
            [-43.3, 32.7, -26.0],     # Left eye outer corner (33)
            [43.3, 32.7, -26.0],      # Right eye outer corner (263)
            [-28.9, -28.9, -24.1],    # Left mouth corner (61)
            [28.9, -28.9, -24.1],     # Right mouth corner (291)
        ], dtype=np.float64)
        img_pts = np.array([
            [lm[1].x * w, lm[1].y * h],
            [lm[152].x * w, lm[152].y * h],
            [lm[33].x * w, lm[33].y * h],
            [lm[263].x * w, lm[263].y * h],
            [lm[61].x * w, lm[61].y * h],
            [lm[291].x * w, lm[291].y * h],
        ], dtype=np.float64)

        cam_matrix = np.array([
            [float(w), 0.0, w / 2.0],
            [0.0, float(w), h / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        ok_pnp, rvec, tvec = cv2.solvePnP(
            model_pts, img_pts, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_SQPNP
        )
        if not ok_pnp:
            ok_pnp, rvec, tvec = cv2.solvePnP(
                model_pts, img_pts, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_EPNP
            )
        if not ok_pnp:
            return None

        # Face center in camera coordinates (midpoint between eyes in 3D)
        rot_mat, _ = cv2.Rodrigues(rvec)
        if tvec[2, 0] < 0:
            tvec = -tvec
        face_center_3d = (rot_mat @ np.array([0.0, 32.7, -26.0]) + tvec.reshape(3))
        distance = float(np.linalg.norm(face_center_3d))
        if distance < 10.0:
            return None

        # Build virtual camera rotation R aligning Z-axis to face_center_3d
        z_axis = face_center_3d / distance
        h_vec = rot_mat[:, 0]
        y_axis = np.cross(z_axis, h_vec)
        y_axis /= max(np.linalg.norm(y_axis), 1e-6)
        x_axis = np.cross(y_axis, z_axis)
        x_axis /= max(np.linalg.norm(x_axis), 1e-6)
        R_norm = np.vstack([x_axis, y_axis, z_axis])

        # ETH-XGaze virtual camera: focal=960mm, dist=600mm, 224x224
        f_norm, d_norm = 960.0, 600.0
        S = np.diag([1.0, 1.0, d_norm / distance])
        C_norm = np.array([
            [f_norm, 0.0, self._crop_size / 2.0],
            [0.0, f_norm, self._crop_size / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        W = C_norm @ S @ R_norm @ np.linalg.inv(cam_matrix)
        crop_resized = cv2.warpPerspective(frame_rgb, W, (self._crop_size, self._crop_size))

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

        # Simple blink filter using vertical/horizontal eye aspect ratio (EAR)
        def _ear(outer_idx, inner_idx, top_idx, bot_idx):
            ew = max(abs(lm[inner_idx].x - lm[outer_idx].x), 1e-5)
            eh = abs(lm[bot_idx].y - lm[top_idx].y)
            return float(eh / ew)

        ear_val = min(_ear(33, 133, 159, 145), _ear(362, 263, 386, 374))
        if ear_val < 0.09:
            return None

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
                norm_rot=tuple(float(v) for v in R_norm.ravel()),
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
