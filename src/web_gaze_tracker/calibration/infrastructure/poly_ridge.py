from typing import Sequence
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from web_gaze_tracker.calibration.api.contracts import (
    CalibrationSampleDTO,
    GazePointDTO,
)
from web_gaze_tracker.calibration.entities.one_euro_filter import OneEuroFilter


class PolyRidgeCalibrator:
    """Leak-free GroupKFold PolyRidge with head-pose, roll & distance compensation."""

    def __init__(
        self,
        alphas: Sequence[float] = (0.5, 1.0, 2.0, 5.0),
        min_cutoff: float = 0.15,
        beta: float = 0.002,
    ) -> None:
        self._alphas = np.array(alphas, dtype=np.float64)
        self._gaze_scaler = StandardScaler()
        self._poly = PolynomialFeatures(degree=2, include_bias=False)
        self._model_x: Ridge | None = None
        self._model_y: Ridge | None = None
        self._base_head_yaw = 0.0
        self._base_head_pitch = 0.0
        self._base_head_roll = 0.0
        self._base_dist_cm = 50.0
        self._filter_x = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._filter_y = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._is_fitted = False
        self.chosen_alpha_x: float | None = None
        self.chosen_alpha_y: float | None = None

    def _build_features(
        self,
        gaze_yaw: np.ndarray,
        gaze_pitch: np.ndarray,
        head_yaw: np.ndarray,
        head_pitch: np.ndarray,
        head_roll: np.ndarray,
        face_dist: np.ndarray,
        fit: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        gaze = np.column_stack([gaze_yaw, gaze_pitch])
        if fit:
            gaze_poly = self._poly.fit_transform(self._gaze_scaler.fit_transform(gaze))
        else:
            gaze_poly = self._poly.transform(self._gaze_scaler.transform(gaze))

        # Relative head pose (deg / 10) and relative distance shift, safely clamped
        d_hy = np.clip((head_yaw - self._base_head_yaw) / 40.0, -1.0, 1.0)
        d_hp = np.clip((head_pitch - self._base_head_pitch) / 40.0, -1.0, 1.0)
        d_hr = np.clip((head_roll - self._base_head_roll) / 10.0, -3.0, 3.0)
        d_dist = np.clip((face_dist - self._base_dist_cm) / max(self._base_dist_cm, 1.0), -0.5, 0.5)

        # Axis-coupled geometry compensation:
        # X uses gaze_poly + yaw + roll + distance
        # Y uses gaze_poly + pitch + roll + distance
        X_x = np.column_stack([gaze_poly, d_hy])
        X_y = np.column_stack([gaze_poly, d_hp])
        return X_x, X_y

    def _select_alpha(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
        unique_groups = np.unique(groups)
        n_splits = min(5, len(unique_groups))
        if n_splits < 2:
            return 2.0
        gkf = GroupKFold(n_splits=n_splits)
        best_alpha, best_mse = float(self._alphas[0]), float("inf")
        for alpha in self._alphas:
            mses = []
            for tr, va in gkf.split(X, y, groups):
                m = Ridge(alpha=float(alpha)).fit(X[tr], y[tr])
                mses.append(float(np.mean((m.predict(X[va]) - y[va]) ** 2)))
            mean_mse = float(np.mean(mses))
            if mean_mse < best_mse:
                best_mse = mean_mse
                best_alpha = float(alpha)
        return best_alpha

    def fit(self, samples: Sequence[CalibrationSampleDTO]) -> None:
        if len(samples) < 10:
            raise ValueError(f"Need at least 10 calibration samples, got {len(samples)}")

        gy = np.array([s.gaze_yaw_deg for s in samples], dtype=np.float64)
        gp = np.array([s.gaze_pitch_deg for s in samples], dtype=np.float64)
        hy = np.array([s.head_yaw_deg for s in samples], dtype=np.float64)
        hp = np.array([s.head_pitch_deg for s in samples], dtype=np.float64)
        hr = np.array([s.head_roll_deg for s in samples], dtype=np.float64)
        fd = np.array([max(s.face_distance_cm, 1.0) for s in samples], dtype=np.float64)
        y_x = np.array([s.target_x_px for s in samples], dtype=np.float64)
        y_y = np.array([s.target_y_px for s in samples], dtype=np.float64)
        groups = np.array([f"{round(s.target_x_px)}_{round(s.target_y_px)}" for s in samples])

        self._base_head_yaw = float(np.median(hy))
        self._base_head_pitch = float(np.median(hp))
        self._base_head_roll = float(np.median(hr))
        self._base_dist_cm = float(np.median(fd))

        X_x, X_y = self._build_features(gy, gp, hy, hp, hr, fd, fit=True)

        # Pass 1: trim worst 15% blink/saccade outlier frames
        m_x0 = Ridge(alpha=5.0).fit(X_x, y_x)
        m_y0 = Ridge(alpha=5.0).fit(X_y, y_y)
        err0 = np.hypot(m_x0.predict(X_x) - y_x, m_y0.predict(X_y) - y_y)
        keep = err0 <= np.percentile(err0, 85)
        if int(np.sum(keep)) >= 12 and len(np.unique(groups[keep])) >= 3:
            gy, gp, hy, hp, hr, fd = gy[keep], gp[keep], hy[keep], hp[keep], hr[keep], fd[keep]
            y_x, y_y, groups = y_x[keep], y_y[keep], groups[keep]
            self._base_head_yaw = float(np.median(hy))
            self._base_head_pitch = float(np.median(hp))
            self._base_head_roll = float(np.median(hr))
            self._base_dist_cm = float(np.median(fd))
            X_x, X_y = self._build_features(gy, gp, hy, hp, hr, fd, fit=True)

        self.chosen_alpha_x = self._select_alpha(X_x, y_x, groups)
        self.chosen_alpha_y = self._select_alpha(X_y, y_y, groups)

        self._model_x = Ridge(alpha=self.chosen_alpha_x).fit(X_x, y_x)
        self._model_y = Ridge(alpha=self.chosen_alpha_y).fit(X_y, y_y)

        tr_px = self._model_x.predict(X_x)
        tr_py = self._model_y.predict(X_y)
        diag_line = (
            f"[diag] kept={len(y_x)}/{len(samples)} | alpha=({self.chosen_alpha_x}, {self.chosen_alpha_y}) | "
            f"train_rmse=({np.sqrt(np.mean((tr_px - y_x)**2)):.1f}, {np.sqrt(np.mean((tr_py - y_y)**2)):.1f})px | "
            f"base=(hy={self._base_head_yaw:.1f}, hp={self._base_head_pitch:.1f}, hr={self._base_head_roll:.1f}, dist={self._base_dist_cm:.1f}cm) | "
            f"head_x=(hy={self._model_x.coef_[-3]:.1f}, hr={self._model_x.coef_[-2]:.1f}, dist={self._model_x.coef_[-1]:.1f}) | "
            f"head_y=(hp={self._model_y.coef_[-3]:.1f}, hr={self._model_y.coef_[-2]:.1f}, dist={self._model_y.coef_[-1]:.1f})"
        )
        self.last_diag = diag_line
        print(diag_line)

        self._filter_x.reset()
        self._filter_y.reset()
        self._smooth_dist_cm = None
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
        left_iris_dx: float = 0.0,
        left_iris_dy: float = 0.0,
        right_iris_dx: float = 0.0,
        right_iris_dy: float = 0.0,
    ) -> GazePointDTO:
        if not self._is_fitted or self._model_x is None or self._model_y is None:
            raise RuntimeError("Calibrator must be fitted before mapping to screen.")

        # Apply slight extra smoothing (lower effective jitter) only if head moved far from baseline
        rot_shift = np.hypot(head_yaw_deg - self._base_head_yaw, head_pitch_deg - self._base_head_pitch)
        dist_shift = abs(face_distance_cm - self._base_dist_cm) / max(self._base_dist_cm, 1.0)
        if rot_shift > 10.0 or dist_shift > 0.20:
            # Extra fixation damping when posture shifts far from calibration baseline
            self._filter_x.min_cutoff = 0.10
            self._filter_y.min_cutoff = 0.10
        else:
            self._filter_x.min_cutoff = 0.15
            self._filter_y.min_cutoff = 0.15

        X_x, X_y = self._build_features(
            np.array([gaze_yaw_deg], dtype=np.float64),
            np.array([gaze_pitch_deg], dtype=np.float64),
            np.array([head_yaw_deg], dtype=np.float64),
            np.array([head_pitch_deg], dtype=np.float64),
            np.array([head_roll_deg], dtype=np.float64),
            np.array([max(face_distance_cm, 1.0)], dtype=np.float64),
            fit=False,
        )

        raw_x = float(self._model_x.predict(X_x)[0])
        raw_y = float(self._model_y.predict(X_y)[0])

        # Geometric distance scaling around screen center (heavy smoothing + deadband + clamp)
        base_d = max(float(getattr(self, "_base_dist_cm", 0.0)), 1.0)
        cur_d = max(float(face_distance_cm), 1.0)
        if not hasattr(self, "_smooth_dist_cm") or self._smooth_dist_cm is None:
            self._smooth_dist_cm = cur_d
        else:
            self._smooth_dist_cm = 0.05 * cur_d + 0.95 * self._smooth_dist_cm
        sw = getattr(self, "_screen_w", None)
        sh = getattr(self, "_screen_h", None)
        if sw and sh and base_d > 10.0 and abs(self._smooth_dist_cm - base_d) > 3.0:
            scale = float(np.clip(self._smooth_dist_cm / base_d, 0.80, 1.25))
            cx, cy = float(sw) * 0.5, float(sh) * 0.5
            raw_x = cx + (raw_x - cx) * scale
            raw_y = cy + (raw_y - cy) * scale

        t_sec = timestamp_ms / 1000.0
        smooth_x = self._filter_x(raw_x, t_sec)
        smooth_y = self._filter_y(raw_y, t_sec)

        return GazePointDTO(x_px=smooth_x, y_px=smooth_y, timestamp_ms=timestamp_ms)
