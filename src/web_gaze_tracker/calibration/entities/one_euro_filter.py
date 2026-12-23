from collections import deque
import math


def _smoothing_factor(t_e: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * t_e
    return r / (r + 1.0)


def _exponential_smoothing(a: float, x: float, x_prev: float) -> float:
    return a * x + (1.0 - a) * x_prev


class OneEuroFilter:
    """Speed-adaptive gaze filter: 3-frame spike rejection + calm fixation lock."""

    def __init__(
        self,
        min_cutoff: float = 0.15,
        beta: float = 0.002,
        d_cutoff: float = 1.0,
        deadzone_px: float = 20.0,
        median_window: int = 3,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.deadzone_px = float(deadzone_px)
        self._recent: deque[float] = deque(maxlen=max(1, int(median_window)))
        self._x_prev: float | None = None
        self._x_out: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._recent.clear()
        self._x_prev = None
        self._x_out = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, x: float, t_sec: float) -> float:
        # 3-frame median kills single-frame webcam/blink spikes before velocity estimation
        self._recent.append(x)
        vals = sorted(self._recent)
        x_med = vals[len(vals) // 2]

        if self._t_prev is None or self._x_prev is None or self._x_out is None:
            self._x_prev = x_med
            self._x_out = x_med
            self._t_prev = t_sec
            return x_med

        t_e = max(t_sec - self._t_prev, 1e-6)
        a_d = _smoothing_factor(t_e, self.d_cutoff)
        dx = (x_med - self._x_prev) / t_e
        dx_hat = _exponential_smoothing(a_d, dx, self._dx_prev)

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(t_e, cutoff)
        x_hat = _exponential_smoothing(a, x_med, self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t_sec

        # Output-only fixation deadzone: absorbs unconscious micro-jitter while staring
        diff = x_hat - self._x_out
        if abs(diff) >= self.deadzone_px:
            # Soft release: move smoothly instead of snapping the full deadzone width at once
            self._x_out += diff - (self.deadzone_px if diff > 0 else -self.deadzone_px)
        return self._x_out
