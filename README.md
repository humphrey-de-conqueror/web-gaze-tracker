# web-gaze-tracker

Real-time webcam gaze tracking powered by **MediaPipe**, perspective-normalized **`ETH-XGaze` (OpenVINO FP16)**, and a **`PolyRidgeCalibrator`** with multi-frame recenter stabilization.

Provides a FastAPI backend (`/ws/gaze`, `/calibrate`, `/recenter`, `/evaluate`) and a self-contained browser calibration and validation client (`scripts/test_client.html`).

---

## Features

* **Perspective-Normalized Gaze Pipeline:** Pairs MediaPipe landmarks with `norm_rot` perspective warping and OpenVINO FP16 `ETH-XGaze` inference for stable horizontal and vertical gaze estimation.
* **Leak-Free Calibration:** Uses `GroupKFold` cross-validated `PolyRidgeCalibrator` with `OneEuroFilter` smoothing and head-pose compensation (`d_hy` for X, `d_hp` for Y).
* **Multi-Frame Recenter Stabilization:** Continuously samples fresh gaze frames during center confirmation (`n >= 8`, typically `20–37` frames at ~25 Hz) and applies damped median offset correction (`0.8x`, clamped to `±200 px`) to reduce global translational bias.
* **Real-Time Streaming & Evaluation:** Exposes WebSocket gaze streaming alongside HTTP endpoints for calibration, recentering, and 5-point accuracy reporting.

---

## Pipeline Architecture

```text
Webcam -> MediaPipe -> norm_rot perspective warp -> OpenVINO (ETH-XGaze FP16)
       -> PolyRidgeCalibrator (OneEuroFilter) -> Recenter Offset -> FastAPI /ws/gaze
```

### Calibrator Configuration (`src/web_gaze_tracker/calibration/infrastructure/poly_ridge.py`)
* **X features:** `[gaze_poly, d_hy]` (head roll `d_hr` and distance `d_dist` ablated to reduce overfitting)
* **Y features:** `[gaze_poly, d_hp]` (`d_hp` retained to counter vertical posture drift; `d_hr` and `d_dist` ablated)
* **Regularization:** `GroupKFold` Ridge selection over `alphas = (0.5, 1.0, 2.0, 5.0)` to avoid vertical range compression

---

## Measured Baseline (v0.1.0)

Results from a 5-point validation grid using a standard low-angle laptop webcam:

| Metric | Run 1 (Best) | Run 2 |
| :--- | :---: | :---: |
| **Mean Euclidean Error** | **80.2 px** | **99.4 px** |
| **Median Euclidean Error** | **57.1 px** | 116.7 px |
| **Angular Error** | **2.39°** | **2.88°** |
| **X R² / MAE** | 0.961 / 66.8 px | **0.984 / 30.0 px** |
| **Y R² / MAE** | **0.944 / 42.3 px** | 0.837 / 77.4 px |
| **Recenter Samples** | `n=36` | `n=37` |
| **Tracking Availability** | 100% | 100% |

*An earlier peak hit rate of **80%** (`≤100 px`) was recorded at `101.0 px` mean / `2.83°`. Bottom-row targets (especially bottom-left) typically exhibit higher error on low-angle laptop webcams due to eyelid occlusion; an eye-level camera generally improves vertical accuracy.*

---

## Getting Started

### Prerequisites
* Python with [`uv`](https://docs.astral.sh/uv/)
* An OpenVINO inference server hosting the `ETH-XGaze` FP16 model (`eth_xgaze_fp16.xml`)

### Run the Backend

```bash
NPU_URL=[http://127.0.0.1:8000](http://127.0.0.1:8000) uv run uvicorn web_gaze_tracker.main:app --port 8001
```

*Keep the inference server and `web-gaze-tracker` on separate ports when running both on the same host.*

**Environment Variables:**
* `NPU_URL` — Base URL of the OpenVINO inference service.
* `DISABLE_RECENTER=1` — Optional flag that forces `_offset_x = 0.0, _offset_y = 0.0` for raw unadjusted benchmarking.

### Run the Reference Client
1. Open `scripts/test_client.html` in a browser (hard-refresh with `Ctrl+Shift+R` after updates).
2. Click **Start Cat Calibration** and follow the 16 calibration dots.
3. When the green cat glides to the center, look at it and press **Space** 5 times to burst it and record multi-frame recenter samples.
4. Click **Validate Accuracy** to run the 5-point evaluation.

---

## API Reference (`src/web_gaze_tracker/main.py`)

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/health` | `GET` | Server and model readiness check |
| `/ws/gaze` | `WS` | Streams live predictions including `x_px` and `y_px` (recenter offsets already subtracted) |
| `/calibrate` | `POST` | Fits `PolyRidgeCalibrator` from collected samples and resets global offsets and frame counters |
| `/recenter` | `POST` | Accepts `[{ "pred_x_px", "pred_y_px", "target_x_px", "target_y_px" }]`; updates offsets when `len >= 8` |
| `/evaluate` | `POST` | Returns 5-point evaluation metrics (`euclidean_mean_px`, `euclidean_median_px`, `euclidean_p95_px`, `angular_mean_deg`, `hit_rate_pct`, `x_metrics`, `y_metrics`, `generalization_gap_px`, `tracking_availability_pct`) |

---

## Integration Notes & Constraints
* **Single Global Session:** `main.py` maintains one global calibrator and offset pair (`_offset_x`, `_offset_y`), so only one client or page should actively calibrate or stream at a time.
* **Viewport Pixel Coordinates:** `/calibrate`, `/recenter`, and `/ws/gaze` operate in full viewport pixel coordinates (`x_px`, `y_px`). Run calibration at the same monitor/window dimensions where predictions are displayed.
* **Frontend Embedding:** The calibration UX and cursor rendering currently live in `scripts/test_client.html`. External apps can either consume the HTTP/WebSocket API with their own UI or extract the calibration flow into a reusable JS widget / `iframe` overlay.
* **CORS:** Check allowed origins in `src/web_gaze_tracker/main.py` when connecting from a frontend served on a different port or domain.
