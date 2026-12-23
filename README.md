# web-gaze-tracker

Real-time webcam gaze tracking powered by **MediaPipe**, perspective-normalized **`ETH-XGaze` (OpenVINO FP16)** running on an **Intel AI Boost NPU**, and **`PolyRidgeCalibrator`** with multi-frame recenter stabilization.

Served as a FastAPI backend (`/ws/gaze`, `/calibrate`, `/recenter`, `/evaluate`) alongside a reference calibration client (`scripts/test_client.html`).

---

## Measured Baseline (v0.1.0)

Evaluated on a 5-point validation grid using a standard low-angle laptop webcam:

| Metric | Run 1 (Best) | Run 2 |
| :--- | :---: | :---: |
| **Mean Euclidean Error** | **80.2 px** | **99.4 px** |
| **Median Euclidean Error** | **57.1 px** | 116.7 px |
| **Angular Error** | **2.39°** | **2.88°** |
| **X $R^2$ / MAE** | 0.961 / 66.8 px | **0.984 / 30.0 px** |
| **Y $R^2$ / MAE** | **0.944 / 42.3 px** | 0.837 / 77.4 px |
| **Recenter Samples** | `n=36` | `n=37` |
| **Tracking Availability** | 100% | 100% |

*Peak earlier hit rate was **80%** (`≤100 px`) at `101.0 px` mean / `2.83°`. Bottom-row targets (especially bottom-left `pt4`) tend to show higher error (~184 px) on low-angle laptop webcams due to eyelid occlusion; an eye-level camera helps reduce this.*

---

## Architecture & Pipeline

```text
Webcam -> MediaPipe -> norm_rot perspective warp -> OpenVINO NPU (ETH-XGaze FP16)
       -> PolyRidgeCalibrator (OneEuroFilter) -> Recenter Offset -> FastAPI /ws/gaze
```

### Key Configuration (`src/web_gaze_tracker/calibration/infrastructure/poly_ridge.py`)
* **X features:** `[gaze_poly, d_hy]` (head-roll `d_hr` and distance `d_dist` ablated to prevent overfitting)
* **Y features:** `[gaze_poly, d_hp]` (`d_hp` retained to counter vertical posture drift; `d_hr` and `d_dist` ablated)
* **Regularization:** `GroupKFold` Ridge selection with `alphas = (0.5, 1.0, 2.0, 5.0)` to prevent vertical range compression

### Bias Stabilization (`/recenter`)
* Uses continuous multi-frame sampling (`n >= 8`, typically `20–37` unique frames at ~25 Hz) triggered during the center `Space`-to-attack confirmation step.
* Applies **`0.8x` damping** clamped to **`±200.0 px`** per axis to cancel global translational bias without overshooting.

---

## Getting Started

### Prerequisites
* Python with [`uv`](https://docs.astral.sh/uv/)
* OpenVINO NPU inference server hosting `models\eth_xgaze_fp16.xml`

### Run the Backend

```bash
NPU_URL=[http://127.0.0.1:8000](http://127.0.0.1:8000) uv run uvicorn web_gaze_tracker.main:app --port 8001
```

*Note: If both the OpenVINO NPU server and `web-gaze-tracker` run on the same Windows host, keep them on separate ports (e.g., NPU on `8000`, tracker on `8001`).*

**Environment variables:**
* `NPU_URL` — Base URL of the OpenVINO NPU inference service (e.g., `http://192.168.0.221:8000` when proxying from Linux, or `http://127.0.0.1:8000` locally on Windows).
* `DISABLE_RECENTER=1` — Optional flag that forces `_offset_x = 0.0, _offset_y = 0.0` for raw unadjusted benchmarking.

### Run the Reference Client
1. Open `scripts/test_client.html` in a browser (hard-refresh with `Ctrl+Shift+R` after updates).
2. Click **Start Cat Calibration** and follow all 16 dots.
3. When the green cat glides to the center, focus on it and tap **Space** 5 times (`runSpaceAttackRecenter`) to burst it and record multi-frame recenter samples.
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

## Deployment Workflow (Kali -> Windows NPU)

1. Edit, test, commit, and `git push` from the Kali development machine (`humphrey-de-station`).
2. SSH into the Windows runtime host:
   ```bash
   ssh -i ~/.ssh/amend_windows amend@192.168.0.221
   ```
3. `git pull` on Windows and start both the NPU inference server and `web-gaze-tracker` on separate ports.

---

## Known Constraints
* **Single global session:** `main.py` holds one global calibrator and offset pair (`_offset_x`, `_offset_y`). Only one client/page should actively calibrate or stream at a time.
* **Viewport pixel coordinates:** `/calibrate`, `/recenter`, and `/ws/gaze` operate in full viewport pixel coordinates (`x_px`, `y_px`). Run calibration at the same monitor/window dimensions where predictions are displayed.
* **Embeddable UI:** The cat calibration and cursor currently live in `scripts/test_client.html`. External apps can either consume the HTTP/WebSocket API directly with their own UI or extract the calibration widget into a reusable JS/iframe overlay.
* **CORS:** Verify allowed origins in `main.py` if hosting a frontend from a different origin or port.
