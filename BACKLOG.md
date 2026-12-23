# Product Backlog — `web-gaze-tracker`

> **Current Baseline:** `v0.1.0` — `ETH-XGaze (FP16)` + `norm_rot` + `PolyRidgeCalibrator` (`d_hy` on X, `d_hp` on Y, `alphas = 0.5–5.0`) + continuous multi-frame recenter (`n >= 8`, `0.8x` damping, `±200 px` clamp).
>
> **Status:** Committed in-repo backlog. Personal debugging notes and session logs stay excluded via `.gitignore`.

---

## 1. Completed Research & Modeling Achievements (`v0.1.0`)

Pure modeling, feature-engineering, and statistical findings verified on a 5-point validation grid (low-angle laptop webcam):

| ID | Area | Achievement | Key Result / Metric |
| :--- | :--- | :--- | :--- |
| **R-01** | **Domain Alignment** | Migrated from crop-mismatched baseline to perspective-normalized **`ETH-XGaze` + `norm_rot`** inverse warping ($R_{\text{norm}}^T g_{\text{norm}}$). | Recovered vertical linearity from `Y R² = -0.567` to positive tracking (`0.84–0.94`). |
| **R-02** | **Model Compression** | Validated **OpenVINO FP16 quantization** for `ETH-XGaze` on edge NPU inference. | Maintained `100%` tracking availability with no meaningful accuracy degradation. |
| **R-03** | **Feature Ablation** | Ablated collinear/noisy head-pose terms (**head roll `d_hr`** and **distance `d_dist`**) while retaining `d_hy` (X) and `d_hp` (Y). | Stopped roll jitter from causing 75–150 px vertical swings; mean error dropped from `215.2 px` (`5.55°`) to `114.8 px` (`2.92°`) even before recenter. |
| **R-04** | **Regularization Tuning** | Tuned `GroupKFold` Ridge penalty bounds (`alphas = 0.5–5.0`). | Eliminated vertical range compression seen at `alpha = 10.0`, lifting vertical span back to full screen height (`Y R² = 0.944` best run). |
| **R-05** | **Error Decomposition** | Separated global translational bias from spatial precision (`MAE ≈ |bias|`). | Established that core centered scatter is tight (~`22 px` X / `51 px` Y, or `~1.6°` combined in `n=35` run), isolating remaining error as posture/offset shift. |
| **R-06** | **Bias Estimation** | Replaced low-sample recenter (`n=4`) with continuous multi-frame median sampling (`n=20–37` at ~25 Hz) and `0.8x` damping. | Reduced sensitivity to blinks and micro-saccades, hitting **`80.2–99.4 px` mean (`2.39°–2.88°`)** and **`57.1 px` best median**. |

### Benchmark Progression Summary

| Milestone | Mean Error | Median Error | Angular Error | Hit Rate (≤100 px) | X $R^2$ | Y $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Mid-stage crop mismatch | ~296 px | — | — | — | 0.935 | -0.567 |
| Raw `ETH-XGaze FP16` + `norm_rot` | 242.1 px | 240.8 px | 6.64° | 0% | 0.849 | 0.476 |
| Post `d_hr` / `d_dist` ablation (raw) | 114.8 px | 92.2 px | 2.92° | 60% | 0.947 | 0.855 |
| Best hit-rate run (`alpha = 5.0`) | 101.0 px | 93.2 px | 2.83° | **80%** | 0.979 | 0.896 |
| **Locked `v0.1.0` best run** | **80.2 px** | **57.1 px** | **2.39°** | 60% | **0.961** | **0.944** |
| Best centered precision (excl. bias) | ~56 px* | — | ~1.6°* | — | **0.985** | 0.718 |

*\*Derived from `n=35` run residuals after removing constant axis bias.*

---

## 2. Prioritized Product Backlog (Next Phases)

### P0 — Hardware & Evaluation Validation
* **[ ] H-01: Eye-Level Camera Benchmark** — Re-run the locked `v0.1.0` 5-point evaluation using an eye-level external webcam to measure reduction in bottom-row eyelid occlusion (`pt4` currently ~184 px on low-angle laptop cams).
* **[ ] H-02: Multi-Posture & Lighting Protocol** — Standardize a repeatable evaluation across neutral posture, slight lean-forward/back, and varied ambient lighting to quantify true generalization gap.
* **[ ] H-03: Expanded Evaluation Grid** — Add a 9-point (or random-target) evaluation option beyond the current 5-point grid to better sample screen corners and edges.

### P1 — Integration & Embeddability
* **[ ] I-01: Reusable Calibration Overlay** — Extract the 16-dot calibration, `Space`-to-attack recenter, and live cursor from `scripts/test_client.html` into a standalone JS widget or `iframe` overlay communicating via `window.postMessage`.
* **[ ] I-02: Host-App API Contract** — Document and stabilize the integration contract (`/ws/gaze`, `/calibrate`, `/recenter`, `/evaluate`) for external apps running alongside the tracker.
* **[ ] I-03: Multi-Monitor & Scaling Normalization** — Map predictions cleanly across varying window sizes, DPI scaling, and viewport dimensions rather than assuming fixed full-screen pixel coordinates.
* **[ ] I-04: Explicit Session Lifecycle** — Replace single global calibrator/offset state in `main.py` if concurrent clients or page-level resets become required.

### P2 — Research & Accuracy Exploration
* **[ ] R-07: Per-Row / Corner Nonlinearity Study** — Investigate whether bottom-row compression (`pt4`/`pt5`) benefits from asymmetric vertical scaling, eyelid-openness gating, or confidence-weighted regression.
* **[ ] R-08: Adaptive Drift Compensation** — Explore slow online bias tracking (or optional blink-gated re-centering) to maintain sub-3° accuracy over longer sessions without manual recentering.
* **[ ] R-09: Calibration Effort Reduction** — Benchmark 9-dot vs. 16-dot calibration to measure accuracy trade-off vs. user onboarding time.
* **[ ] R-10: Cross-Subject Generalization** — Evaluate calibration variance across multiple users and glasses/no-glasses conditions.

---

## 3. Known Constraints & Guardrails
* Do not reintroduce `d_hr` or `d_dist` into `PolyRidgeCalibrator` or raise `alpha` above `5.0` without re-benchmarking against the `v0.1.0` `80–99 px` baseline.
* Keep `/recenter` gated on `n >= 8` frames; low-sample medians (`n=4`) are too sensitive to single-frame blinks and saccades.
