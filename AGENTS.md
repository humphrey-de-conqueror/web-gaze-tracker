# Web Gaze Tracker — Agent Map

## Project Form & Stack
- **Form**: Backend **service** (FastAPI + WebSocket real-time streaming). No MCP server.
- **Stack**: Python (`uv`), `src` layout. Domains live in `src/web_gaze_tracker/`.
- **PyTorch Index**: `pytorch-cu124` (driver supports up to CUDA 12.4).

## Domain Map
- `src/web_gaze_tracker/face_capture/` — Captures frames, extracts eye crops & head pose (MediaPipe/OpenCV isolated in `infrastructure/`).
- `src/web_gaze_tracker/gaze_inference/` — Runs gaze model (`.onnx` / PyTorch) and outputs 3D gaze `(yaw, pitch)`.
- `src/web_gaze_tracker/calibration/` — Maps `(yaw, pitch, head_pose)` to screen `(gaze_x, gaze_y)` and applies 1€ Filter smoothing.

## Key Rules
- Read each domain's `metadata.json` before modifying code.
- Cross-domain imports are **API-only** (`api/` directory DTOs/interfaces).
- Never leak OpenCV/MediaPipe/PyTorch objects into `api/` or `entities/`.
- Fast test loop: `uv run pytest` inside the domain's `tests/` folder.
