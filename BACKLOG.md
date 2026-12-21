# Web Gaze Tracker Backlog

## Hard Goals
- [ ] **HG-1 (Baseline Upgrade)**: Beat the previous ~100 px mean error using MediaPipe + 2nd-deg Poly Ridge + 1€ Filter.
- [ ] **HG-2 (Appearance-Based CNN)**: Integrate a pre-trained gaze CNN (`L2CS-Net` or `ETH-XGaze`) behind `gaze_inference/api`.
- [ ] **HG-3 (Real-Time Service)**: Stream `(gaze_x, gaze_y)` predictions over WebSocket from FastAPI to a decoupled web frontend.

## Soft Goals
- [ ] **SG-1**: Export gaze backbone to `.onnx` for portable inference.
- [ ] **SG-2**: Dual-eye crop fusion for robustness against blinks/shadows.

## Passing Criteria
- Mean Euclidean error **< 60 px** on 1080p screen (target: 30–60 px / ~1–2° visual angle) after 9–16 point calibration.
- All domain `metadata.json` exports have passing contract tests.

## Domain Map
| Domain | Owns | Depends On |
| --- | --- | --- |
| `face_capture` | Webcam frames -> `EyeCropDTO`, `HeadPoseDTO` | none |
| `gaze_inference` | Eye/face crops -> `GazeAngleDTO` (yaw, pitch) | none |
| `calibration` | Gaze angles + head pose -> screen `(gaze_x, gaze_y)` + 1€ smoothing | `gaze_inference` |
