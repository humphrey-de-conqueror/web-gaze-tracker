import threading

_state_lock = threading.Lock()
_cal_gen = 0
_active_ws = None


import asyncio
import math
import time
from dataclasses import asdict
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from web_gaze_tracker.calibration.api.contracts import (
    CalibrationSampleDTO,
    calibrate_v1,
    map_to_screen_v1,
)
from web_gaze_tracker.calibration.infrastructure.poly_ridge import PolyRidgeCalibrator
from web_gaze_tracker.face_capture.api.contracts import capture_frame_v1
from web_gaze_tracker.face_capture.infrastructure.mediapipe_capture import MediaPipeFrameCapturer
from web_gaze_tracker.gaze_inference.api.contracts import predict_gaze_v1
from web_gaze_tracker.gaze_inference.infrastructure.eth_xgaze import EthXGazeEstimator

app = FastAPI(title="Web Gaze Tracker Service", version="0.2.0")

# Allow standalone scripts/test_client.html (opened via file:// or localhost) to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

capturer = MediaPipeFrameCapturer(camera_index=0)
import os

_npu_url = os.getenv("NPU_URL")
if _npu_url:
    from web_gaze_tracker.gaze_inference.infrastructure.remote_npu_gaze import RemoteNPUGazePredictor
    predictor = RemoteNPUGazePredictor(base_url=_npu_url)
    print(f"[main] Using remote NPU gaze predictor at {_npu_url}")
else:
    predictor = EthXGazeEstimator(device="cpu")
calibrator = PolyRidgeCalibrator(min_cutoff=1.0, beta=0.007)

_is_calibrated = False
_train_mean_euclid: float | None = None
_offset_x: float = 0.0
_offset_y: float = 0.0
_latest_features: dict[str, float] | None = None
_total_frames = 0
_detected_frames = 0


class SamplePayload(BaseModel):
    gaze_yaw_deg: float
    gaze_pitch_deg: float
    head_yaw_deg: float
    head_pitch_deg: float
    head_roll_deg: float
    face_distance_cm: float
    left_iris_dx: float = 0.0
    left_iris_dy: float = 0.0
    right_iris_dx: float = 0.0
    right_iris_dy: float = 0.0
    target_x_px: float
    target_y_px: float


class EvalSamplePayload(SamplePayload):
    pred_x_px: float
    pred_y_px: float


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-9 else 0.0
    bias = float(np.mean(diff))
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2, "bias": bias}


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "backend": "mediapipe+ethxgaze+polyridge",
        "calibrated": _is_calibrated,
        "tracking_availability": (_detected_frames / _total_frames) if _total_frames else 0.0,
    }


@app.post("/calibrate")
def calibrate(samples: list[SamplePayload]) -> dict[str, Any]:
    global calibrator, _cal_gen, _offset_x, _offset_y, _total_frames, _valid_frames
    global _is_calibrated, _train_mean_euclid, _offset_x, _offset_y
    _offset_x, _offset_y = 0.0, 0.0
    dtos = [
        CalibrationSampleDTO(
            gaze_yaw_deg=s.gaze_yaw_deg,
            gaze_pitch_deg=s.gaze_pitch_deg,
            head_yaw_deg=s.head_yaw_deg,
            head_pitch_deg=s.head_pitch_deg,
            head_roll_deg=s.head_roll_deg,
            face_distance_cm=s.face_distance_cm,
            target_x_px=s.target_x_px,
            target_y_px=s.target_y_px,
            left_iris_dx=s.left_iris_dx,
            left_iris_dy=s.left_iris_dy,
            right_iris_dx=s.right_iris_dx,
            right_iris_dy=s.right_iris_dy,
        )
        for s in samples
    ]
    with _state_lock:
        _cal_gen += 1
        my_gen = _cal_gen
        # Immediately invalidate stale recenter offsets and counters so A is dead
        _offset_x = 0.0
        _offset_y = 0.0
        _total_frames = 0
        _valid_frames = 0

    if len(dtos) < 10:
        return {"error": f"Only captured {len(dtos)} valid frames (need at least 10). Please keep your face visible during calibration."}

    # Fit into a fresh isolated calibrator so a stale run A can never corrupt live state
    candidate = type(calibrator)()
    try:
        calibrate_v1(candidate, dtos)
    except ValueError as exc:
        return {"error": str(exc)}

    with _state_lock:
        if my_gen != _cal_gen:
            print(f"[calibrate] gen={my_gen} superseded by gen={_cal_gen}, discarding stale run")
            return {"status": "superseded", "generation": my_gen}
        calibrator = candidate
    _is_calibrated = True

    # Compute train-set Euclidean error for generalization gap check
    errs = []
    for i, s in enumerate(dtos):
        p = calibrator.map_to_screen(
            s.gaze_yaw_deg,
            s.gaze_pitch_deg,
            s.head_yaw_deg,
            s.head_pitch_deg,
            s.head_roll_deg,
            s.face_distance_cm,
            float(i * 33),
            s.left_iris_dx,
            s.left_iris_dy,
            s.right_iris_dx,
            s.right_iris_dy,
        )
        errs.append(math.hypot(p.x_px - s.target_x_px, p.y_px - s.target_y_px))
    _train_mean_euclid = float(np.mean(errs))
    return {"status": "calibrated", "samples": len(dtos), "train_mean_euclidean_px": _train_mean_euclid, "alpha_x": calibrator.chosen_alpha_x, "alpha_y": calibrator.chosen_alpha_y}


@app.post("/evaluate")
def evaluate(samples: list[EvalSamplePayload], px_per_cm: float = 37.8, hit_radius_px: float = 100.0) -> dict[str, Any]:
    if not samples:
        return {"error": "No evaluation samples provided"}

    tx = np.array([s.target_x_px for s in samples])
    ty = np.array([s.target_y_px for s in samples])
    px = np.array([s.pred_x_px for s in samples])
    py = np.array([s.pred_y_px for s in samples])
    dist_cm = np.array([max(s.face_distance_cm, 1.0) for s in samples])

    euclid = np.hypot(px - tx, py - ty)
    err_cm = euclid / px_per_cm
    angular_deg = np.degrees(np.arctan2(err_cm, dist_cm))
    mean_euclid = float(np.mean(euclid))
    print('[evaluate] per-point residuals:')
    for i in range(len(samples)):
        print(f'  pt{i+1}: target=({tx[i]:.0f}, {ty[i]:.0f}) pred=({px[i]:.0f}, {py[i]:.0f}) err=({px[i]-tx[i]:+.0f}, {py[i]-ty[i]:+.0f}) euclid={euclid[i]:.0f}px')

    return {
        "count": len(samples),
        "euclidean_mean_px": mean_euclid,
        "euclidean_median_px": float(np.median(euclid)),
        "euclidean_p95_px": float(np.percentile(euclid, 95)),
        "angular_mean_deg": float(np.mean(angular_deg)),
        "hit_rate_pct": float(np.mean(euclid <= hit_radius_px) * 100.0),
        "hit_radius_px": hit_radius_px,
        "generalization_gap_px": (
            mean_euclid - _train_mean_euclid if _train_mean_euclid is not None else None
        ),
        "tracking_availability_pct": min(100.0, max(0.0, (_detected_frames / _total_frames) * 100.0)) if _total_frames > 0 else 0.0,
        "x_metrics": _regression_metrics(tx, px),
        "y_metrics": _regression_metrics(ty, py),
    }




class RecenterPayload(BaseModel):
    pred_x_px: float
    pred_y_px: float
    target_x_px: float
    target_y_px: float


@app.post("/recenter")
def recenter(samples: list[RecenterPayload]) -> dict[str, Any]:
    global _offset_x, _offset_y
    if not samples:
        return {"error": "No recenter samples provided"}
    raw_ox = float(np.median([s.pred_x_px - s.target_x_px for s in samples]))
    raw_oy = float(np.median([s.pred_y_px - s.target_y_px for s in samples]))
    # Clamp to +-60 px so a single bad hold/blink can never corrupt the whole screen
    # Re-enable recenter now that pure denormalized gaze has ~22px scatter on both axes
    if os.getenv("DISABLE_RECENTER") == "1":
        _offset_x, _offset_y = 0.0, 0.0
    elif len(samples) >= 8:
        # Stronger damping (0.8x) + wider +-200 px clamp now that recenter collects more frames
        _offset_x = float(np.clip(0.8 * raw_ox, -200.0, 200.0))
        _offset_y = float(np.clip(0.8 * raw_oy, -200.0, 200.0))
    print(f"[recenter] n={len(samples)} raw=({raw_ox:.1f}, {raw_oy:.1f}) clamped=({_offset_x:.1f}, {_offset_y:.1f})")
    return {"status": "recentered", "offset_x_px": _offset_x, "offset_y_px": _offset_y, "raw_offset_x_px": raw_ox, "raw_offset_y_px": raw_oy}


@app.websocket("/ws/gaze")
async def gaze_stream(websocket: WebSocket) -> None:
    global _latest_features, _total_frames, _detected_frames
    global _active_ws
    if _active_ws is not None and _active_ws is not websocket:
        try:
            await _active_ws.close(code=4000, reason="Replaced by newer session")
        except Exception:
            pass
    _active_ws = websocket
    await websocket.accept()
    try:
        while True:
            t0 = time.perf_counter()
            frame = capture_frame_v1(capturer)
            _total_frames += 1

            if frame is not None:
                _detected_frames += 1
                angle = predict_gaze_v1(
                    predictor,
                    frame.face_crop.data,
                    frame.face_crop.width,
                    frame.face_crop.height,
                    frame.face_crop.channels,
                norm_rot=frame.head_pose.norm_rot,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0

                payload: dict[str, Any] = {
                    "detected": True,
                    "calibrated": _is_calibrated,
                    "timestamp_ms": frame.timestamp_ms,
                    "latency_ms": round(latency_ms, 2),
                    "gaze_yaw_deg": angle.yaw_deg,
                    "gaze_pitch_deg": angle.pitch_deg,
                    "gaze_confidence": angle.confidence,
                    "head_yaw_deg": frame.head_pose.yaw_deg,
                    "head_pitch_deg": frame.head_pose.pitch_deg,
                    "head_roll_deg": frame.head_pose.roll_deg,
                    "face_distance_cm": frame.head_pose.face_distance_cm,
                    "left_iris_dx": frame.head_pose.left_iris_dx,
                    "left_iris_dy": frame.head_pose.left_iris_dy,
                    "right_iris_dx": frame.head_pose.right_iris_dx,
                    "right_iris_dy": frame.head_pose.right_iris_dy,
                }
                if _is_calibrated:
                    point = calibrator.map_to_screen(
                        angle.yaw_deg,
                        angle.pitch_deg,
                        frame.head_pose.yaw_deg,
                        frame.head_pose.pitch_deg,
                        frame.head_pose.roll_deg,
                        frame.head_pose.face_distance_cm,
                        frame.timestamp_ms,
                        frame.head_pose.left_iris_dx,
                        frame.head_pose.left_iris_dy,
                        frame.head_pose.right_iris_dx,
                        frame.head_pose.right_iris_dy,
                    )
                    pt_dict = asdict(point)
                    pt_dict["x_px"] -= _offset_x
                    pt_dict["y_px"] -= _offset_y
                    payload.update(pt_dict)
                _latest_features = payload
                await websocket.send_json(payload)
            else:
                await websocket.send_json({"detected": False, "timestamp_ms": time.time() * 1000.0})

            await asyncio.sleep(1 / 30)
    except WebSocketDisconnect:
        pass
