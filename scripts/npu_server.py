import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from openvino import Core
from PIL import Image

app = FastAPI(title="WebGazeTracker NPU Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ETH_MODEL_PATH = Path("models/eth_xgaze_fp16.xml")
L2CS_MODEL_PATH = Path("models/l2cs_fp16.xml")

core = Core()
compiled_model: Any = None
active_device: str | None = None
active_model: str | None = None
active_path: Path | None = None

_IDX_TENSOR = np.arange(90, dtype=np.float32)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

device = "NPU" if "NPU" in core.available_devices else "CPU"
if ETH_MODEL_PATH.exists():
    active_path = ETH_MODEL_PATH
    active_model = "eth_xgaze"
    compiled_model = core.compile_model(str(active_path), device)
    active_device = device
    print(f"[npu_server] Loaded {active_path} (eth_xgaze) on {active_device}")
elif L2CS_MODEL_PATH.exists():
    active_path = L2CS_MODEL_PATH
    active_model = "l2cs"
    compiled_model = core.compile_model(str(active_path), device)
    active_device = device
    print(f"[npu_server] Loaded {active_path} (l2cs) on {active_device}")
else:
    print("[npu_server] No model found in models/ (running in health-check mode)")


def _softmax_to_deg_and_conf(logits: np.ndarray) -> tuple[float, float]:
    x = logits.reshape(-1).astype(np.float32)
    x = x - np.max(x)
    probs = np.exp(x)
    probs /= np.sum(probs)
    deg = float(np.sum(probs * _IDX_TENSOR) * 4.0 - 180.0)
    return deg, float(np.max(probs))


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "available_devices": core.available_devices,
        "model_loaded": compiled_model is not None,
        "active_model": active_model,
        "active_device": active_device,
        "model_path": str(active_path) if active_path else None,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    norm_rot: str | None = Form(None),
) -> dict[str, Any]:
    if compiled_model is None:
        return {"error": "No exported model found in models/."}

    raw = await file.read()
    size = 224 if active_model == "eth_xgaze" else 448
    img = Image.open(io.BytesIO(raw)).convert("RGB").resize((size, size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = ((arr - _MEAN) / _STD).transpose(2, 0, 1)[None, ...]

    t0 = time.perf_counter()
    out = compiled_model([arr])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    outputs = [np.asarray(v) for v in out.values()]
    if active_model == "eth_xgaze":
        pred = outputs[0].reshape(-1)
        pitch_rad, yaw_rad = float(pred[0]), float(pred[1])
        if norm_rot:
            rot_vals = json.loads(norm_rot)
            if len(rot_vals) == 9:
                R_norm = np.array(rot_vals, dtype=np.float64).reshape(3, 3)
                g_norm = np.array([
                    -np.cos(pitch_rad) * np.sin(yaw_rad),
                    -np.sin(pitch_rad),
                    -np.cos(pitch_rad) * np.cos(yaw_rad),
                ], dtype=np.float64)
                g_cam = R_norm.T @ g_norm
                pitch_deg = float(np.degrees(np.arcsin(np.clip(-g_cam[1], -1.0, 1.0))))
                yaw_deg = float(np.degrees(np.arctan2(-g_cam[0], -g_cam[2])))
            else:
                pitch_deg = float(np.degrees(pitch_rad))
                yaw_deg = float(np.degrees(yaw_rad))
        else:
            pitch_deg = float(np.degrees(pitch_rad))
            yaw_deg = float(np.degrees(yaw_rad))
        conf = 1.0
    else:
        # L2CS.forward returns (pre_yaw_gaze, pre_pitch_gaze)
        yaw_deg, yaw_conf = _softmax_to_deg_and_conf(outputs[0])
        pitch_deg, pitch_conf = _softmax_to_deg_and_conf(outputs[1])
        conf = min(yaw_conf, pitch_conf)

    return {
        "model": active_model,
        "device": active_device,
        "yaw_deg": round(yaw_deg, 3),
        "pitch_deg": round(pitch_deg, 3),
        "confidence": round(conf, 4),
        "latency_ms": round(latency_ms, 2),
    }
