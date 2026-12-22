import io
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, UploadFile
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

MODEL_PATH = Path("models/l2cs_fp16.xml")
core = Core()
compiled_model: Any = None
active_device: str | None = None

# L2CS-Net Gaze360: 90 bins spanning [-180, +180) deg at 4 deg/bin
_IDX_TENSOR = np.arange(90, dtype=np.float32)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

if MODEL_PATH.exists():
    device = "NPU" if "NPU" in core.available_devices else "CPU"
    compiled_model = core.compile_model(str(MODEL_PATH), device)
    active_device = device
    print(f"[npu_server] Loaded {MODEL_PATH} on {active_device}")
else:
    print(f"[npu_server] Model not found at {MODEL_PATH} (running in health-check mode)")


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
        "active_device": active_device,
        "model_path": str(MODEL_PATH),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    if compiled_model is None:
        return {"error": f"Place exported model at {MODEL_PATH} first."}

    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB").resize((448, 448))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = ((arr - _MEAN) / _STD).transpose(2, 0, 1)[None, ...]

    t0 = time.perf_counter()
    out = compiled_model([arr])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    outputs = [np.asarray(v) for v in out.values()]
    # L2CS.forward returns (pre_yaw_gaze, pre_pitch_gaze)
    yaw_deg, yaw_conf = _softmax_to_deg_and_conf(outputs[0])
    pitch_deg, pitch_conf = _softmax_to_deg_and_conf(outputs[1])

    return {
        "device": active_device,
        "yaw_deg": round(yaw_deg, 3),
        "pitch_deg": round(pitch_deg, 3),
        "confidence": round(min(yaw_conf, pitch_conf), 4),
        "latency_ms": round(latency_ms, 2),
    }
