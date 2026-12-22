from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from openvino import Core
from PIL import Image
import io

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

if MODEL_PATH.exists():
    device = "NPU" if "NPU" in core.available_devices else "CPU"
    compiled_model = core.compile_model(str(MODEL_PATH), device)
    active_device = device
    print(f"[npu_server] Loaded {MODEL_PATH} on {active_device}")
else:
    print(f"[npu_server] Model not found at {MODEL_PATH} (running in health-check mode)")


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
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB").resize((448, 448))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    # ImageNet normalization expected by L2CS-Net (ResNet-50)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = ((arr - mean) / std).transpose(2, 0, 1)[None, ...]

    if compiled_model is None:
        return {"error": f"Place exported model at {MODEL_PATH} first."}

    out = compiled_model([arr])
    outputs = [np.asarray(v) for v in out.values()]
    return {"device": active_device, "raw_output_shapes": [list(o.shape) for o in outputs]}
