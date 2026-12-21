import asyncio
from dataclasses import asdict
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from web_gaze_tracker.face_capture.api.contracts import capture_frame_v1
from web_gaze_tracker.face_capture.infrastructure.dummy import DummyFrameCapturer
from web_gaze_tracker.gaze_inference.api.contracts import predict_gaze_v1
from web_gaze_tracker.gaze_inference.infrastructure.dummy import DummyGazePredictor
from web_gaze_tracker.calibration.api.contracts import map_to_screen_v1
from web_gaze_tracker.calibration.infrastructure.dummy import DummyCalibrator

app = FastAPI(title="Web Gaze Tracker Service", version="0.1.0")

# Wired once at startup (later swapped via env var GAZE_MODEL_BACKEND)
capturer = DummyFrameCapturer()
predictor = DummyGazePredictor()
calibrator = DummyCalibrator()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "backend": "dummy"}


@app.websocket("/ws/gaze")
async def gaze_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            frame = capture_frame_v1(capturer)
            if frame is not None:
                angle = predict_gaze_v1(
                    predictor,
                    frame.face_crop.data,
                    frame.face_crop.width,
                    frame.face_crop.height,
                    frame.face_crop.channels,
                )
                point = map_to_screen_v1(
                    calibrator,
                    angle.yaw_deg,
                    angle.pitch_deg,
                    frame.head_pose.yaw_deg,
                    frame.head_pose.pitch_deg,
                    frame.head_pose.roll_deg,
                    frame.head_pose.face_distance_cm,
                    frame.timestamp_ms,
                )
                await websocket.send_json(asdict(point))
            await asyncio.sleep(1 / 30)  # ~30 Hz stream
    except WebSocketDisconnect:
        pass
