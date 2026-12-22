import pathlib
import numpy as np
import ptgaze
import torch
import torchvision.transforms as T
from omegaconf import OmegaConf

from web_gaze_tracker.gaze_inference.api.contracts import GazeAngleDTO


class EthXGazeEstimator:
    """ETH-XGaze (ResNet-18) adapter for close-up desktop webcam gaze."""

    def __init__(self, device: str = "cpu") -> None:
        from ptgaze.models import create_model

        cfg_path = pathlib.Path(ptgaze.__file__).parent / "data" / "configs" / "eth-xgaze.yaml"
        cfg = OmegaConf.load(cfg_path)
        cfg.device = device

        self._device = torch.device(device)
        self._model = create_model(cfg)
        ckpt_path = pathlib.Path(cfg.gaze_estimator.checkpoint).expanduser()
        ckpt = torch.load(ckpt_path, map_location=self._device)
        self._model.load_state_dict(ckpt["model"])
        self._model.to(self._device)
        self._model.eval()

        self._transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.inference_mode()
    def predict(
        self,
        crop_bytes: bytes,
        width: int,
        height: int,
        channels: int,
    ) -> GazeAngleDTO:
        img = np.frombuffer(crop_bytes, dtype=np.uint8).reshape((height, width, channels))
        tensor = self._transform(img).unsqueeze(0).to(self._device)

        # ETH-XGaze outputs [pitch, yaw] in radians
        pred = self._model(tensor).squeeze(0).cpu().numpy()
        pitch_deg = float(np.degrees(pred[0]))
        yaw_deg = float(np.degrees(pred[1]))

        return GazeAngleDTO(yaw_deg=yaw_deg, pitch_deg=pitch_deg)
