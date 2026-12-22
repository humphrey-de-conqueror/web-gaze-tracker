import pathlib
import numpy as np
import ptgaze
import torch
import torchvision.transforms as T
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from safetensors.torch import load_file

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

        weights_path = hf_hub_download(
            repo_id="hysts/ptgaze-eth-xgaze-resnet18",
            filename="model.safetensors",
        )
        state_dict = load_file(weights_path, device=str(self._device))
        self._model.load_state_dict(state_dict)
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
        norm_rot: tuple[float, ...] | None = None,
    ) -> GazeAngleDTO:
        img = np.frombuffer(crop_bytes, dtype=np.uint8).reshape((height, width, channels))
        tensor = self._transform(img).unsqueeze(0).to(self._device)

        # ETH-XGaze outputs [pitch, yaw] in radians
        pred = self._model(tensor).squeeze(0).cpu().numpy()
        pitch_rad, yaw_rad = float(pred[0]), float(pred[1])
        if norm_rot is not None and len(norm_rot) == 9:
            R_norm = np.array(norm_rot, dtype=np.float64).reshape(3, 3)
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

        return GazeAngleDTO(yaw_deg=yaw_deg, pitch_deg=pitch_deg, confidence=1.0)
