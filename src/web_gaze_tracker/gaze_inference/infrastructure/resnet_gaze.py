import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from web_gaze_tracker.gaze_inference.api.contracts import GazeAngleDTO


class ResNetGazeBackbone(nn.Module):
    """Transfer-learning ResNet18 backbone predicting 3D gaze (yaw, pitch) in degrees."""

    def __init__(self, freeze_backbone: bool = True) -> None:
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class ResNetGazePredictor:
    """Infrastructure adapter implementing GazePredictor via PyTorch ResNet18."""

    def __init__(self, weights_path: str | None = None) -> None:
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = ResNetGazeBackbone(freeze_backbone=True).to(self._device)
        if weights_path:
            state = torch.load(weights_path, map_location=self._device)
            self._model.load_state_dict(state)
        self._model.eval()

        # Standard ImageNet normalization stats
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self._device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self._device).view(1, 3, 1, 1)

    def _preprocess(self, crop_bytes: bytes, width: int, height: int, channels: int) -> torch.Tensor:
        arr = np.frombuffer(crop_bytes, dtype=np.uint8).reshape((height, width, channels))
        tensor = torch.from_numpy(arr.copy()).to(self._device, dtype=torch.float32) / 255.0
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
        return (tensor - self._mean) / self._std

    def predict(
        self, crop_bytes: bytes, width: int, height: int, channels: int
    ) -> GazeAngleDTO:
        x = self._preprocess(crop_bytes, width, height, channels)
        with torch.no_grad():
            out = self._model(x)[0]  # (2,) -> [yaw_deg, pitch_deg]
        return GazeAngleDTO(
            yaw_deg=float(out[0].item()),
            pitch_deg=float(out[1].item()),
            confidence=1.0,
        )
