import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file
from torchvision import transforms
from torchvision.models.resnet import Bottleneck
from l2cs.model import L2CS

from web_gaze_tracker.gaze_inference.api.contracts import GazeAngleDTO


class L2CSGazePredictor:
    """Pre-trained L2CS-Net (ResNet50, Gaze360) adapter via safetensors."""

    def __init__(self, weights_path: str = "models/l2cs_gaze360_resnet50.safetensors") -> None:
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = L2CS(Bottleneck, [3, 4, 6, 3], num_bins=90).to(self._device)
        state = load_file(weights_path, device=str(self._device))
        self._model.load_state_dict(state)
        self._model.eval()

        self._softmax = nn.Softmax(dim=1)
        self._idx_tensor = torch.arange(90, dtype=torch.float32, device=self._device)
        self._transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((448, 448)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def predict(
        self, crop_bytes: bytes, width: int, height: int, channels: int
    ) -> GazeAngleDTO:
        arr = np.frombuffer(crop_bytes, dtype=np.uint8).reshape((height, width, channels))
        img = self._transform(arr).unsqueeze(0).to(self._device)

        with torch.no_grad():
            gaze_yaw, gaze_pitch = self._model(img)
            pitch_prob = self._softmax(gaze_pitch)
            yaw_prob = self._softmax(gaze_yaw)

            pitch_deg = float((torch.sum(pitch_prob * self._idx_tensor, dim=1) * 4.0 - 180.0).item())
            yaw_deg = float((torch.sum(yaw_prob * self._idx_tensor, dim=1) * 4.0 - 180.0).item())
            conf = float(min(pitch_prob.max().item(), yaw_prob.max().item()))

        return GazeAngleDTO(
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            confidence=conf,
        )
