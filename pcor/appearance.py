# pcor/appearance.py
from __future__ import annotations
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights
import cv2
import numpy as np

class AppearanceEncoder(nn.Module):
    def __init__(self, device: str = "cpu"):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.feature = nn.Sequential(*list(backbone.children())[:-1])  # [B,512,1,1]
        self.proj = nn.Linear(512, 128)
        self.device = torch.device(device)
        self.to(self.device).eval()

        self.tf = T.Compose([
            T.ToTensor(),
            T.Resize((128, 128)),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])

    @torch.no_grad()
    def encode_crops(self, frame_bgr: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
        # xyxy: [N,4] float
        crops = []
        h, w = frame_bgr.shape[:2]
        for x1, y1, x2, y2 in xyxy:
            x1 = int(max(0, min(w - 1, x1)))
            y1 = int(max(0, min(h - 1, y1)))
            x2 = int(max(0, min(w - 1, x2)))
            y2 = int(max(0, min(h - 1, y2)))
            if x2 <= x1 or y2 <= y1:
                crop = np.zeros((128, 128, 3), dtype=np.uint8)
            else:
                crop = frame_bgr[y1:y2, x1:x2]
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crops.append(self.tf(crop_rgb))
        if len(crops) == 0:
            return np.zeros((0, 128), dtype=np.float32)

        x = torch.stack(crops, dim=0).to(self.device)
        f = self.feature(x).flatten(1)         # [N,512]
        z = self.proj(f)                       # [N,128]
        z = torch.nn.functional.normalize(z, dim=1)
        return z.detach().cpu().numpy()