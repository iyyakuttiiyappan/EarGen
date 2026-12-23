from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class EarSideClassifier(nn.Module):
    """Lightweight left/right ear classifier.

    The model is intentionally small so it can be trained quickly from the
    limited labeled-side subset available in the ear datasets.
    """

    def __init__(self, width: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 3, stride=2, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(width * 4, width * 4, 3, stride=2, padding=1),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(width * 4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return F.softmax(self.forward(x), dim=1)


SIDE_TO_INDEX = {"left": 0, "right": 1}
INDEX_TO_SIDE = {0: "left", 1: "right"}


def load_side_classifier(ckpt_path: str, device: str = "cpu", width: Optional[int] = None) -> EarSideClassifier:
    state = torch.load(ckpt_path, map_location=device)
    meta = state.get("meta", {}) if isinstance(state, dict) else {}
    model = EarSideClassifier(width=int(width or meta.get("width", 32)))
    model.load_state_dict(state["side_classifier"] if isinstance(state, dict) and "side_classifier" in state else state)
    model.to(device).eval()
    return model
