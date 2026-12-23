"""
models/encoder.py
Encoder backbone and ArcFace loss for ear identity modelling.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # pragma: no cover - optional dependency
    import timm
except Exception:  # pragma: no cover
    timm = None

try:  # pragma: no cover - optional dependency
    from torchvision import models as tv_models
except Exception:  # pragma: no cover
    tv_models = None


class ArcFaceLoss(nn.Module):
    def __init__(self, embedding_dim: int, num_classes: int, scale: float = 64.0, margin: float = 0.5):
        super().__init__()
        self.scale = scale
        self.margin = margin
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        weight_norm = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(embeddings, weight_norm)
        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=1e-6))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        return F.cross_entropy(output * self.scale, labels)


class SimpleConvBackbone(nn.Module):
    """CPU-friendly fallback backbone used for tests and minimal environments."""

    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, out_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.num_features = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class TorchvisionBackboneWrapper(nn.Module):
    def __init__(self, model: nn.Module, num_features: int):
        super().__init__()
        self.model = model
        self.num_features = int(num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def _torchvision_weights(backbone: str):
    if tv_models is None:
        return None
    table = {
        "resnet18": getattr(tv_models, "ResNet18_Weights", None),
        "resnet34": getattr(tv_models, "ResNet34_Weights", None),
        "resnet50": getattr(tv_models, "ResNet50_Weights", None),
        "mobilenet_v3_small": getattr(tv_models, "MobileNet_V3_Small_Weights", None),
        "mobilenet_v3_large": getattr(tv_models, "MobileNet_V3_Large_Weights", None),
    }
    weights_enum = table.get(backbone)
    return getattr(weights_enum, "DEFAULT", None) if weights_enum is not None else None


def _make_torchvision_backbone(backbone: str, pretrained: bool) -> nn.Module:
    if tv_models is None:
        raise ImportError("torchvision models are unavailable")
    backbone = str(backbone)
    supported = {
        "resnet18": getattr(tv_models, "resnet18", None),
        "resnet34": getattr(tv_models, "resnet34", None),
        "resnet50": getattr(tv_models, "resnet50", None),
        "mobilenet_v3_small": getattr(tv_models, "mobilenet_v3_small", None),
        "mobilenet_v3_large": getattr(tv_models, "mobilenet_v3_large", None),
    }
    fn = supported.get(backbone)
    if fn is None:
        raise ValueError(f"Backbone '{backbone}' is not supported by the torchvision fallback.")

    weights = _torchvision_weights(backbone) if pretrained else None
    try:
        model = fn(weights=weights)
    except Exception:
        model = fn(weights=None)

    if backbone.startswith("resnet"):
        feat_dim = int(model.fc.in_features)
        model.fc = nn.Identity()
        return TorchvisionBackboneWrapper(model, num_features=feat_dim)
    if backbone.startswith("mobilenet_v3"):
        feat_dim = int(model.classifier[0].in_features)
        model.classifier = nn.Identity()
        return TorchvisionBackboneWrapper(model, num_features=feat_dim)
    raise ValueError(f"Backbone '{backbone}' does not have a torchvision fallback head adapter.")


def _make_backbone(backbone: str, pretrained: bool) -> nn.Module:
    backbone = str(backbone)
    if backbone == "simple_cnn":
        return SimpleConvBackbone(out_dim=256)

    if timm is not None:
        try:
            return timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        except Exception:
            pass

    if backbone in {"resnet18", "resnet34", "resnet50", "mobilenet_v3_small", "mobilenet_v3_large"}:
        return _make_torchvision_backbone(backbone, pretrained=pretrained)

    raise ImportError(
        f"Backbone '{backbone}' requires timm or a supported torchvision fallback. "
        "Install timm, or use one of: resnet18, resnet34, resnet50, mobilenet_v3_small, mobilenet_v3_large, simple_cnn."
    )


class EarIDEncoder(nn.Module):
    def __init__(
        self,
        backbone: str = "resnet50",
        embedding_dim: int = 512,
        pretrained: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.embedding_dim = embedding_dim
        self.backbone = _make_backbone(backbone, pretrained=pretrained)

        feat_dim = self.backbone.num_features
        self.projection = nn.Sequential(
            nn.BatchNorm1d(feat_dim),
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, x: torch.Tensor, normalise: bool = True) -> torch.Tensor:
        features = self.backbone(x)
        embeddings = self.projection(features)
        return F.normalize(embeddings, p=2, dim=1) if normalise else embeddings

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.forward(x, normalise=True)


def build_encoder(cfg, num_classes: int, *, backbone: Optional[str] = None, embedding_dim: Optional[int] = None):
    encoder = EarIDEncoder(
        backbone=backbone or cfg.encoder.backbone,
        embedding_dim=embedding_dim or cfg.encoder.embedding_dim,
        pretrained=cfg.encoder.pretrained,
    )
    loss_fn = ArcFaceLoss(
        embedding_dim=embedding_dim or cfg.encoder.embedding_dim,
        num_classes=num_classes,
        scale=cfg.encoder.arcface_scale,
        margin=cfg.encoder.arcface_margin,
    )
    return encoder, loss_fn


def _unwrap_encoder_state(state):
    if isinstance(state, dict) and "encoder" in state:
        return state["encoder"], state.get("meta", {})
    if isinstance(state, dict) and any(k.startswith("projection") or k.startswith("backbone") for k in state.keys()):
        return state, {}
    raise ValueError("Checkpoint does not contain an encoder state_dict.")



def load_encoder(
    ckpt_path: str,
    cfg=None,
    device: str = "cuda",
    *,
    backbone: Optional[str] = None,
    embedding_dim: Optional[int] = None,
) -> EarIDEncoder:
    state = torch.load(ckpt_path, map_location=device)
    enc_state, meta = _unwrap_encoder_state(state)

    resolved_backbone = (
        backbone
        or meta.get("backbone")
        or (cfg.encoder.backbone if cfg is not None and hasattr(cfg, "encoder") else None)
        or (cfg.evaluation.backbone if cfg is not None and hasattr(cfg, "evaluation") else None)
        or "resnet50"
    )
    resolved_embedding_dim = int(
        embedding_dim
        or meta.get("embedding_dim")
        or (cfg.encoder.embedding_dim if cfg is not None and hasattr(cfg, "encoder") else 0)
        or (cfg.evaluation.embedding_dim if cfg is not None and hasattr(cfg, "evaluation") else 0)
        or 512
    )

    encoder = EarIDEncoder(
        backbone=resolved_backbone,
        embedding_dim=resolved_embedding_dim,
        pretrained=False,
    )
    encoder.load_state_dict(enc_state)
    encoder.to(device).eval()
    return encoder
