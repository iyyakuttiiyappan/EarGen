"""
data/dataset.py
PyTorch datasets and image transforms used by the encoder and diffusion stages.

The module now includes a lightweight fallback path when albumentations is not
installed, which also makes the test suite easier to run on CPU-only systems.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
except Exception:  # pragma: no cover - fallback only used when albumentations is unavailable
    A = None
    ToTensorV2 = None


def _normalise_tensor(img: np.ndarray, mean: Tuple[float, float, float], std: Tuple[float, float, float]) -> torch.Tensor:
    img = img.astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(img, (2, 0, 1)))
    mean_t = torch.tensor(mean, dtype=tensor.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean_t) / std_t


class _FallbackEncoderTransform:
    def __init__(self, image_size: int = 128, augment: bool = True):
        self.image_size = image_size
        self.augment = augment

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        img = image.copy()
        if self.augment:
            if random.random() < 0.20:
                crop = int(self.image_size * 0.94)
                max_y = max(0, img.shape[0] - crop)
                max_x = max(0, img.shape[1] - crop)
                y = random.randint(0, max_y) if max_y > 0 else 0
                x = random.randint(0, max_x) if max_x > 0 else 0
                img = img[y:y + crop, x:x + crop]
            if random.random() < 0.35:
                angle = random.uniform(-7, 7)
                center = (img.shape[1] / 2.0, img.shape[0] / 2.0)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT_101)
            if random.random() < 0.15:
                img = cv2.GaussianBlur(img, (3, 3), 0)
        img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        return _normalise_tensor(img, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))


class _FallbackDiffusionTransform:
    def __init__(self, image_size: int = 128):
        self.image_size = image_size

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        img = image.copy()
        img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 127.5 - 1.0
        return torch.from_numpy(np.transpose(img, (2, 0, 1)))


class _AlbumentationsAdapter:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        return self.transform(image=image)["image"]


def encoder_augmentations(image_size: int = 128):
    if A is None:
        return _FallbackEncoderTransform(image_size=image_size, augment=True)
    return _AlbumentationsAdapter(
        A.Compose([
            A.RandomCrop(height=int(image_size * 0.94), width=int(image_size * 0.94), p=0.20),
            A.Resize(image_size, image_size),
            A.Rotate(limit=7, p=0.35),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5)),
                A.MotionBlur(blur_limit=3),
            ], p=0.15),
            A.RandomBrightnessContrast(brightness_limit=0.10, contrast_limit=0.10, p=0.25),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    )


def encoder_val_augmentations(image_size: int = 128):
    if A is None:
        return _FallbackEncoderTransform(image_size=image_size, augment=False)
    return _AlbumentationsAdapter(
        A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    )


def diffusion_augmentations(image_size: int = 128):
    if A is None:
        return _FallbackDiffusionTransform(image_size=image_size)
    return _AlbumentationsAdapter(
        A.Compose([
            A.Resize(image_size, image_size),
            A.RandomBrightnessContrast(brightness_limit=0.06, contrast_limit=0.06, p=0.20),
            A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ToTensorV2(),
        ])
    )


class EarEncoderDataset(Dataset):
    """Dataset for ArcFace encoder training."""

    def __init__(
        self,
        manifest_path: str | Path,
        image_size: int = 128,
        augment: bool = True,
    ):
        self.manifest_path = Path(manifest_path)
        self.manifest_root = self.manifest_path.parent.parent

        with open(self.manifest_path) as f:
            manifest: Dict[str, List[str]] = json.load(f)

        self.identities = sorted(manifest.keys())
        self.id_to_label = {iid: i for i, iid in enumerate(self.identities)}
        self.num_classes = len(self.identities)

        self.samples: List[Tuple[Path, int]] = []
        self.labels: List[int] = []
        for iid, paths in manifest.items():
            label = self.id_to_label[iid]
            for p in paths:
                self.samples.append((self.manifest_root / p, label))
                self.labels.append(label)

        self.transform = encoder_augmentations(image_size) if augment else encoder_val_augmentations(image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        img = np.array(Image.open(img_path).convert("RGB"))
        return self.transform(img), label


class EarDiffusionDataset(Dataset):
    """Triplet-style dataset for diffusion training."""

    def __init__(
        self,
        manifest_path: str | Path,
        attribute_prompts: List[str],
        image_size: int = 128,
    ):
        self.manifest_path = Path(manifest_path)
        self.manifest_root = self.manifest_path.parent.parent

        with open(self.manifest_path) as f:
            manifest: Dict[str, List[str]] = json.load(f)

        self.manifest = {k: v for k, v in manifest.items() if len(v) >= 2}
        self.identities = sorted(self.manifest.keys())
        if len(self.identities) < 2:
            raise ValueError("Diffusion training needs at least two identities with at least two images each.")

        self.samples: List[Tuple[str, str]] = []
        for iid, paths in self.manifest.items():
            for p in paths:
                self.samples.append((iid, p))

        self.attribute_prompts = attribute_prompts
        self.transform = diffusion_augmentations(image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def _load(self, rel_path: str) -> torch.Tensor:
        img = np.array(Image.open(self.manifest_root / rel_path).convert("RGB"))
        return self.transform(img)

    def __getitem__(self, idx: int):
        iid, anchor_path = self.samples[idx]
        candidates = [p for p in self.manifest[iid] if p != anchor_path]
        pos_path = random.choice(candidates) if candidates else anchor_path

        other_ids = [i for i in self.identities if i != iid]
        neg_id = random.choice(other_ids)
        neg_path = random.choice(self.manifest[neg_id])

        anchor = self._load(anchor_path)
        positive = self._load(pos_path)
        negative = self._load(neg_path)
        prompt = random.choice(self.attribute_prompts)
        return {
            "anchor": anchor,
            "positive": positive,
            "negative": negative,
            "prompt": prompt,
            "identity_id": iid,
        }
