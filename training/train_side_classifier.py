from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from models.side_classifier import EarSideClassifier, INDEX_TO_SIDE, SIDE_TO_INDEX
from utils.logger import get_logger

logger = get_logger("side_classifier")


SideSample = Tuple[str, int] | Tuple[str, int, bool] | dict


def _sample_path_label_flip(sample: SideSample) -> Tuple[str, int, bool]:
    if isinstance(sample, dict):
        path = sample.get("path") or sample.get("image") or sample.get("image_path")
        if path is None:
            raise ValueError(f"Side sample dict is missing a path field: {sample}")
        if "label" in sample:
            label = int(sample["label"])
        else:
            side = str(sample.get("side", "unknown")).lower()
            if side not in SIDE_TO_INDEX:
                raise ValueError(f"Unrecognized side label in sample: {sample}")
            label = int(SIDE_TO_INDEX[side])
        force_flip = bool(sample.get("force_flip", False))
        return str(path), label, force_flip

    if not isinstance(sample, (tuple, list)):
        raise TypeError(f"Unsupported side sample type: {type(sample)!r}")
    if len(sample) >= 3:
        path, label, force_flip = sample[0], sample[1], sample[2]
    elif len(sample) == 2:
        path, label = sample[0], sample[1]
        force_flip = False
    else:
        raise ValueError(f"Invalid side sample: {sample}")
    return str(path), int(label), bool(force_flip)


def _sample_label(sample: SideSample) -> int:
    return _sample_path_label_flip(sample)[1]


class SideDataset(Dataset):
    def __init__(self, samples: List[SideSample], image_size: int = 96, augment: bool = False):
        self.samples = samples
        self.image_size = int(image_size)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.samples)

    def _transform(self, image: np.ndarray, label: int) -> Tuple[torch.Tensor, int]:
        img = image.copy()
        if self.augment:
            if random.random() < 0.50:
                img = np.ascontiguousarray(np.fliplr(img))
                label = 1 - label
            if random.random() < 0.30:
                angle = random.uniform(-8.0, 8.0)
                center = (img.shape[1] / 2.0, img.shape[0] / 2.0)
                mat = cv2.getRotationMatrix2D(center, angle, 1.0)
                img = cv2.warpAffine(img, mat, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT_101)
            if random.random() < 0.20:
                alpha = 1.0 + random.uniform(-0.10, 0.10)
                beta = random.uniform(-8.0, 8.0)
                img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)
        img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1)))
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype).view(3, 1, 1)
        tensor = (tensor - mean) / std
        return tensor, label

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        path, label, force_flip = _sample_path_label_flip(sample)
        img = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        if force_flip:
            img = np.ascontiguousarray(np.fliplr(img))
        return self._transform(img, int(label))


@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    preds = []
    labels = []
    for images, target in loader:
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=1)
        preds.extend(probs.argmax(dim=1).cpu().tolist())
        labels.extend(target.tolist())
    total = max(1, len(labels))
    acc = float(sum(int(p == y) for p, y in zip(preds, labels)) / total)
    per_class = {}
    for cls_idx, cls_name in INDEX_TO_SIDE.items():
        idxs = [i for i, y in enumerate(labels) if int(y) == cls_idx]
        if not idxs:
            continue
        cls_acc = sum(int(preds[i] == cls_idx) for i in idxs) / max(1, len(idxs))
        per_class[cls_name] = float(cls_acc)
    return {"accuracy": acc, "per_class_accuracy": per_class, "num_samples": int(len(labels))}


def _split_samples(samples: List[SideSample], val_fraction: float, seed: int) -> Tuple[List[SideSample], List[SideSample]]:
    rng = random.Random(int(seed))
    left = [s for s in samples if _sample_label(s) == 0]
    right = [s for s in samples if _sample_label(s) == 1]
    rng.shuffle(left)
    rng.shuffle(right)
    def _cut(cls_samples: List[Tuple[str, int]]):
        if len(cls_samples) < 2:
            return cls_samples, []
        n_val = max(1, int(round(len(cls_samples) * float(val_fraction))))
        n_val = min(n_val, len(cls_samples) - 1)
        return cls_samples[n_val:], cls_samples[:n_val]
    left_train, left_val = _cut(left)
    right_train, right_val = _cut(right)
    train = left_train + right_train
    val = left_val + right_val
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def train_side_classifier(cfg, dirs, device: torch.device) -> str | None:
    side_cfg = getattr(cfg, "side_classifier", {})
    if not bool(side_cfg.get("enabled", False)):
        logger.info("Side classifier disabled in config.")
        return None

    meta_path = dirs.manifests / "train_path_metadata.json"
    if not meta_path.exists():
        logger.warning("No train_path_metadata.json found; skipping side classifier training.")
        return None
    with open(meta_path) as f:
        meta = json.load(f)

    samples: List[Tuple[str, int] | Tuple[str, int, bool]] = []
    enable_mirror_dataset = bool(side_cfg.get("mirror_augment_dataset", True))
    for rel_path, entry in meta.items():
        side = str(entry.get("side", "unknown")).lower()
        if side not in SIDE_TO_INDEX:
            continue
        abs_path = str(dirs.root / rel_path)
        label = SIDE_TO_INDEX[side]
        samples.append((abs_path, label))
        if enable_mirror_dataset:
            samples.append((abs_path, 1 - label, True))

    min_total = int(side_cfg.get("min_labeled_samples", 40))
    min_per_class = int(side_cfg.get("min_labeled_samples_per_class", 16))
    counts = {"left": sum(1 for s in samples if _sample_label(s) == 0), "right": sum(1 for s in samples if _sample_label(s) == 1)}
    if len(samples) < min_total or min(counts.values() or [0]) < min_per_class:
        logger.warning("Insufficient labeled-side samples for side classifier: total=%d counts=%s", len(samples), counts)
        report = {
            "status": "skipped",
            "reason": "insufficient_labeled_side_samples",
            "counts": counts,
            "num_samples": int(len(samples)),
        }
        with open(dirs.verification / "side_classifier_report.json", "w") as f:
            json.dump(report, f, indent=2)
        return None

    train_samples, val_samples = _split_samples(samples, side_cfg.get("val_fraction", 0.2), int(cfg.data.seed))
    model = EarSideClassifier(width=int(side_cfg.get("width", 32))).to(device)
    train_ds = SideDataset(train_samples, image_size=int(side_cfg.get("image_size", 96)), augment=True)
    val_ds = SideDataset(val_samples, image_size=int(side_cfg.get("image_size", 96)), augment=False)
    train_loader = DataLoader(train_ds, batch_size=int(side_cfg.get("batch_size", 32)), shuffle=True, num_workers=int(cfg.data.num_workers))
    val_loader = DataLoader(val_ds, batch_size=max(8, int(side_cfg.get("batch_size", 32))), shuffle=False, num_workers=int(cfg.data.num_workers))

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(side_cfg.get("lr", 1.0e-3)), weight_decay=float(side_cfg.get("weight_decay", 1.0e-4)))
    epochs = int(side_cfg.get("epochs", 8))
    best_acc = -1.0
    best_state = None
    use_amp = bool(side_cfg.get("fp16", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    class_weights = torch.tensor([
        1.0 / max(1, counts["left"]),
        1.0 / max(1, counts["right"]),
    ], dtype=torch.float32, device=device)
    class_weights = class_weights / class_weights.sum() * 2.0

    history = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = F.cross_entropy(logits, labels, weight=class_weights)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
        metrics = _evaluate(model, val_loader, device)
        metrics.update({"epoch": int(epoch + 1), "train_loss": float(total_loss / max(1, len(train_loader)))})
        history.append(metrics)
        if metrics["accuracy"] >= best_acc:
            best_acc = float(metrics["accuracy"])
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        logger.info("Side epoch %d/%d train_loss=%.4f val_acc=%.4f", epoch + 1, epochs, metrics["train_loss"], metrics["accuracy"])

    if best_state is None:
        return None
    ckpt_path = dirs.checkpoints / str(side_cfg.get("checkpoint_name", "side_classifier.pth"))
    torch.save({"side_classifier": best_state, "meta": {"width": int(side_cfg.get("width", 32))}}, ckpt_path)
    report = {
        "status": "ok",
        "checkpoint": str(ckpt_path),
        "best_val_accuracy": float(best_acc),
        "counts": counts,
        "mirror_augment_dataset": bool(enable_mirror_dataset),
        "num_train": int(len(train_samples)),
        "num_val": int(len(val_samples)),
        "history": history,
    }
    with open(dirs.verification / "side_classifier_report.json", "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Side classifier saved to %s", ckpt_path)
    return str(ckpt_path)
