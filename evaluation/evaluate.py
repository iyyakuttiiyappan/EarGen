"""
evaluation/evaluate.py
Stage 7: downstream evaluation and synthetic-identity audit.

Key revision in this bundle:
The previous evaluation stage trained a new verification encoder from scratch on
filtered synthetic identities only. That setup severely underestimated the value
of the synthetic data because it discarded the stage-2 real-ear encoder and
forced the verifier to learn from a small, domain-shifted synthetic set alone.

This version instead:
- keeps the direct synthetic-identity audit
- evaluates the stage-2 real baseline on the real hold-out split
- adapts the stage-2 encoder on a mixed real+synthetic adaptation set
- uses an internal real-image validation split to decide whether adaptation
  actually helped before reporting hold-out results
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from utils.compat import roc_curve_binary, tensor_to_numpy
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import EarEncoderDataset, encoder_val_augmentations
from filtering.filter import extract_embeddings, summarize_manifest
from models.encoder import ArcFaceLoss, EarIDEncoder, load_encoder
from training.metric_learning import BalancedIdentityBatchSampler, BatchHardTripletLoss
from utils.checkpoint import save_checkpoint
from utils.logger import get_logger
from utils.metrics import compute_rank1_accuracy
from utils.paths import ensure_run_dirs

logger = get_logger("evaluate")


def _sanitize_embedding_tensor(embs: torch.Tensor) -> torch.Tensor:
    if embs.numel() == 0:
        return embs
    if embs.ndim == 1:
        embs = embs.unsqueeze(0)
    cleaned = torch.nan_to_num(embs, nan=0.0, posinf=0.0, neginf=0.0)
    return F.normalize(cleaned, p=2, dim=1)


def _sanitize_score_vector(scores: np.ndarray) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return arr
    return arr[np.isfinite(arr)]


def _prepare_eval_views(image: np.ndarray, image_size: int, center_crop_fraction: float | None) -> torch.Tensor:
    transform = encoder_val_augmentations(image_size)
    views = [transform(image)]
    if center_crop_fraction is not None and 0.0 < float(center_crop_fraction) < 1.0:
        h, w = image.shape[:2]
        frac = float(center_crop_fraction)
        ch = max(1, int(round(h * frac)))
        cw = max(1, int(round(w * frac)))
        y1 = max(0, (h - ch) // 2)
        x1 = max(0, (w - cw) // 2)
        crop = image[y1:y1 + ch, x1:x1 + cw]
        views.append(transform(crop))
    return torch.stack(views, dim=0)


@torch.no_grad()
def extract_embeddings_tta(image_paths: List[Path], encoder, image_size: int, device: str, center_crop_fraction: float | None = None) -> torch.Tensor:
    all_embs = []
    for path in image_paths:
        image = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        views = _prepare_eval_views(image, image_size, center_crop_fraction).to(device)
        embs = _sanitize_embedding_tensor(encoder(views))
        pooled = _sanitize_embedding_tensor(embs.mean(dim=0, keepdim=True)).cpu()
        all_embs.append(pooled)
    return torch.cat(all_embs, dim=0) if all_embs else torch.empty(0, getattr(encoder, "embedding_dim", 512))


def compute_eer(labels: np.ndarray, scores: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    fpr, tpr, _ = roc_curve_binary(labels, scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    return eer, fpr, tpr


def compute_tar_at_far(labels: np.ndarray, scores: np.ndarray, target_far: float = 0.001) -> float:
    fpr, tpr, _ = roc_curve_binary(labels, scores)
    if target_far <= fpr.min():
        return float(tpr[0])
    if target_far >= fpr.max():
        return float(tpr[-1])
    return float(np.interp(target_far, fpr, tpr))


def compute_rank1_from_embeddings(gallery_embs: torch.Tensor, gallery_labels: np.ndarray, probe_embs: torch.Tensor, probe_labels: np.ndarray) -> float | None:
    if probe_embs.numel() == 0 or len(probe_labels) == 0:
        return None
    gallery_embs = _sanitize_embedding_tensor(gallery_embs)
    probe_embs = _sanitize_embedding_tensor(probe_embs)
    sim = torch.nan_to_num(probe_embs @ gallery_embs.T, nan=-1.0, posinf=1.0, neginf=-1.0)
    pred_labels = gallery_labels[tensor_to_numpy(sim.argmax(dim=1).cpu(), dtype=np.int64)]
    return float((pred_labels == probe_labels).sum() / max(1, len(probe_labels)))


def compute_verification_metrics(embs: torch.Tensor, labels: np.ndarray) -> Dict[str, object]:
    embs = _sanitize_embedding_tensor(embs)
    embs_np = tensor_to_numpy(embs, dtype=np.float32)
    embs_np = np.nan_to_num(embs_np, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    sim_matrix = np.nan_to_num(embs_np @ embs_np.T, nan=0.0, posinf=1.0, neginf=-1.0)
    genuine_scores, impostor_scores = [], []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            score = float(sim_matrix[i, j])
            if not np.isfinite(score):
                continue
            if labels[i] == labels[j]:
                genuine_scores.append(score)
            else:
                impostor_scores.append(score)
    genuine = _sanitize_score_vector(np.array(genuine_scores, dtype=np.float64))
    impostor = _sanitize_score_vector(np.array(impostor_scores, dtype=np.float64))
    all_scores = np.concatenate([genuine, impostor]) if len(genuine) or len(impostor) else np.array([0.0, 1.0])
    all_labels = np.concatenate([np.ones(len(genuine)), np.zeros(len(impostor))]) if len(genuine) or len(impostor) else np.array([1, 0])
    eer, fpr, tpr = compute_eer(all_labels, all_scores)
    tar = compute_tar_at_far(all_labels, all_scores, target_far=0.001)
    return {
        "eer": eer,
        "tar_at_far_0_1": tar,
        "n_genuine_pairs": int(len(genuine)),
        "n_impostor_pairs": int(len(impostor)),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "genuine_scores": genuine.tolist()[:5000],
        "impostor_scores": impostor.tolist()[:5000],
    }


def load_manifest_summary(manifest_path: str | Path) -> Dict[str, int]:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return summarize_manifest({})
    with open(manifest_path) as f:
        manifest = json.load(f)
    return summarize_manifest(manifest)


def load_manifest(manifest_path: str | Path) -> Dict[str, List[str]]:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return {}
    with open(manifest_path) as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def write_manifest(manifest_path: str | Path, manifest: Dict[str, List[str]]) -> None:
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)


def _cap_manifest_images(
    manifest: Dict[str, List[str]],
    *,
    max_per_id: int | None,
    seed: int,
) -> Dict[str, List[str]]:
    if not max_per_id or int(max_per_id) <= 0:
        return {iid: list(paths) for iid, paths in manifest.items()}
    rng = random.Random(seed)
    capped: Dict[str, List[str]] = {}
    for iid in sorted(manifest.keys()):
        paths = list(manifest[iid])
        if len(paths) > int(max_per_id):
            rng.shuffle(paths)
            paths = sorted(paths[: int(max_per_id)])
        capped[iid] = paths
    return capped


def _split_real_manifest_for_adaptation(
    real_manifest: Dict[str, List[str]],
    *,
    val_fraction: float,
    min_val_images_per_id: int,
    max_val_images_per_id: int | None,
    max_train_images_per_id: int | None,
    seed: int,
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    rng = random.Random(seed)
    train_manifest: Dict[str, List[str]] = {}
    val_manifest: Dict[str, List[str]] = {}

    for iid in sorted(real_manifest.keys()):
        paths = list(real_manifest[iid])
        if len(paths) < 2:
            train_manifest[iid] = paths
            continue
        rng.shuffle(paths)
        n_val = max(int(min_val_images_per_id), int(round(len(paths) * float(val_fraction))))
        n_val = min(n_val, len(paths) - 1)
        if max_val_images_per_id and int(max_val_images_per_id) > 0:
            n_val = min(n_val, int(max_val_images_per_id))
        val_paths = sorted(paths[:n_val])
        train_paths = paths[n_val:]
        if max_train_images_per_id and int(max_train_images_per_id) > 0 and len(train_paths) > int(max_train_images_per_id):
            rng.shuffle(train_paths)
            train_paths = sorted(train_paths[: int(max_train_images_per_id)])
        else:
            train_paths = sorted(train_paths)
        if train_paths:
            train_manifest[iid] = train_paths
        if val_paths:
            val_manifest[iid] = val_paths
    return train_manifest, val_manifest


def build_adaptation_manifests(cfg) -> Dict[str, object]:
    dirs = ensure_run_dirs(cfg)
    seed = int(cfg.data.seed)

    include_real = bool(cfg.evaluation.get("include_real_train_for_adaptation", True))
    include_synthetic = bool(cfg.evaluation.get("include_filtered_synthetic_for_adaptation", True))

    real_manifest = load_manifest(dirs.manifests / "train_manifest.json") if include_real else {}
    synthetic_manifest = load_manifest(dirs.manifests / "filtered_manifest.json") if include_synthetic else {}

    real_train_manifest, real_val_manifest = _split_real_manifest_for_adaptation(
        real_manifest,
        val_fraction=float(cfg.evaluation.get("adaptation_val_fraction", 0.20)),
        min_val_images_per_id=int(cfg.evaluation.get("adaptation_min_val_images_per_id", 1)),
        max_val_images_per_id=cfg.evaluation.get("adaptation_max_real_val_images_per_id"),
        max_train_images_per_id=cfg.evaluation.get("adaptation_max_real_train_images_per_id"),
        seed=seed,
    )

    synthetic_train_manifest = _cap_manifest_images(
        synthetic_manifest,
        max_per_id=cfg.evaluation.get("adaptation_max_synthetic_train_images_per_id"),
        seed=seed + 17,
    )

    adaptation_train_manifest: Dict[str, List[str]] = {iid: list(paths) for iid, paths in real_train_manifest.items()}
    for iid, paths in synthetic_train_manifest.items():
        existing = list(adaptation_train_manifest.get(iid, []))
        combined = existing + [p for p in paths if p not in existing]
        adaptation_train_manifest[iid] = combined

    adaptation_train_path = dirs.manifests / "adaptation_train_manifest.json"
    adaptation_val_path = dirs.manifests / "adaptation_val_manifest.json"
    write_manifest(adaptation_train_path, adaptation_train_manifest)
    write_manifest(adaptation_val_path, real_val_manifest)

    summary = {
        "adaptation_train_manifest": str(adaptation_train_path),
        "adaptation_val_manifest": str(adaptation_val_path),
        "include_real_train_for_adaptation": include_real,
        "include_filtered_synthetic_for_adaptation": include_synthetic,
        "real_train_summary": summarize_manifest(real_train_manifest),
        "synthetic_train_summary": summarize_manifest(synthetic_train_manifest),
        "adaptation_train_summary": summarize_manifest(adaptation_train_manifest),
        "adaptation_val_summary": summarize_manifest(real_val_manifest),
    }
    with open(dirs.verification / "adaptation_manifest_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def evaluate_manifest_rank1(cfg, encoder_ckpt: str, manifest_path: str | Path) -> Dict[str, object]:
    manifest = load_manifest(manifest_path)
    if not manifest:
        return {"status": "skipped", "reason": "manifest empty", "rank1": None, "num_images": 0, "num_ids": 0}

    device = cfg.experiment.device if torch.cuda.is_available() else "cpu"
    dataset = EarEncoderDataset(manifest_path, image_size=cfg.data.image_size, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=max(1, int(cfg.evaluation.batch_size)),
        shuffle=False,
        num_workers=int(cfg.data.num_workers),
        pin_memory=(device == "cuda"),
    )
    encoder = load_encoder(
        encoder_ckpt,
        cfg=None,
        device=device,
        backbone=cfg.evaluation.backbone,
        embedding_dim=int(cfg.evaluation.embedding_dim),
    )
    encoder.eval()

    all_embs = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            embs = encoder(images)
            all_embs.append(embs.cpu())
            all_labels.append(labels.cpu())

    if not all_embs:
        return {"status": "skipped", "reason": "no embeddings", "rank1": None, "num_images": 0, "num_ids": 0}

    embs = torch.cat(all_embs, dim=0)
    labels = torch.cat(all_labels, dim=0)
    rank1 = compute_rank1_accuracy(embs, labels)
    return {
        "status": "ok",
        "rank1": float(rank1),
        "num_images": int(len(dataset)),
        "num_ids": int(dataset.num_classes),
    }


def synthetic_training_is_feasible(
    manifest_summary: Dict[str, int],
    min_ids: int = 2,
    min_images: int = 8,
) -> Tuple[bool, str]:
    num_ids = int(manifest_summary.get("num_ids", 0))
    num_images = int(manifest_summary.get("num_images", 0))
    if num_ids < int(min_ids):
        return False, f"filtered synthetic set has num_ids={num_ids}, requires at least {int(min_ids)}"
    if num_images < int(min_images):
        return False, f"filtered synthetic set has num_images={num_images}, requires at least {int(min_images)}"
    return True, "ok"


def train_verification_model(cfg) -> Dict[str, object]:
    dirs = ensure_run_dirs(cfg)
    device = torch.device(cfg.experiment.device if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    use_amp = device.type == "cuda"

    adaptation_info = build_adaptation_manifests(cfg)
    adaptation_train_manifest = Path(adaptation_info["adaptation_train_manifest"])
    adaptation_val_manifest = Path(adaptation_info["adaptation_val_manifest"])

    syn_dataset = EarEncoderDataset(adaptation_train_manifest, image_size=cfg.data.image_size, augment=True)
    if len(syn_dataset) <= 0:
        raise ValueError("adaptation_train_manifest.json contains zero images; cannot train verification model")
    if int(syn_dataset.num_classes) <= 0:
        raise ValueError("adaptation_train_manifest.json contains zero identities; cannot train verification model")

    batch_size = int(cfg.evaluation.batch_size)
    use_balanced_sampler = bool(cfg.evaluation.get("use_balanced_sampler", True))
    samples_per_identity = int(cfg.evaluation.get("samples_per_identity", 4))
    batches_per_epoch = cfg.evaluation.get("batches_per_epoch")
    if use_balanced_sampler:
        batch_sampler = BalancedIdentityBatchSampler(
            syn_dataset.labels,
            batch_size=batch_size,
            samples_per_identity=samples_per_identity,
            seed=int(cfg.data.seed) + 101,
            num_batches=batches_per_epoch,
        )
        loader = DataLoader(
            syn_dataset,
            batch_sampler=batch_sampler,
            num_workers=int(cfg.data.num_workers),
            pin_memory=pin_memory,
        )
    else:
        loader = DataLoader(
            syn_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=int(cfg.data.num_workers),
            pin_memory=pin_memory,
            drop_last=len(syn_dataset) >= batch_size,
        )

    init_from_stage2 = bool(cfg.evaluation.get("init_from_stage2_encoder", True))
    stage2_ckpt = dirs.checkpoints / "earid_encoder.pth"
    if init_from_stage2 and stage2_ckpt.exists():
        verif_encoder = load_encoder(
            str(stage2_ckpt),
            cfg=None,
            device=str(device),
            backbone=cfg.evaluation.backbone,
            embedding_dim=int(cfg.evaluation.embedding_dim),
        )
        encoder_init = "stage2_real_encoder"
    else:
        verif_encoder = EarIDEncoder(
            backbone=cfg.evaluation.backbone,
            embedding_dim=int(cfg.evaluation.embedding_dim),
            pretrained=True,
        ).to(device)
        encoder_init = "imagenet_pretrained"

    arcface = ArcFaceLoss(
        embedding_dim=int(cfg.evaluation.embedding_dim),
        num_classes=syn_dataset.num_classes,
        scale=float(cfg.evaluation.arcface_scale),
        margin=float(cfg.evaluation.arcface_margin),
    ).to(device)

    base_lr = float(cfg.evaluation.lr)
    backbone_lr_scale = float(cfg.evaluation.get("backbone_lr_scale", 0.2))
    projection_lr_scale = float(cfg.evaluation.get("projection_lr_scale", 1.0))
    arcface_lr_scale = float(cfg.evaluation.get("arcface_lr_scale", 1.0))

    params = [
        {"params": verif_encoder.backbone.parameters(), "lr": base_lr * backbone_lr_scale},
        {"params": verif_encoder.projection.parameters(), "lr": base_lr * projection_lr_scale},
        {"params": arcface.parameters(), "lr": base_lr * arcface_lr_scale},
    ]
    all_trainable_params = list(verif_encoder.parameters()) + list(arcface.parameters())

    optimizer = torch.optim.SGD(params, lr=base_lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(cfg.evaluation.epochs)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    freeze_backbone_epochs = max(0, int(cfg.evaluation.get("freeze_backbone_epochs", 0)))
    triplet_loss = BatchHardTripletLoss(margin=float(cfg.evaluation.get("triplet_margin", 0.20))).to(device)
    arcface_weight = float(cfg.evaluation.get("arcface_weight", 1.0))
    triplet_weight = float(cfg.evaluation.get("triplet_weight", 0.35))

    ckpt_path = dirs.checkpoints / "verification_model.pth"
    history_path = dirs.verification / "verification_train_history.jsonl"

    baseline_val = evaluate_manifest_rank1(cfg, str(stage2_ckpt), adaptation_val_manifest) if stage2_ckpt.exists() else {
        "status": "skipped",
        "reason": "stage2 checkpoint missing",
        "rank1": None,
        "num_images": 0,
        "num_ids": 0,
    }
    best_val_rank1 = float("-inf")
    best_epoch = 0

    for epoch in range(int(cfg.evaluation.epochs)):
        backbone_trainable = epoch >= freeze_backbone_epochs
        for p in verif_encoder.backbone.parameters():
            p.requires_grad_(backbone_trainable)

        verif_encoder.train()
        arcface.train()
        total_loss = 0.0
        total_arcface = 0.0
        total_triplet = 0.0
        for images, labels in tqdm(loader, desc=f"Verification Epoch {epoch + 1}/{cfg.evaluation.epochs}"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                embs = verif_encoder(images)
                loss_arcface = arcface(embs, labels)
                loss_triplet = triplet_loss(embs, labels)
                loss = arcface_weight * loss_arcface + triplet_weight * loss_triplet
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(all_trainable_params, 5.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
            total_arcface += float(loss_arcface.item())
            total_triplet += float(loss_triplet.item())
        scheduler.step()

        record = {
            "epoch": epoch + 1,
            "train_loss": total_loss / max(1, len(loader)),
            "train_arcface_loss": total_arcface / max(1, len(loader)),
            "train_triplet_loss": total_triplet / max(1, len(loader)),
            "lr_backbone": float(optimizer.param_groups[0]["lr"]),
            "lr_projection": float(optimizer.param_groups[1]["lr"]),
            "lr_arcface": float(optimizer.param_groups[2]["lr"]),
            "backbone_trainable": bool(backbone_trainable),
        }
        if adaptation_val_manifest.exists():
            tmp_ckpt_path = dirs.checkpoints / "verification_model_last_tmp.pth"
            save_checkpoint(
                tmp_ckpt_path,
                encoder=verif_encoder,
                meta={"backbone": cfg.evaluation.backbone, "embedding_dim": int(cfg.evaluation.embedding_dim)},
            )
            val_metrics = evaluate_manifest_rank1(cfg, str(tmp_ckpt_path), adaptation_val_manifest)
            record["val_rank1"] = val_metrics.get("rank1")
            record["val_status"] = val_metrics.get("status")
            if val_metrics.get("rank1") is not None and float(val_metrics["rank1"]) >= best_val_rank1:
                best_val_rank1 = float(val_metrics["rank1"])
                best_epoch = epoch + 1
                save_checkpoint(
                    ckpt_path,
                    encoder=verif_encoder,
                    meta={"backbone": cfg.evaluation.backbone, "embedding_dim": int(cfg.evaluation.embedding_dim)},
                )
        else:
            save_checkpoint(
                ckpt_path,
                encoder=verif_encoder,
                meta={"backbone": cfg.evaluation.backbone, "embedding_dim": int(cfg.evaluation.embedding_dim)},
            )
            best_epoch = epoch + 1
        with open(history_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    if best_epoch == 0:
        save_checkpoint(
            ckpt_path,
            encoder=verif_encoder,
            meta={"backbone": cfg.evaluation.backbone, "embedding_dim": int(cfg.evaluation.embedding_dim)},
        )

    prefer_stage2_if_no_gain = bool(cfg.evaluation.get("prefer_stage2_if_no_internal_val_gain", True))
    baseline_rank1 = baseline_val.get("rank1")
    select_adapted = True
    selection_reason = "adapted model selected by default"
    if prefer_stage2_if_no_gain and baseline_rank1 is not None and best_val_rank1 != float("-inf"):
        if float(best_val_rank1) <= float(baseline_rank1):
            select_adapted = False
            selection_reason = (
                f"adapted internal-val rank1 {best_val_rank1:.4f} did not exceed "
                f"stage2 baseline {float(baseline_rank1):.4f}"
            )
        else:
            selection_reason = (
                f"adapted internal-val rank1 improved from {float(baseline_rank1):.4f} "
                f"to {best_val_rank1:.4f}"
            )
    elif best_val_rank1 != float("-inf"):
        selection_reason = f"adapted internal-val rank1={best_val_rank1:.4f}"

    info = {
        "checkpoint": str(ckpt_path),
        "encoder_initialization": encoder_init,
        "adaptation_manifest_summary": adaptation_info,
        "internal_validation": {
            "baseline_stage2": baseline_val,
            "best_adapted_val_rank1": None if best_val_rank1 == float("-inf") else float(best_val_rank1),
            "best_epoch": int(best_epoch),
        },
        "select_adapted_for_holdout": bool(select_adapted),
        "selection_reason": selection_reason,
    }
    with open(dirs.verification / "adaptation_selection.json", "w") as f:
        json.dump(info, f, indent=2)
    logger.info(
        "[Stage 7] Adaptation model saved to %s (init=%s, select_adapted=%s)",
        ckpt_path,
        encoder_init,
        select_adapted,
    )
    return info


def evaluate_on_real(cfg, verif_ckpt: str) -> Dict[str, object]:
    dirs = ensure_run_dirs(cfg)
    device = cfg.experiment.device if torch.cuda.is_available() else "cpu"
    encoder = load_encoder(verif_ckpt, cfg=None, device=device, backbone=cfg.evaluation.backbone, embedding_dim=int(cfg.evaluation.embedding_dim))

    with open(dirs.manifests / "holdout_manifest.json") as f:
        holdout_manifest = json.load(f)

    requested_datasets = set(cfg.evaluation.get("test_datasets", []) or [])
    if requested_datasets:
        holdout_manifest = {
            iid: paths
            for iid, paths in holdout_manifest.items()
            if iid.split("__", 1)[0] in requested_datasets
        }
    if not holdout_manifest:
        raise RuntimeError("No hold-out identities matched evaluation.test_datasets.")

    all_embs = []
    all_labels = []
    int_label_map = {iid: i for i, iid in enumerate(sorted(holdout_manifest.keys()))}
    for iid, rel_paths in tqdm(holdout_manifest.items(), desc="Evaluating on hold-out"):
        paths = [dirs.root / p for p in rel_paths]
        embs = extract_embeddings_tta(
            paths,
            encoder,
            cfg.data.image_size,
            device,
            center_crop_fraction=cfg.evaluation.get("center_crop_tta_fraction", 0.92) if bool(cfg.evaluation.get("use_center_crop_tta", True)) else None,
        )
        if embs.numel() == 0:
            continue
        lbl = int_label_map[iid]
        all_embs.append(embs)
        all_labels.extend([lbl] * len(embs))

    if not all_embs:
        raise RuntimeError("No hold-out embeddings could be extracted for evaluation.")

    all_embs = torch.cat(all_embs, dim=0)
    all_labels = np.array(all_labels)

    gallery_mask = []
    seen = set()
    for lbl in all_labels:
        if lbl not in seen:
            gallery_mask.append(True)
            seen.add(lbl)
        else:
            gallery_mask.append(False)
    gallery_mask = np.array(gallery_mask)

    gallery_embs = all_embs[gallery_mask]
    gallery_labels = all_labels[gallery_mask]
    probe_embs = all_embs[~gallery_mask]
    probe_labels = all_labels[~gallery_mask]
    rank1 = compute_rank1_from_embeddings(gallery_embs, gallery_labels, probe_embs, probe_labels)
    verif = compute_verification_metrics(all_embs, all_labels)
    return {
        "rank1": None if rank1 is None else float(rank1),
        "eer": float(verif["eer"]),
        "tar_at_far_0_1": float(verif["tar_at_far_0_1"]),
        "num_test_ids": int(len(seen)),
        "num_gallery_images": int(gallery_mask.sum()),
        "num_probe_images": int((~gallery_mask).sum()),
        "n_genuine_pairs": int(verif["n_genuine_pairs"]),
        "n_impostor_pairs": int(verif["n_impostor_pairs"]),
        "roc_curve": verif["roc_curve"],
        "genuine_scores": verif["genuine_scores"],
        "impostor_scores": verif["impostor_scores"],
        "evaluated_datasets": sorted(requested_datasets) if requested_datasets else ["all_holdout"],
    }


def _parse_generated_index(rel_path: str) -> int | None:
    stem = Path(rel_path).stem
    match = re.search(r"img_(\d+)$", stem)
    if match:
        return int(match.group(1))
    return None


def run_synthetic_identity_audit(cfg) -> Dict[str, object]:
    dirs = ensure_run_dirs(cfg)
    manifest_path = dirs.manifests / "filtered_manifest.json"
    manifest_name = "filtered_manifest.json"
    if not manifest_path.exists():
        manifest_path = dirs.manifests / "generated_manifest.json"
        manifest_name = "generated_manifest.json"
    if not manifest_path.exists():
        return {
            "status": "skipped",
            "reason": "no generated or filtered manifest found",
            "source_manifest": None,
        }

    anchor_path = dirs.anchors / "synthetic_anchors.json"
    if not anchor_path.exists():
        return {
            "status": "skipped",
            "reason": "synthetic_anchors.json not found",
            "source_manifest": manifest_name,
        }

    with open(manifest_path) as f:
        manifest = json.load(f)
    if not manifest:
        return {
            "status": "skipped",
            "reason": "manifest is empty",
            "source_manifest": manifest_name,
        }

    with open(anchor_path) as f:
        anchor_data = json.load(f)

    device = cfg.experiment.device if torch.cuda.is_available() else "cpu"
    encoder = load_encoder(
        str(dirs.checkpoints / "earid_encoder.pth"),
        cfg,
        device=device,
        backbone=cfg.encoder.backbone,
        embedding_dim=int(cfg.encoder.embedding_dim),
    )
    encoder.eval()

    anchor_ids = sorted(anchor_data["anchors"].keys())
    anchor_tensor = F.normalize(torch.stack([torch.tensor(anchor_data["anchors"][iid], dtype=torch.float32) for iid in anchor_ids], dim=0), p=2, dim=1)
    anchor_index = {iid: idx for idx, iid in enumerate(anchor_ids)}

    all_embs = []
    all_labels = []
    target_variant_cosines: List[float] = []
    target_anchor_cosines: List[float] = []
    nearest_other_anchor_cosines: List[float] = []
    anchor_assignment_margins: List[float] = []
    closed_set_correct = 0
    closed_set_total = 0
    per_identity: Dict[str, Dict[str, float]] = {}

    for syn_id, rel_paths in tqdm(manifest.items(), desc="Synthetic identity audit"):
        full_paths = [dirs.root / p for p in rel_paths]
        embs = extract_embeddings(full_paths, encoder, cfg.data.image_size, device)
        if embs.numel() == 0:
            continue
        label_idx = anchor_index.get(syn_id)
        if label_idx is None:
            continue
        target_center = anchor_tensor[label_idx: label_idx + 1]
        score_matrix = embs @ anchor_tensor.T
        target_center_scores = score_matrix[:, label_idx]
        if anchor_tensor.shape[0] > 1:
            other_mask = torch.ones(anchor_tensor.shape[0], dtype=torch.bool)
            other_mask[label_idx] = False
            nearest_other_scores = score_matrix[:, other_mask].max(dim=1).values
        else:
            nearest_other_scores = torch.full_like(target_center_scores, -1.0)
        pred_idx = score_matrix.argmax(dim=1)
        closed_set_correct += int((pred_idx == label_idx).sum().item())
        closed_set_total += int(len(rel_paths))

        variant_scores = []
        for emb, rel_path, target_center_score, nearest_other_score in zip(embs, rel_paths, target_center_scores, nearest_other_scores):
            img_idx = _parse_generated_index(rel_path)
            if img_idx is not None and syn_id in anchor_data["variants"] and img_idx < len(anchor_data["variants"][syn_id]):
                target_variant = F.normalize(torch.tensor(anchor_data["variants"][syn_id][img_idx], dtype=torch.float32), p=2, dim=0)
            else:
                target_variant = target_center.squeeze(0)
            target_variant_score = float(F.cosine_similarity(emb.view(1, -1), target_variant.view(1, -1), dim=1).item())
            target_variant_cosines.append(target_variant_score)
            target_anchor_cosines.append(float(target_center_score.item()))
            nearest_other_anchor_cosines.append(float(nearest_other_score.item()))
            anchor_assignment_margins.append(float((target_center_score - nearest_other_score).item()))
            variant_scores.append(target_variant_score)

        all_embs.append(embs)
        all_labels.extend([label_idx] * embs.shape[0])
        per_identity[syn_id] = {
            "num_images": int(embs.shape[0]),
            "mean_target_variant_cosine": float(np.mean(variant_scores)) if variant_scores else 0.0,
            "mean_target_anchor_cosine": float(target_center_scores.mean().item()),
            "mean_nearest_other_anchor_cosine": float(nearest_other_scores.mean().item()),
            "mean_anchor_assignment_margin": float((target_center_scores - nearest_other_scores).mean().item()),
            "closed_set_assignment_accuracy": float((pred_idx == label_idx).float().mean().item()),
        }

    if not all_embs:
        report = {
            "status": "skipped",
            "reason": "no synthetic embeddings extracted",
            "source_manifest": manifest_name,
        }
        with open(dirs.verification / "synthetic_identity_audit.json", "w") as f:
            json.dump(report, f, indent=2)
        return report

    all_embs_tensor = torch.cat(all_embs, dim=0)
    all_labels_np = np.array(all_labels)
    pair_metrics = compute_verification_metrics(all_embs_tensor, all_labels_np)

    report = {
        "status": "ok",
        "source_manifest": manifest_name,
        "num_ids": int(len(set(all_labels))),
        "num_images": int(all_embs_tensor.shape[0]),
        "closed_set_anchor_assignment_accuracy": float(closed_set_correct / max(1, closed_set_total)),
        "mean_target_variant_cosine": float(np.mean(target_variant_cosines)) if target_variant_cosines else 0.0,
        "mean_target_anchor_cosine": float(np.mean(target_anchor_cosines)) if target_anchor_cosines else 0.0,
        "mean_nearest_other_anchor_cosine": float(np.mean(nearest_other_anchor_cosines)) if nearest_other_anchor_cosines else 0.0,
        "mean_anchor_assignment_margin": float(np.mean(anchor_assignment_margins)) if anchor_assignment_margins else 0.0,
        "synthetic_verification_eer": float(pair_metrics["eer"]),
        "synthetic_tar_at_far_0_1": float(pair_metrics["tar_at_far_0_1"]),
        "n_genuine_pairs": int(pair_metrics["n_genuine_pairs"]),
        "n_impostor_pairs": int(pair_metrics["n_impostor_pairs"]),
        "roc_curve": pair_metrics["roc_curve"],
        "genuine_scores": pair_metrics["genuine_scores"],
        "impostor_scores": pair_metrics["impostor_scores"],
        "target_variant_cosines": target_variant_cosines[:5000],
        "target_anchor_cosines": target_anchor_cosines[:5000],
        "nearest_other_anchor_cosines": nearest_other_anchor_cosines[:5000],
        "anchor_assignment_margins": anchor_assignment_margins[:5000],
        "per_identity": per_identity,
    }
    with open(dirs.verification / "synthetic_identity_audit.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def _metric_delta(primary: Dict[str, object] | None, baseline: Dict[str, object] | None) -> Dict[str, float | None]:
    if not primary or not baseline:
        return {"rank1_delta": None, "eer_delta": None, "tar_at_far_0_1_delta": None}
    rank1_delta = None
    if primary.get("rank1") is not None and baseline.get("rank1") is not None:
        rank1_delta = float(primary["rank1"] - baseline["rank1"])
    eer_delta = None
    if primary.get("eer") is not None and baseline.get("eer") is not None:
        eer_delta = float(primary["eer"] - baseline["eer"])
    tar_delta = None
    if primary.get("tar_at_far_0_1") is not None and baseline.get("tar_at_far_0_1") is not None:
        tar_delta = float(primary["tar_at_far_0_1"] - baseline["tar_at_far_0_1"])
    return {
        "rank1_delta": rank1_delta,
        "eer_delta": eer_delta,
        "tar_at_far_0_1_delta": tar_delta,
    }


def run_evaluation(cfg) -> Dict[str, object]:
    dirs = ensure_run_dirs(cfg)
    filtered_manifest_path = dirs.manifests / "filtered_manifest.json"
    filtered_summary = load_manifest_summary(filtered_manifest_path)
    synthetic_identity_audit = run_synthetic_identity_audit(cfg)

    stage2_ckpt = str(dirs.checkpoints / "earid_encoder.pth")
    if not Path(stage2_ckpt).exists():
        raise FileNotFoundError(
            f"Stage-2 encoder checkpoint not found at {stage2_ckpt}. Run stage 2 first or restore the checkpoint."
        )
    baseline_real_results = evaluate_on_real(cfg, stage2_ckpt)

    feasible, reason = synthetic_training_is_feasible(
        filtered_summary,
        min_ids=int(cfg.evaluation.get("min_synthetic_train_ids", 2)),
        min_images=int(cfg.evaluation.get("min_synthetic_train_images", 8)),
    )

    used_fallback = False
    train_status = "adapted_stage2_on_mixed_real_and_synthetic"
    adapted_info = None
    adapted_results = None
    primary_source = "stage2_baseline"
    primary_results = baseline_real_results

    if feasible:
        try:
            adapted_info = train_verification_model(cfg)
            adapted_ckpt = adapted_info["checkpoint"]
            adapted_results = evaluate_on_real(cfg, adapted_ckpt)
            if bool(adapted_info.get("select_adapted_for_holdout", True)):
                primary_results = adapted_results
                primary_source = "adapted_mixed_real_synthetic"
            else:
                used_fallback = True
                train_status = "adaptation_did_not_beat_stage2_on_internal_validation"
                reason = adapted_info.get("selection_reason", reason)
        except Exception as exc:
            if not bool(cfg.evaluation.get("allow_encoder_fallback", True)):
                raise
            used_fallback = True
            train_status = "fallback_to_stage2_encoder_after_adaptation_failure"
            reason = f"mixed adaptation failed: {exc}"
            logger.warning("[Stage 7] %s. Falling back to stage-2 real encoder checkpoint.", reason)
    else:
        used_fallback = True
        train_status = "skipped_synthetic_adaptation_insufficient_filtered_samples"
        logger.warning("[Stage 7] %s. Using stage-2 real encoder checkpoint as primary evaluation model.", reason)

    results = dict(primary_results)
    results.update({
        "primary_real_holdout_source": primary_source,
        "synthetic_manifest_summary": filtered_summary,
        "synthetic_train_status": train_status,
        "synthetic_training_feasible": bool(feasible),
        "synthetic_training_reason": reason,
        "used_fallback_encoder": bool(used_fallback),
        "used_encoder_checkpoint": stage2_ckpt if primary_source == "stage2_baseline" else (adapted_info or {}).get("checkpoint"),
        "baseline_stage2_real_holdout": baseline_real_results,
        "adapted_real_holdout": adapted_results,
        "adapted_vs_stage2_delta": _metric_delta(adapted_results, baseline_real_results),
        "adaptation": adapted_info,
        "synthetic_identity_audit": {
            "status": synthetic_identity_audit.get("status"),
            "source_manifest": synthetic_identity_audit.get("source_manifest"),
            "closed_set_anchor_assignment_accuracy": synthetic_identity_audit.get("closed_set_anchor_assignment_accuracy"),
            "mean_target_variant_cosine": synthetic_identity_audit.get("mean_target_variant_cosine"),
            "mean_target_anchor_cosine": synthetic_identity_audit.get("mean_target_anchor_cosine"),
            "mean_nearest_other_anchor_cosine": synthetic_identity_audit.get("mean_nearest_other_anchor_cosine"),
            "mean_anchor_assignment_margin": synthetic_identity_audit.get("mean_anchor_assignment_margin"),
            "synthetic_verification_eer": synthetic_identity_audit.get("synthetic_verification_eer"),
            "synthetic_tar_at_far_0_1": synthetic_identity_audit.get("synthetic_tar_at_far_0_1"),
        },
    })

    for path in [dirs.logs / "evaluation_results.json", dirs.verification / "evaluation_results.json"]:
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
    logger.info("[Stage 7] Results saved to %s", dirs.verification / "evaluation_results.json")
    return results
