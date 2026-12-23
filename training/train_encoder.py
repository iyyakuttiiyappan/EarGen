
"""
training/train_encoder.py
Stage 2: train the EarID encoder with hybrid ArcFace + metric learning.

This revision makes stage-2 selection closer to the real objective:
- model-selection validation is identity-disjoint by default
- encoder augmentation is more conservative for ear biometrics
- backbone learning can be warmed up more gently than the projection / ArcFace head
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from data.dataset import EarEncoderDataset
from models.encoder import build_encoder
from training.metric_learning import BalancedIdentityBatchSampler, BatchHardTripletLoss
from training.train_side_classifier import train_side_classifier
from utils.checkpoint import load_checkpoint_if_exists, save_checkpoint
from utils.logger import get_logger
from utils.metrics import compute_rank1_accuracy
from utils.paths import ensure_run_dirs, resolve_path

logger = get_logger("encoder_train")


def _module_params_are_finite(module: nn.Module) -> bool:
    for param in module.parameters():
        if not torch.isfinite(param).all():
            return False
    return True


@torch.no_grad()
def evaluate_encoder(encoder: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    encoder.eval()
    all_embs = []
    all_labels = []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        embs = encoder(images)
        all_embs.append(embs.cpu())
        all_labels.append(labels.cpu())
    if not all_embs:
        return 0.0, 0.0
    embs = torch.cat(all_embs)
    labels = torch.cat(all_labels)
    rank1 = compute_rank1_accuracy(embs, labels)
    sim = embs @ embs.T
    mask = ~torch.eye(len(labels), dtype=torch.bool)
    genuine = sim[(labels.view(-1, 1) == labels.view(1, -1)) & mask]
    impostor = sim[(labels.view(-1, 1) != labels.view(1, -1)) & mask]
    cosine_gap = float(genuine.mean().item() - impostor.mean().item()) if genuine.numel() and impostor.numel() else 0.0
    return float(rank1), cosine_gap


def _split_indices(length: int, seed: int) -> tuple[list[int], list[int]]:
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(length, generator=generator).tolist()
    val_size = max(1, int(round(length * 0.10))) if length > 1 else 1
    train_size = max(1, length - val_size)
    train_idx = indices[:train_size]
    val_idx = indices[train_size:] if train_size < length else indices[-1:]
    return train_idx, val_idx


def _subset_labels(dataset: EarEncoderDataset, indices: list[int]) -> list[int]:
    return [int(dataset.labels[i]) for i in indices]


def _load_manifest(path: Path) -> Dict[str, List[str]]:
    with open(path) as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _write_manifest(path: Path, manifest: Dict[str, List[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)


def _identity_disjoint_split(manifest: Dict[str, List[str]], *, val_fraction: float, min_val_ids: int, seed: int) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    eligible = [iid for iid, paths in sorted(manifest.items()) if len(paths) >= 2]
    if len(eligible) < max(2, min_val_ids + 1):
        return manifest, {}
    rng = random.Random(seed)
    rng.shuffle(eligible)
    n_val = max(int(round(len(eligible) * float(val_fraction))), int(min_val_ids))
    n_val = min(n_val, len(eligible) - 1)
    val_ids = set(eligible[:n_val])
    train_manifest = {iid: list(paths) for iid, paths in manifest.items() if iid not in val_ids}
    val_manifest = {iid: list(paths) for iid, paths in manifest.items() if iid in val_ids}
    return train_manifest, val_manifest


def train_encoder(cfg, dp_enabled: bool = False) -> str:
    dirs = ensure_run_dirs(cfg)
    device = torch.device(cfg.experiment.device if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    use_amp = bool(cfg.encoder.fp16) and device.type == "cuda"

    # Optional v19 side model used for laterality recovery during external benchmarking.
    side_ckpt = train_side_classifier(cfg, dirs, device)
    if side_ckpt:
        logger.info("Using side classifier checkpoint: %s", side_ckpt)

    manifest_override = cfg.encoder.get("train_manifest_path", None)
    manifest_path = resolve_path(str(manifest_override)) if manifest_override else dirs.manifests / "train_manifest.json"
    raw_manifest = _load_manifest(Path(manifest_path))
    if not raw_manifest:
        raise ValueError(f"{manifest_path} is empty. Run stage 1 again and inspect split_summary.json.")

    explicit_val_manifest = cfg.encoder.get("val_manifest_path", None)
    if explicit_val_manifest:
        train_manifest_sel = raw_manifest
        val_manifest_sel = _load_manifest(Path(resolve_path(str(explicit_val_manifest))))
    else:
        train_manifest_sel, val_manifest_sel = _identity_disjoint_split(
            raw_manifest,
            val_fraction=float(cfg.encoder.get("model_selection_val_fraction", 0.12)),
            min_val_ids=int(cfg.encoder.get("model_selection_min_val_identities", 8)),
            seed=int(cfg.data.seed),
        )
    selection_mode = "identity_disjoint"
    if not val_manifest_sel:
        selection_mode = "image_split_fallback"
        train_dataset_full = EarEncoderDataset(manifest_path, image_size=cfg.data.image_size, augment=True)
        val_dataset_full = EarEncoderDataset(manifest_path, image_size=cfg.data.image_size, augment=False)
        train_idx, val_idx = _split_indices(len(train_dataset_full), int(cfg.data.seed))
        train_ds = Subset(train_dataset_full, train_idx)
        val_ds = Subset(val_dataset_full, val_idx)
    else:
        stage2_train_manifest = dirs.manifests / "stage2_train_manifest.json"
        stage2_val_manifest = dirs.manifests / "stage2_val_manifest.json"
        _write_manifest(stage2_train_manifest, train_manifest_sel)
        _write_manifest(stage2_val_manifest, val_manifest_sel)
        train_ds = EarEncoderDataset(stage2_train_manifest, image_size=cfg.data.image_size, augment=True)
        val_ds = EarEncoderDataset(stage2_val_manifest, image_size=cfg.data.image_size, augment=False)

    if len(train_ds) <= 0:
        raise ValueError(
            "Stage-2 training dataset is empty after model-selection split. "
            "Inspect manifests/train_manifest.json and manifests/split_summary.json."
        )
    if getattr(train_ds, "num_classes", 0) <= 0:
        raise ValueError(
            "Stage-2 training dataset has zero labels. Inspect manifests/train_manifest.json and split_summary.json."
        )

    use_balanced_sampler = bool(cfg.encoder.get("use_balanced_sampler", True))
    batch_size = int(cfg.encoder.batch_size)
    samples_per_identity = int(cfg.encoder.get("samples_per_identity", 4))
    batches_per_epoch = cfg.encoder.get("batches_per_epoch")

    if use_balanced_sampler:
        labels_for_sampler = list(getattr(train_ds, "labels", [])) if hasattr(train_ds, "labels") else _subset_labels(train_ds.dataset, train_ds.indices)
        train_sampler = BalancedIdentityBatchSampler(
            labels_for_sampler,
            batch_size=batch_size,
            samples_per_identity=samples_per_identity,
            seed=int(cfg.data.seed),
            num_batches=batches_per_epoch,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            num_workers=int(cfg.data.num_workers),
            pin_memory=pin_memory,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=int(cfg.data.num_workers),
            pin_memory=pin_memory,
            drop_last=len(train_ds) >= batch_size,
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, batch_size * 2),
        shuffle=False,
        num_workers=int(cfg.data.num_workers),
        pin_memory=pin_memory,
    )

    num_classes = int(getattr(train_ds, "num_classes", 0) or getattr(train_ds.dataset, "num_classes", 0))
    encoder, arcface = build_encoder(cfg, num_classes)
    encoder.to(device)
    arcface.to(device)

    init_ckpt = cfg.encoder.get("init_checkpoint", None)
    if init_ckpt:
        init_ckpt_path = Path(resolve_path(str(init_ckpt)))
        if init_ckpt_path.exists():
            logger.info("Initialising encoder weights from %s", init_ckpt_path)
            load_checkpoint_if_exists(init_ckpt_path, encoder, arcface, optimizer=None, device=str(device))
        else:
            logger.warning("encoder.init_checkpoint not found: %s", init_ckpt_path)

    base_lr = float(cfg.encoder.lr)
    backbone_lr_scale = float(cfg.encoder.get("backbone_lr_scale", 0.25))
    projection_lr_scale = float(cfg.encoder.get("projection_lr_scale", 1.0))
    arcface_lr_scale = float(cfg.encoder.get("arcface_lr_scale", 1.0))
    params = [
        {"params": encoder.backbone.parameters(), "lr": base_lr * backbone_lr_scale},
        {"params": encoder.projection.parameters(), "lr": base_lr * projection_lr_scale},
        {"params": arcface.parameters(), "lr": base_lr * arcface_lr_scale},
    ]
    all_trainable_params = list(encoder.parameters()) + list(arcface.parameters())

    optimizer = torch.optim.SGD(
        params,
        lr=base_lr,
        momentum=0.9,
        weight_decay=float(cfg.encoder.weight_decay),
        nesterov=True,
    )

    if dp_enabled:
        try:
            from opacus import PrivacyEngine
            from opacus.validators import ModuleValidator

            encoder = ModuleValidator.fix(encoder)
            privacy_engine = PrivacyEngine()
            encoder, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
                module=encoder,
                optimizer=optimizer,
                data_loader=train_loader,
                epochs=int(cfg.encoder.epochs),
                target_epsilon=float(cfg.encoder.dp_target_epsilon),
                target_delta=float(cfg.encoder.dp_target_delta),
                max_grad_norm=float(cfg.encoder.dp_max_grad_norm),
            )
            logger.info(
                f"DP-SGD enabled (epsilon={cfg.encoder.dp_target_epsilon}, delta={cfg.encoder.dp_target_delta})"
            )
        except ImportError:
            logger.warning("Opacus not installed; continuing without DP-SGD.")

    warmup_epochs = min(int(cfg.encoder.warmup_epochs), max(int(cfg.encoder.epochs) - 1, 0))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(cfg.encoder.epochs) - warmup_epochs),
        eta_min=1e-6,
    )
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.10,
        end_factor=1.0,
        total_iters=max(1, warmup_epochs),
    ) if warmup_epochs > 0 else None
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    freeze_backbone_epochs = max(0, int(cfg.encoder.get("freeze_backbone_epochs", 1)))
    triplet_loss = BatchHardTripletLoss(margin=float(cfg.encoder.get("triplet_margin", 0.20))).to(device)
    arcface_weight = float(cfg.encoder.get("arcface_weight", 1.0))
    triplet_weight = float(cfg.encoder.get("triplet_weight", 0.35))

    ckpt_path = dirs.checkpoints / "earid_encoder.pth"
    start_epoch = load_checkpoint_if_exists(ckpt_path, encoder, arcface, optimizer, device=str(device))
    best_score = float("-inf")
    best_rank1 = 0.0
    history_path = dirs.logs / "encoder_history.jsonl"

    logger.info(
        "[Stage 2] Training encoder with selection_mode=%s, balanced_sampler=%s, samples_per_identity=%d, arcface_weight=%.2f, triplet_weight=%.2f",
        selection_mode,
        use_balanced_sampler,
        samples_per_identity,
        arcface_weight,
        triplet_weight,
    )

    for epoch in range(start_epoch, int(cfg.encoder.epochs)):
        backbone_trainable = epoch >= freeze_backbone_epochs
        for p in encoder.backbone.parameters():
            p.requires_grad_(backbone_trainable)

        encoder.train()
        arcface.train()
        total_loss = 0.0
        total_arcface = 0.0
        total_triplet = 0.0
        effective_steps = 0
        skipped_nonfinite_batches = 0
        pbar = tqdm(train_loader, desc=f"Encoder Epoch {epoch + 1}/{cfg.encoder.epochs}")

        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                embeddings = encoder(images)
                loss_arcface = arcface(embeddings, labels)
                loss_triplet = triplet_loss(embeddings, labels)
                loss = arcface_weight * loss_arcface + triplet_weight * loss_triplet
            if not torch.isfinite(loss):
                skipped_nonfinite_batches += 1
                logger.warning("Skipping non-finite encoder loss at epoch %d (arcface=%s triplet=%s)", epoch + 1, float(loss_arcface.detach().cpu()), float(loss_triplet.detach().cpu()))
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grads_finite = True
            for param in all_trainable_params:
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    grads_finite = False
                    break
            if not grads_finite:
                skipped_nonfinite_batches += 1
                logger.warning("Skipping optimizer step with non-finite gradients at epoch %d", epoch + 1)
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                continue
            grad_norm = nn.utils.clip_grad_norm_(all_trainable_params, 5.0)
            if not torch.isfinite(torch.as_tensor(grad_norm, device=device)):
                skipped_nonfinite_batches += 1
                logger.warning("Skipping optimizer step with non-finite gradient norm at epoch %d", epoch + 1)
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                continue
            scaler.step(optimizer)
            scaler.update()
            effective_steps += 1
            total_loss += float(loss.item())
            total_arcface += float(loss_arcface.item())
            total_triplet += float(loss_triplet.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}", triplet=f"{loss_triplet.item():.4f}")

        if warmup_scheduler is not None and epoch < warmup_epochs:
            warmup_scheduler.step()
        else:
            scheduler.step()

        avg_loss = total_loss / max(1, effective_steps)
        avg_arcface = total_arcface / max(1, effective_steps)
        avg_triplet = total_triplet / max(1, effective_steps)
        rank1, cosine_gap = evaluate_encoder(encoder, val_loader, device)
        selection_score = float(rank1 + 0.20 * cosine_gap)
        record = {
            "epoch": epoch + 1,
            "train_loss": avg_loss,
            "train_arcface_loss": avg_arcface,
            "train_triplet_loss": avg_triplet,
            "val_rank1": rank1,
            "val_cosine_gap": cosine_gap,
            "selection_score": selection_score,
            "lr_backbone": optimizer.param_groups[0]["lr"],
            "lr_projection": optimizer.param_groups[1]["lr"],
            "lr_arcface": optimizer.param_groups[2]["lr"],
            "backbone_trainable": bool(backbone_trainable),
            "selection_mode": selection_mode,
            "effective_steps": int(effective_steps),
            "skipped_nonfinite_batches": int(skipped_nonfinite_batches),
        }
        with open(history_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        logger.info(
            "Epoch %d: train_loss=%.4f arcface=%.4f triplet=%.4f val_rank1=%.4f val_gap=%.4f sel=%.4f",
            epoch + 1, avg_loss, avg_arcface, avg_triplet, rank1, cosine_gap, selection_score,
        )

        is_best = np.isfinite(selection_score) and selection_score >= best_score and _module_params_are_finite(encoder) and _module_params_are_finite(arcface)
        if is_best:
            best_score = selection_score
            best_rank1 = rank1
            save_checkpoint(
                ckpt_path,
                encoder=encoder,
                arcface=arcface,
                optimizer=optimizer,
                epoch=epoch,
                best_rank1=best_rank1,
                meta={"backbone": cfg.encoder.backbone, "embedding_dim": int(cfg.encoder.embedding_dim)},
            )
        if (epoch + 1) % int(cfg.experiment.save_every_n_epochs) == 0 and _module_params_are_finite(encoder) and _module_params_are_finite(arcface):
            save_checkpoint(
                dirs.checkpoints / f"earid_encoder_epoch{epoch + 1}.pth",
                encoder=encoder,
                arcface=arcface,
                optimizer=optimizer,
                epoch=epoch,
                meta={"backbone": cfg.encoder.backbone, "embedding_dim": int(cfg.encoder.embedding_dim)},
            )

    logger.info(f"[Stage 2] Training complete. Best Rank-1: {best_rank1:.4f}")
    return str(ckpt_path)
