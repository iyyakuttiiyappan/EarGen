"""
training/train_diffusion.py
Stage 4: fine-tune EarDiff.

This revision strengthens identity supervision with a differentiable generated-
image identity loss. The previous setup only had a reconstruction loss plus a
constant triplet term that did not update the diffusion model.
"""

from __future__ import annotations

import json

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import EarDiffusionDataset
from models.diffusion import EarDiffModel
from models.encoder import load_encoder
from utils.checkpoint import save_diffusion_checkpoint
from utils.logger import get_logger
from utils.paths import ensure_run_dirs

logger = get_logger("diffusion_train")


def _skip_diffusion_for_real_id_mode(cfg, dirs) -> str:
    ckpt_dir = dirs.checkpoints / "eardiff" / "final"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "status": "skipped",
        "reason": "synthetic.mode=real_id_augment uses identity-preserving augmentation; diffusion training not required",
        "synthetic_mode": str(cfg.synthetic.get("mode", "real_id_augment")),
    }
    with open(ckpt_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("[Stage 4] %s", metadata["reason"])
    return str(ckpt_dir)


def train_diffusion(cfg) -> str:
    dirs = ensure_run_dirs(cfg)
    if str(cfg.synthetic.get("mode", "real_id_augment")).lower() == "real_id_augment":
        return _skip_diffusion_for_real_id_mode(cfg, dirs)
    device = torch.device(cfg.experiment.device if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    use_amp = bool(cfg.diffusion.fp16) and device.type == "cuda"

    dataset = EarDiffusionDataset(
        dirs.manifests / "train_manifest.json",
        attribute_prompts=list(cfg.diffusion.attribute_prompts),
        image_size=cfg.data.image_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.diffusion.batch_size),
        shuffle=True,
        num_workers=int(cfg.data.num_workers),
        pin_memory=pin_memory,
        drop_last=len(dataset) >= int(cfg.diffusion.batch_size),
    )

    id_encoder = load_encoder(
        str(dirs.checkpoints / "earid_encoder.pth"),
        cfg,
        device=str(device),
        backbone=cfg.encoder.backbone,
        embedding_dim=int(cfg.encoder.embedding_dim),
    )
    id_encoder.eval()
    for p in id_encoder.parameters():
        p.requires_grad_(False)

    model = EarDiffModel(
        base_model=cfg.diffusion.base_model,
        id_dim=int(cfg.diffusion.id_proj_dim),
        id_num_tokens=int(cfg.diffusion.id_num_tokens),
        id_dropout_prob=float(cfg.diffusion.id_dropout_prob),
        local_files_only=bool(cfg.diffusion.get("local_files_only", False)),
        cfg=cfg,
    ).to(device)
    logger.info(
        f"Using diffusion base source: {model.pretrained_source} "
        f"(local={model.pretrained_source_is_local}, local_files_only={model.pretrained_local_files_only})"
    )

    if bool(cfg.diffusion.xformers):
        try:
            model.unet.enable_xformers_memory_efficient_attention()
            logger.info("xformers enabled.")
        except Exception as exc:
            logger.warning(f"xformers not available: {exc}")
    if bool(cfg.diffusion.gradient_checkpointing):
        model.unet.enable_gradient_checkpointing()

    trainable_params = list(model.unet.parameters()) + list(model.id_projector.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=float(cfg.diffusion.lr), betas=(0.9, 0.999), weight_decay=1e-2)
    total_steps = max(1, len(loader) * int(cfg.diffusion.epochs))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = GradScaler(enabled=use_amp)

    grad_accum = max(1, int(cfg.diffusion.gradient_accumulation_steps))
    recon_w = float(cfg.diffusion.reconstruction_loss_weight)
    id_w = float(cfg.diffusion.get("identity_loss_weight", 1.0))
    id_margin_w = float(cfg.diffusion.get("identity_margin_loss_weight", 0.5))
    max_identity_loss_batch = cfg.diffusion.get("id_loss_max_samples_per_batch", 0)
    max_identity_loss_batch = None if not max_identity_loss_batch else int(max_identity_loss_batch)

    ckpt_dir = dirs.checkpoints / "eardiff"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0
    history_path = dirs.verification / "diffusion_train_history.jsonl"

    for epoch in range(int(cfg.diffusion.epochs)):
        model.unet.train()
        model.id_projector.train()
        epoch_recon = 0.0
        epoch_id = 0.0
        epoch_margin = 0.0
        epoch_target_cos = 0.0
        epoch_negative_cos = 0.0
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(loader, desc=f"EarDiff Epoch {epoch + 1}/{cfg.diffusion.epochs}")

        for step, batch in enumerate(pbar):
            anchor = batch["anchor"].to(device)
            positive = batch["positive"].to(device)
            negative = batch["negative"].to(device)
            prompts = batch["prompt"]

            with torch.no_grad():
                anchor_emb = id_encoder(anchor)
                pos_emb = id_encoder(positive)
                neg_emb = id_encoder(negative)

            with autocast(enabled=use_amp):
                losses = model(
                    anchor,
                    positive,
                    negative,
                    anchor_emb,
                    pos_emb,
                    neg_emb,
                    prompts,
                    device,
                    id_encoder=id_encoder,
                    encoder_image_size=int(cfg.data.image_size),
                    max_identity_loss_batch=max_identity_loss_batch,
                )
                total_loss = (
                    recon_w * losses["recon_loss"]
                    + id_w * losses["id_consistency_loss"]
                    + id_margin_w * losses["id_margin_loss"]
                ) / grad_accum

            scaler.scale(total_loss).backward()

            if (step + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            epoch_recon += float(losses["recon_loss"].item())
            epoch_id += float(losses["id_consistency_loss"].item())
            epoch_margin += float(losses["id_margin_loss"].item())
            epoch_target_cos += float(losses["mean_target_cosine"].item())
            epoch_negative_cos += float(losses["mean_negative_cosine"].item())
            pbar.set_postfix(
                recon=f"{losses['recon_loss'].item():.4f}",
                id=f"{losses['id_consistency_loss'].item():.4f}",
                margin=f"{losses['id_margin_loss'].item():.4f}",
                tcos=f"{losses['mean_target_cosine'].item():.3f}",
            )

        denom = max(1, len(loader))
        record = {
            "epoch": epoch + 1,
            "avg_recon_loss": epoch_recon / denom,
            "avg_identity_loss": epoch_id / denom,
            "avg_identity_margin_loss": epoch_margin / denom,
            "avg_target_cosine": epoch_target_cos / denom,
            "avg_negative_cosine": epoch_negative_cos / denom,
            "lr": optimizer.param_groups[0]["lr"],
        }
        with open(history_path, "a") as f:
            f.write(json.dumps(record) + "\n")

        logger.info(
            "Epoch %d: recon=%.4f id=%.4f margin=%.4f target_cos=%.4f neg_cos=%.4f",
            epoch + 1,
            record["avg_recon_loss"],
            record["avg_identity_loss"],
            record["avg_identity_margin_loss"],
            record["avg_target_cosine"],
            record["avg_negative_cosine"],
        )
        if (epoch + 1) % int(cfg.experiment.save_every_n_epochs) == 0:
            save_diffusion_checkpoint(model, ckpt_dir / f"epoch_{epoch + 1}", cfg)

    save_diffusion_checkpoint(model, ckpt_dir / "final", cfg)
    logger.info(f"[Stage 4] Diffusion training complete. Saved to {ckpt_dir / 'final'}")
    return str(ckpt_dir / "final")
