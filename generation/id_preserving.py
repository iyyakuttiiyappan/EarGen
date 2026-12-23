"""
Identity-preserving synthetic generation for real ear identities.

The goal is not to invent novel identities. Instead, this module creates new
views / nuisance conditions for *existing* training identities while preserving
label correctness. This is the default pipeline mode because it is much more
reliable for downstream verification improvement.
"""

from __future__ import annotations

import io
import json
import random
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from data.dataset import encoder_val_augmentations
from generation.quality import single_ear_visual_metrics
from models.encoder import load_encoder
from utils.logger import get_logger
from utils.paths import ensure_run_dirs

logger = get_logger("id_preserving_generate")


def _load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _jpeg_roundtrip(arr: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def _apply_perspective(arr: np.ndarray, rng: random.Random, fraction: float) -> np.ndarray:
    if fraction <= 0:
        return arr
    h, w = arr.shape[:2]
    jitter_x = fraction * w
    jitter_y = fraction * h
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = src.copy()
    for i in range(4):
        dst[i, 0] += rng.uniform(-jitter_x, jitter_x)
        dst[i, 1] += rng.uniform(-jitter_y, jitter_y)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(arr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _apply_affine(arr: np.ndarray, rng: random.Random, rotation_limit: float, translate_fraction: float, scale_min: float, scale_max: float) -> np.ndarray:
    h, w = arr.shape[:2]
    angle = rng.uniform(-rotation_limit, rotation_limit)
    scale = rng.uniform(scale_min, scale_max)
    tx = rng.uniform(-translate_fraction, translate_fraction) * w
    ty = rng.uniform(-translate_fraction, translate_fraction) * h
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M[:, 2] += np.array([tx, ty], dtype=np.float32)
    return cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _apply_color(arr: np.ndarray, rng: random.Random, brightness_limit: float, contrast_limit: float, saturation_limit: float, hue_shift_limit: float) -> np.ndarray:
    out = arr.astype(np.float32)
    alpha = 1.0 + rng.uniform(-contrast_limit, contrast_limit)
    beta = 255.0 * rng.uniform(-brightness_limit, brightness_limit)
    out = out * alpha + beta
    hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-hue_shift_limit, hue_shift_limit)) % 180.0
    hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + rng.uniform(-saturation_limit, saturation_limit)), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * (1.0 + rng.uniform(-brightness_limit, brightness_limit)), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def _apply_noise_blur_and_finish(arr: np.ndarray, rng: random.Random, aug_cfg) -> np.ndarray:
    out = arr.astype(np.float32)
    noise_std = float(aug_cfg.get("gaussian_noise_std", 0.0)) * 255.0
    if noise_std > 0:
        out += np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, noise_std, size=out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)

    if rng.random() < float(aug_cfg.get("gaussian_blur_p", 0.0)):
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=0.6)

    if rng.random() < float(aug_cfg.get("clahe_p", 0.0)):
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[..., 0] = clahe.apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    if rng.random() < float(aug_cfg.get("sharpen_p", 0.0)):
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=1.0)
        out = cv2.addWeighted(out, 1.25, blurred, -0.25, 0)

    qmin = int(aug_cfg.get("jpeg_quality_min", 95))
    qmax = int(aug_cfg.get("jpeg_quality_max", 98))
    if qmax > 0:
        out = _jpeg_roundtrip(out, quality=rng.randint(min(qmin, qmax), max(qmin, qmax)))
    return out


def build_identity_preserving_candidate(source_img: np.ndarray, rng: random.Random, aug_cfg) -> Image.Image:
    out = source_img.copy()
    out = _apply_perspective(out, rng, float(aug_cfg.get("perspective_fraction", 0.02)))
    out = _apply_affine(
        out,
        rng,
        rotation_limit=float(aug_cfg.get("rotation_limit", 10.0)),
        translate_fraction=float(aug_cfg.get("translate_fraction", 0.03)),
        scale_min=float(aug_cfg.get("scale_min", 0.95)),
        scale_max=float(aug_cfg.get("scale_max", 1.05)),
    )
    out = _apply_color(
        out,
        rng,
        brightness_limit=float(aug_cfg.get("brightness_limit", 0.10)),
        contrast_limit=float(aug_cfg.get("contrast_limit", 0.10)),
        saturation_limit=float(aug_cfg.get("saturation_limit", 0.06)),
        hue_shift_limit=float(aug_cfg.get("hue_shift_limit", 3.0)),
    )
    out = _apply_noise_blur_and_finish(out, rng, aug_cfg)
    return _to_pil(out)


def _prepare_encoder_batch(images: List[Image.Image], image_size: int) -> torch.Tensor:
    transform = encoder_val_augmentations(image_size)
    batch = []
    for img in images:
        batch.append(transform(np.asarray(img.convert("RGB"), dtype=np.uint8)))
    return torch.stack(batch, dim=0)


def _structure_similarity(source_image: np.ndarray, candidate_image: Image.Image) -> float:
    src = cv2.cvtColor(source_image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    cand = cv2.cvtColor(np.asarray(candidate_image.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    if src.shape != cand.shape:
        cand = cv2.resize(cand, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_LINEAR)
    src = cv2.GaussianBlur(src, (3, 3), 0)
    cand = cv2.GaussianBlur(cand, (3, 3), 0)
    sx = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(src, cv2.CV_32F, 0, 1, ksize=3)
    cx = cv2.Sobel(cand, cv2.CV_32F, 1, 0, ksize=3)
    cy = cv2.Sobel(cand, cv2.CV_32F, 0, 1, ksize=3)
    sgrad = cv2.magnitude(sx, sy).reshape(-1)
    cgrad = cv2.magnitude(cx, cy).reshape(-1)
    if float(np.std(sgrad)) < 1e-6 or float(np.std(cgrad)) < 1e-6:
        edge_corr = 0.0
    else:
        edge_corr = float(np.corrcoef(sgrad, cgrad)[0, 1])
    src_flat = src.reshape(-1)
    cand_flat = cand.reshape(-1)
    if float(np.std(src_flat)) < 1e-6 or float(np.std(cand_flat)) < 1e-6:
        intensity_corr = 0.0
    else:
        intensity_corr = float(np.corrcoef(src_flat, cand_flat)[0, 1])
    score = 0.65 * edge_corr + 0.35 * intensity_corr
    return float(np.clip(0.5 * (score + 1.0), 0.0, 1.0))


@torch.no_grad()
def _score_candidates(
    images: List[Image.Image],
    target_embs: torch.Tensor,
    target_id: str,
    anchor_centers: Dict[str, torch.Tensor],
    encoder,
    image_size: int,
    device: str,
    identity_weight: float,
    anchor_margin_weight: float,
    visual_weight: float,
    source_image: np.ndarray,
    structure_weight: float,
) -> List[Dict[str, float]]:
    enc_batch = _prepare_encoder_batch(images, image_size=image_size).to(device)
    gen_embs = encoder(enc_batch).cpu()
    target_norm = F.normalize(target_embs.detach().cpu(), p=2, dim=1)
    cosine = F.cosine_similarity(gen_embs, target_norm, dim=1)

    target_anchor = F.normalize(anchor_centers[target_id].detach().cpu().view(1, -1), p=2, dim=1)
    all_anchor_ids = list(anchor_centers.keys())
    all_anchor_tensor = F.normalize(torch.stack([anchor_centers[k].detach().cpu() for k in all_anchor_ids], dim=0), p=2, dim=1)
    target_anchor_index = all_anchor_ids.index(target_id)

    results: List[Dict[str, float]] = []
    for idx, pil_img in enumerate(images):
        visual_metrics = single_ear_visual_metrics(pil_img)
        structure_score = _structure_similarity(source_image, pil_img)
        gen_emb = gen_embs[idx : idx + 1]
        target_anchor_cos = float((gen_emb @ target_anchor.T).item())
        anchor_scores = (gen_emb @ all_anchor_tensor.T).squeeze(0)
        if len(all_anchor_ids) > 1:
            other_scores = torch.cat([anchor_scores[:target_anchor_index], anchor_scores[target_anchor_index + 1 :]], dim=0)
            nearest_other_anchor_cos = float(other_scores.max().item())
        else:
            nearest_other_anchor_cos = -1.0
        anchor_assignment_margin = float(target_anchor_cos - nearest_other_anchor_cos)
        combined = float(
            identity_weight * float(cosine[idx].item())
            + anchor_margin_weight * anchor_assignment_margin
            + visual_weight * visual_metrics["single_ear_score"]
            + structure_weight * structure_score
        )
        results.append(
            {
                "target_identity_cosine": float(cosine[idx].item()),
                "target_anchor_cosine": float(target_anchor_cos),
                "nearest_other_anchor_cosine": float(nearest_other_anchor_cos),
                "anchor_assignment_margin": float(anchor_assignment_margin),
                "visual_clarity_score": float(visual_metrics["single_ear_score"]),
                "combined_selection_score": combined,
                "structure_similarity_score": float(structure_score),
                **visual_metrics,
            }
        )
    return results


def generate_identity_preserving_dataset(cfg) -> str:
    dirs = ensure_run_dirs(cfg)
    device = cfg.experiment.device if torch.cuda.is_available() else "cpu"

    anchor_file = dirs.anchors / "synthetic_anchors.json"
    with open(anchor_file) as f:
        anchor_data = json.load(f)
    if str(anchor_data.get("mode", "")).lower() != "real_id_augment":
        raise ValueError("synthetic_anchors.json is not a real_id_augment plan")

    variants_dict = anchor_data["variants"]
    variant_sources = anchor_data.get("variant_sources", {})
    anchor_centers = {
        iid: F.normalize(torch.tensor(anchor_data["anchors"][iid], dtype=torch.float32), p=2, dim=0)
        for iid in sorted(anchor_data["anchors"].keys())
    }

    selection_encoder = load_encoder(
        str(dirs.checkpoints / "earid_encoder.pth"),
        cfg,
        device=device,
        backbone=cfg.encoder.backbone,
        embedding_dim=int(cfg.encoder.embedding_dim),
    )
    selection_encoder.eval()

    num_candidates = max(1, int(cfg.synthetic.get("num_candidates_per_variant", 4)))
    save_image_size = int(cfg.synthetic.get("save_image_size", cfg.data.image_size))
    image_size = int(cfg.data.image_size)
    identity_weight = float(cfg.synthetic.get("identity_score_weight", 0.70))
    anchor_margin_weight = float(cfg.synthetic.get("anchor_margin_weight", 0.20))
    visual_weight = float(cfg.synthetic.get("visual_clarity_weight", 0.10))
    structure_weight = float(cfg.synthetic.get("structure_similarity_weight", 0.0))
    aug_cfg = cfg.synthetic.get("augmentation", {})
    base_seed = int(cfg.synthetic.get("seed", cfg.data.seed))

    gen_manifest: Dict[str, List[str]] = {}
    selection_details: Dict[str, Dict[str, float]] = {}
    selected_scores: List[float] = []
    target_cosines: List[float] = []
    anchor_cosines: List[float] = []
    anchor_margins: List[float] = []
    visual_scores: List[float] = []
    structure_scores: List[float] = []

    logger.info(
        "[Stage 5-Gen] Real-ID augmentation mode: %d identities, %d candidates / sample, save_size=%d",
        len(variants_dict),
        num_candidates,
        save_image_size,
    )

    for iid in tqdm(sorted(variants_dict.keys()), desc="Generating identities"):
        id_dir = dirs.generated / iid
        id_dir.mkdir(parents=True, exist_ok=True)
        saved_paths: List[str] = []
        variants_tensor = F.normalize(torch.tensor(variants_dict[iid], dtype=torch.float32), p=2, dim=1)
        sources_for_id = list(variant_sources.get(iid, []))
        if not sources_for_id:
            logger.warning("No source images recorded for %s; skipping.", iid)
            continue

        for idx, target_emb in enumerate(variants_tensor):
            source_rel = sources_for_id[idx % len(sources_for_id)]
            source_img = _load_rgb(dirs.root / source_rel)
            candidates: List[Image.Image] = []
            for cand_idx in range(num_candidates):
                seed = abs(hash((iid, idx, cand_idx, base_seed))) % (2**31)
                rng = random.Random(seed)
                pil = build_identity_preserving_candidate(source_img, rng=rng, aug_cfg=aug_cfg)
                candidates.append(pil)

            metrics = _score_candidates(
                candidates,
                target_embs=target_emb.view(1, -1).repeat(len(candidates), 1),
                target_id=iid,
                anchor_centers=anchor_centers,
                encoder=selection_encoder,
                image_size=image_size,
                device=device,
                identity_weight=identity_weight,
                anchor_margin_weight=anchor_margin_weight,
                visual_weight=visual_weight,
                source_image=source_img,
                structure_weight=structure_weight,
            )

            best_idx = max(range(len(metrics)), key=lambda m_idx: metrics[m_idx]["combined_selection_score"])
            best_image = candidates[best_idx]
            best_meta = dict(metrics[best_idx])
            best_meta.update({
                "candidate_index": int(best_idx),
                "source_relative_path": str(source_rel),
                "synthetic_mode": "real_id_augment",
            })

            if save_image_size and best_image.size != (save_image_size, save_image_size):
                best_image = best_image.resize((save_image_size, save_image_size), resample=Image.Resampling.LANCZOS)

            save_path = id_dir / f"img_{idx:04d}.jpg"
            best_image.save(save_path, quality=95)
            rel_path = str(save_path.relative_to(dirs.root))
            saved_paths.append(rel_path)
            selection_details[rel_path] = best_meta
            selected_scores.append(best_meta["combined_selection_score"])
            target_cosines.append(best_meta["target_identity_cosine"])
            anchor_cosines.append(best_meta["target_anchor_cosine"])
            anchor_margins.append(best_meta["anchor_assignment_margin"])
            visual_scores.append(best_meta["visual_clarity_score"])
            structure_scores.append(best_meta["structure_similarity_score"])

        gen_manifest[iid] = saved_paths

    manifest_path = dirs.manifests / "generated_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(gen_manifest, f, indent=2)

    selection_path = dirs.verification / "generation_selection_scores.json"
    with open(selection_path, "w") as f:
        json.dump(selection_details, f, indent=2)

    summary = {
        "mode": "real_id_augment",
        "num_identities": len(gen_manifest),
        "num_images": sum(len(v) for v in gen_manifest.values()),
        "manifest": str(manifest_path),
        "selection_scores": str(selection_path),
        "save_image_size": int(save_image_size),
        "num_candidates_per_variant": int(num_candidates),
        "mean_target_identity_cosine": float(sum(target_cosines) / len(target_cosines)) if target_cosines else 0.0,
        "mean_target_anchor_cosine": float(sum(anchor_cosines) / len(anchor_cosines)) if anchor_cosines else 0.0,
        "mean_anchor_assignment_margin": float(sum(anchor_margins) / len(anchor_margins)) if anchor_margins else 0.0,
        "mean_visual_clarity_score": float(sum(visual_scores) / len(visual_scores)) if visual_scores else 0.0,
        "mean_structure_similarity_score": float(sum(structure_scores) / len(structure_scores)) if structure_scores else 0.0,
        "mean_combined_selection_score": float(sum(selected_scores) / len(selected_scores)) if selected_scores else 0.0,
    }
    with open(dirs.verification / "generation_report.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "[Stage 5-Gen] Generated %d selected images across %d real identities. mean_target_cos=%.4f mean_anchor_margin=%.4f mean_visual=%.4f mean_struct=%.4f",
        summary["num_images"],
        summary["num_identities"],
        summary["mean_target_identity_cosine"],
        summary["mean_anchor_assignment_margin"],
        summary["mean_visual_clarity_score"],
        summary["mean_structure_similarity_score"],
    )
    return str(dirs.generated)
