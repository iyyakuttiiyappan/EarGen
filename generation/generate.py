"""
generation/generate.py
Stage 5a: generate synthetic ear images from anchor embeddings.

This revision improves identity specificity in candidate selection:
- keep multi-candidate generation per target embedding
- score each candidate by target cosine, anchor assignment margin, and visual clarity
- prefer outputs that are closest to the intended synthetic identity and not to
  neighbouring synthetic anchors
"""

from __future__ import annotations

import json
import numpy as np
import random
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from data.dataset import encoder_val_augmentations
from generation.id_preserving import generate_identity_preserving_dataset
from generation.quality import single_ear_visual_metrics, strengthen_prompt
from models.diffusion import EarDiffModel
from models.encoder import load_encoder
from utils.compat import tensor_to_numpy
from utils.logger import get_logger
from utils.paths import ensure_run_dirs

logger = get_logger("generate")


def _tensor_to_pil(img_tensor: torch.Tensor) -> Image.Image:
    arr = tensor_to_numpy(img_tensor.detach().cpu().clamp(0, 1).mul(255).byte().permute(1, 2, 0), dtype=np.uint8)
    return Image.fromarray(arr)


def _prepare_encoder_batch(images: torch.Tensor, image_size: int) -> torch.Tensor:
    transform = encoder_val_augmentations(image_size)
    batch = []
    for img_tensor in images:
        arr = tensor_to_numpy(img_tensor.detach().cpu().clamp(0, 1).mul(255).byte().permute(1, 2, 0), dtype=np.uint8)
        batch.append(transform(arr))
    return torch.stack(batch, dim=0)


@torch.no_grad()
def _score_candidates(
    images: torch.Tensor,
    target_embs: torch.Tensor,
    target_syn_id: str,
    anchor_centers: Dict[str, torch.Tensor],
    encoder,
    image_size: int,
    device: str,
    identity_weight: float,
    anchor_margin_weight: float,
    visual_weight: float,
) -> List[Dict[str, float]]:
    enc_batch = _prepare_encoder_batch(images, image_size=image_size).to(device)
    gen_embs = encoder(enc_batch).cpu()
    target_norm = F.normalize(target_embs.detach().cpu(), p=2, dim=1)
    cosine = F.cosine_similarity(gen_embs, target_norm, dim=1)

    target_anchor = F.normalize(anchor_centers[target_syn_id].detach().cpu().view(1, -1), p=2, dim=1)
    all_anchor_ids = list(anchor_centers.keys())
    all_anchor_tensor = F.normalize(torch.stack([anchor_centers[k].detach().cpu() for k in all_anchor_ids], dim=0), p=2, dim=1)
    target_anchor_index = all_anchor_ids.index(target_syn_id)

    results: List[Dict[str, float]] = []
    for idx, img_tensor in enumerate(images):
        pil_img = _tensor_to_pil(img_tensor)
        visual_metrics = single_ear_visual_metrics(pil_img)

        gen_emb = gen_embs[idx: idx + 1]
        target_anchor_cos = float((gen_emb @ target_anchor.T).item())
        anchor_scores = (gen_emb @ all_anchor_tensor.T).squeeze(0)
        if len(all_anchor_ids) > 1:
            other_scores = torch.cat([anchor_scores[:target_anchor_index], anchor_scores[target_anchor_index + 1:]], dim=0)
            nearest_other_anchor_cos = float(other_scores.max().item())
        else:
            nearest_other_anchor_cos = -1.0
        anchor_assignment_margin = float(target_anchor_cos - nearest_other_anchor_cos)

        combined = float(
            identity_weight * float(cosine[idx].item())
            + anchor_margin_weight * anchor_assignment_margin
            + visual_weight * visual_metrics["single_ear_score"]
        )
        results.append(
            {
                "target_identity_cosine": float(cosine[idx].item()),
                "target_anchor_cosine": float(target_anchor_cos),
                "nearest_other_anchor_cosine": float(nearest_other_anchor_cos),
                "anchor_assignment_margin": float(anchor_assignment_margin),
                "visual_clarity_score": float(visual_metrics["single_ear_score"]),
                "combined_selection_score": combined,
                **visual_metrics,
            }
        )
    return results


def _maybe_resize_for_save(img: Image.Image, save_image_size: int) -> Image.Image:
    if save_image_size and img.size != (save_image_size, save_image_size):
        return img.resize((save_image_size, save_image_size), resample=Image.Resampling.LANCZOS)
    return img


def _prepare_diffusion_seed_batch(seed_paths: List[str], root: Path, image_size: int, device: str) -> torch.Tensor:
    tensors: List[torch.Tensor] = []
    for rel_path in seed_paths:
        img = Image.open(root / rel_path).convert("RGB")
        img = img.resize((int(image_size), int(image_size)), resample=Image.Resampling.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
        tensors.append(torch.from_numpy(np.transpose(arr, (2, 0, 1))))
    return torch.stack(tensors, dim=0).to(device)


@torch.no_grad()
def _build_real_seed_index(
    manifest_path: Path,
    encoder,
    image_size: int,
    device: str,
    batch_size: int,
) -> Dict[str, object]:
    manifest_root = manifest_path.parent.parent
    with open(manifest_path) as f:
        manifest: Dict[str, List[str]] = json.load(f)

    rel_paths = [p for identity in sorted(manifest.keys()) for p in manifest[identity]]
    transform = encoder_val_augmentations(image_size)
    embeddings: List[torch.Tensor] = []
    kept_paths: List[str] = []

    for start in tqdm(range(0, len(rel_paths), max(1, int(batch_size))), desc="Indexing real seed ears"):
        batch_tensors: List[torch.Tensor] = []
        batch_paths: List[str] = []
        for rel_path in rel_paths[start: start + max(1, int(batch_size))]:
            path = manifest_root / rel_path
            if not path.exists():
                continue
            arr = np.array(Image.open(path).convert("RGB"))
            batch_tensors.append(transform(arr))
            batch_paths.append(rel_path)
        if not batch_tensors:
            continue
        batch = torch.stack(batch_tensors, dim=0).to(device)
        embs = encoder(batch).detach().cpu()
        embeddings.append(embs)
        kept_paths.extend(batch_paths)

    if not embeddings:
        raise RuntimeError(f"No real seed embeddings could be extracted from {manifest_path}")

    real_embs = F.normalize(torch.cat(embeddings, dim=0), p=2, dim=1)
    return {"paths": kept_paths, "embeddings": real_embs}


def _select_img2img_seed_paths(
    batch_embs: torch.Tensor,
    real_seed_index: Dict[str, object],
    batch_start: int,
    cand_idx: int,
    top_k: int,
) -> List[str]:
    real_paths = real_seed_index["paths"]
    real_embs = real_seed_index["embeddings"]
    if not isinstance(real_paths, list) or not isinstance(real_embs, torch.Tensor):
        raise TypeError("Invalid real seed index.")
    k = max(1, min(int(top_k), real_embs.shape[0]))
    sims = F.normalize(batch_embs.detach().cpu(), p=2, dim=1) @ real_embs.T
    top_indices = torch.topk(sims, k=k, dim=1).indices
    selected: List[str] = []
    for local_idx in range(batch_embs.shape[0]):
        pick = (int(batch_start) + int(local_idx) + int(cand_idx)) % k
        selected.append(str(real_paths[int(top_indices[local_idx, pick].item())]))
    return selected


def load_diffusion_model(ckpt_dir: str | Path, cfg, device: str) -> EarDiffModel:
    from safetensors.torch import load_file

    model = EarDiffModel(
        base_model=cfg.diffusion.base_model,
        id_dim=int(cfg.diffusion.id_proj_dim),
        id_num_tokens=int(cfg.diffusion.id_num_tokens),
        id_dropout_prob=0.0,
        local_files_only=bool(cfg.diffusion.get("local_files_only", False)),
        cfg=cfg,
    )
    ckpt_dir = Path(ckpt_dir)
    unet_ckpt = ckpt_dir / "unet.safetensors"
    proj_ckpt = ckpt_dir / "id_projector.safetensors"
    if unet_ckpt.exists():
        model.unet.load_state_dict(load_file(str(unet_ckpt)), strict=False)
    if proj_ckpt.exists():
        model.id_projector.load_state_dict(load_file(str(proj_ckpt)))
    model.to(device).eval()
    logger.info(
        f"Loaded EarDiff from {ckpt_dir} using base source {model.pretrained_source} "
        f"(local={model.pretrained_source_is_local})"
    )
    return model


def generate_synthetic_dataset(cfg) -> str:
    synthetic_mode = str(cfg.synthetic.get("mode", "real_id_augment")).lower()
    if synthetic_mode == "real_id_augment":
        return generate_identity_preserving_dataset(cfg)
    img2img_enabled = synthetic_mode in {
        "diffusion_img2img",
        "diffusion_img2img_anchor",
        "diffusion_anchor_img2img",
        "diffusion_img2img_real_id",
        "diffusion_real_id_img2img",
    }

    dirs = ensure_run_dirs(cfg)
    device = cfg.experiment.device if torch.cuda.is_available() else "cpu"

    anchor_file = dirs.anchors / "synthetic_anchors.json"
    with open(anchor_file) as f:
        anchor_data = json.load(f)
    variants_dict = anchor_data["variants"]
    variant_sources = anchor_data.get("variant_sources", {})
    max_generation_identities = cfg.diffusion.get("max_generation_identities", None)
    if max_generation_identities:
        variants_dict = dict(list(variants_dict.items())[: int(max_generation_identities)])
    max_variants_per_identity = cfg.diffusion.get("max_variants_per_identity", None)
    if max_variants_per_identity:
        variants_dict = {
            syn_id: variants[: int(max_variants_per_identity)]
            for syn_id, variants in variants_dict.items()
        }
    anchor_centers = {
        syn_id: F.normalize(torch.tensor(anchor_data["anchors"][syn_id], dtype=torch.float32), p=2, dim=0)
        for syn_id in sorted(anchor_data["anchors"].keys())
    }
    attribute_prompts = list(cfg.diffusion.attribute_prompts)

    generation_image_size = int(cfg.diffusion.get("generation_image_size", cfg.data.image_size))
    save_image_size = int(cfg.diffusion.get("save_image_size", generation_image_size))
    num_candidates = max(1, int(cfg.diffusion.get("num_candidates_per_variant", 3)))
    prompt_prefix = str(cfg.diffusion.get("prompt_prefix", "")).strip()
    prompt_suffix = str(cfg.diffusion.get("prompt_suffix", "")).strip()
    negative_prompt = str(cfg.diffusion.get("negative_prompt", "")).strip() or None
    identity_weight = float(cfg.diffusion.get("target_identity_score_weight", 0.60))
    anchor_margin_weight = float(cfg.diffusion.get("anchor_assignment_margin_weight", 0.25))
    visual_weight = float(cfg.diffusion.get("visual_clarity_score_weight", 0.15))
    batch_size = int(cfg.diffusion.batch_size)
    img2img_strength = float(cfg.diffusion.get("img2img_strength", 0.45))
    img2img_seed_top_k = int(cfg.diffusion.get("img2img_seed_top_k", 8))
    seed_embedding_batch_size = int(cfg.diffusion.get("seed_embedding_batch_size", 32))

    model = load_diffusion_model(dirs.checkpoints / "eardiff" / "final", cfg, device)
    selection_encoder = load_encoder(
        str(dirs.checkpoints / "earid_encoder.pth"),
        cfg,
        device=device,
        backbone=cfg.encoder.backbone,
        embedding_dim=int(cfg.encoder.embedding_dim),
    )
    selection_encoder.eval()
    real_seed_index = None
    if img2img_enabled and not variant_sources:
        logger.info(
            "[Stage 5-Gen] Building img2img real-seed index from %s (top_k=%d, strength=%.2f)",
            dirs.manifests / "train_manifest.json",
            img2img_seed_top_k,
            img2img_strength,
        )
        real_seed_index = _build_real_seed_index(
            dirs.manifests / "train_manifest.json",
            selection_encoder,
            image_size=int(cfg.data.image_size),
            device=device,
            batch_size=seed_embedding_batch_size,
        )
        logger.info("[Stage 5-Gen] Indexed %d real seed ear crops.", len(real_seed_index["paths"]))
    elif img2img_enabled:
        logger.info(
            "[Stage 5-Gen] Using %d plan-provided img2img source-image lists (strength=%.2f).",
            len(variant_sources),
            img2img_strength,
        )

    gen_manifest: Dict[str, List[str]] = {}
    selection_details: Dict[str, Dict[str, float]] = {}
    selected_scores: List[float] = []
    target_cosines: List[float] = []
    anchor_cosines: List[float] = []
    anchor_margins: List[float] = []
    visual_scores: List[float] = []

    logger.info(
        "[Stage 5-Gen] Generating %d images with identity-aware selection: %d candidates / sample, generation_size=%d, save_size=%d",
        sum(len(v) for v in variants_dict.values()),
        num_candidates,
        generation_image_size,
        save_image_size,
    )

    for syn_id, variants in tqdm(variants_dict.items(), desc="Generating identities"):
        id_dir = dirs.generated / syn_id
        id_dir.mkdir(parents=True, exist_ok=True)
        saved_paths: List[str] = []
        variants_tensor = F.normalize(torch.tensor(variants, dtype=torch.float32), p=2, dim=1)

        for batch_start in range(0, len(variants), batch_size):
            batch_embs = variants_tensor[batch_start: batch_start + batch_size]
            batch_embs_device = batch_embs.to(device)
            best_images = [None] * batch_embs.shape[0]
            best_meta = [None] * batch_embs.shape[0]

            for cand_idx in range(num_candidates):
                prompts = [
                    strengthen_prompt(random.choice(attribute_prompts), prompt_prefix=prompt_prefix, prompt_suffix=prompt_suffix)
                    for _ in range(batch_embs.shape[0])
                ]
                seed = abs(hash((syn_id, batch_start, cand_idx, int(cfg.diffusion.seed)))) % (2 ** 31)
                generator = torch.Generator(device=device).manual_seed(seed)
                seed_paths = None
                if img2img_enabled:
                    source_paths_for_id = list(variant_sources.get(syn_id, []))
                    if source_paths_for_id:
                        seed_paths = [
                            str(source_paths_for_id[(batch_start + local_idx) % len(source_paths_for_id)])
                            for local_idx in range(batch_embs.shape[0])
                        ]
                    else:
                        if real_seed_index is None:
                            raise RuntimeError("img2img mode requires either variant_sources or a real seed index.")
                        seed_paths = _select_img2img_seed_paths(
                            batch_embs=batch_embs,
                            real_seed_index=real_seed_index,
                            batch_start=batch_start,
                            cand_idx=cand_idx,
                            top_k=img2img_seed_top_k,
                        )
                    init_images = _prepare_diffusion_seed_batch(
                        seed_paths=seed_paths,
                        root=dirs.root,
                        image_size=generation_image_size,
                        device=device,
                    )
                    images = model.generate_img2img(
                        identity_emb=batch_embs_device,
                        init_images=init_images,
                        prompt=prompts,
                        num_inference_steps=int(cfg.diffusion.num_inference_steps),
                        guidance_scale=float(cfg.diffusion.guidance_scale),
                        strength=img2img_strength,
                        negative_prompt=negative_prompt,
                        generator=generator,
                        device=device,
                    )
                else:
                    images = model.generate(
                        identity_emb=batch_embs_device,
                        prompt=prompts,
                        num_inference_steps=int(cfg.diffusion.num_inference_steps),
                        guidance_scale=float(cfg.diffusion.guidance_scale),
                        negative_prompt=negative_prompt,
                        image_size=generation_image_size,
                        generator=generator,
                        device=device,
                    )
                metrics = _score_candidates(
                    images,
                    target_embs=batch_embs,
                    target_syn_id=syn_id,
                    anchor_centers=anchor_centers,
                    encoder=selection_encoder,
                    image_size=int(cfg.data.image_size),
                    device=device,
                    identity_weight=identity_weight,
                    anchor_margin_weight=anchor_margin_weight,
                    visual_weight=visual_weight,
                )

                for local_idx, meta in enumerate(metrics):
                    current_best = best_meta[local_idx]
                    if current_best is None or meta["combined_selection_score"] > current_best["combined_selection_score"]:
                        best_images[local_idx] = images[local_idx].detach().cpu()
                        best_meta[local_idx] = {
                            **meta,
                            "prompt": prompts[local_idx],
                            "candidate_index": int(cand_idx),
                            "seed": int(seed),
                        }
                        if seed_paths is not None:
                            best_meta[local_idx]["init_image"] = seed_paths[local_idx]
                            best_meta[local_idx]["img2img_strength"] = float(img2img_strength)

            for i, (img_tensor, meta) in enumerate(zip(best_images, best_meta)):
                if img_tensor is None or meta is None:
                    continue
                img_idx = batch_start + i
                save_path = id_dir / f"img_{img_idx:04d}.jpg"
                pil_image = _tensor_to_pil(img_tensor)
                pil_image = _maybe_resize_for_save(pil_image, save_image_size=save_image_size)
                pil_image.save(save_path, quality=95)
                rel_path = str(save_path.relative_to(dirs.root))
                saved_paths.append(rel_path)
                selection_details[rel_path] = meta
                selected_scores.append(meta["combined_selection_score"])
                target_cosines.append(meta["target_identity_cosine"])
                anchor_cosines.append(meta["target_anchor_cosine"])
                anchor_margins.append(meta["anchor_assignment_margin"])
                visual_scores.append(meta["visual_clarity_score"])

        gen_manifest[syn_id] = saved_paths

    manifest_path = dirs.manifests / "generated_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(gen_manifest, f, indent=2)

    selection_path = dirs.verification / "generation_selection_scores.json"
    with open(selection_path, "w") as f:
        json.dump(selection_details, f, indent=2)

    summary = {
        "mode": str(cfg.synthetic.get("mode", "diffusion_anchor")),
        "base_model_source": str(model.pretrained_source),
        "base_model_source_is_local": bool(model.pretrained_source_is_local),
        "img2img_enabled": bool(img2img_enabled),
        "img2img_strength": float(img2img_strength) if img2img_enabled else None,
        "img2img_seed_top_k": int(img2img_seed_top_k) if img2img_enabled else None,
        "max_generation_identities": int(max_generation_identities) if max_generation_identities else None,
        "max_variants_per_identity": int(max_variants_per_identity) if max_variants_per_identity else None,
        "num_identities": len(gen_manifest),
        "num_images": sum(len(v) for v in gen_manifest.values()),
        "manifest": str(manifest_path),
        "selection_scores": str(selection_path),
        "generation_image_size": int(generation_image_size),
        "save_image_size": int(save_image_size),
        "num_candidates_per_variant": int(num_candidates),
        "mean_target_identity_cosine": float(sum(target_cosines) / len(target_cosines)) if target_cosines else 0.0,
        "mean_target_anchor_cosine": float(sum(anchor_cosines) / len(anchor_cosines)) if anchor_cosines else 0.0,
        "mean_anchor_assignment_margin": float(sum(anchor_margins) / len(anchor_margins)) if anchor_margins else 0.0,
        "mean_visual_clarity_score": float(sum(visual_scores) / len(visual_scores)) if visual_scores else 0.0,
        "mean_combined_selection_score": float(sum(selected_scores) / len(selected_scores)) if selected_scores else 0.0,
    }
    with open(dirs.verification / "generation_report.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "[Stage 5-Gen] Generated %d selected images across %d identities. mean_target_cos=%.4f mean_anchor_margin=%.4f mean_visual=%.4f",
        summary["num_images"],
        summary["num_identities"],
        summary["mean_target_identity_cosine"],
        summary["mean_anchor_assignment_margin"],
        summary["mean_visual_clarity_score"],
    )
    return str(dirs.generated)
