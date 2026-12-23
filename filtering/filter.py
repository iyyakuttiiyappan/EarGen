"""
filtering/filter.py
Stage 5b: quality filtering and privacy audit for generated data.

This revision adds a safety net for over-pruning: if the strict filters remove
nearly everything, we rebuild a smaller training manifest from the highest-
scoring generated samples so downstream evaluation can still run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from utils.compat import build_attack_model, roc_auc_binary, roc_curve_binary, tensor_to_numpy, train_test_split_safe
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:  # pragma: no cover - optional dependency
    import imagehash
except Exception:  # pragma: no cover
    imagehash = None

from data.dataset import encoder_val_augmentations
from models.encoder import EarIDEncoder, load_encoder
from utils.logger import get_logger
from utils.paths import ensure_run_dirs

logger = get_logger("filter")


class ImagePathDataset(Dataset):
    def __init__(self, paths: List[Path], image_size: int):
        self.paths = paths
        self.transform = encoder_val_augmentations(image_size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = np.array(Image.open(self.paths[idx]).convert("RGB"))
        return self.transform(img)


@torch.no_grad()
def extract_embeddings(
    image_paths: List[Path],
    encoder: EarIDEncoder,
    image_size: int,
    device: str,
    batch_size: int = 128,
) -> torch.Tensor:
    dataset = ImagePathDataset(image_paths, image_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    encoder.eval()
    all_embs = []
    for batch in loader:
        all_embs.append(encoder(batch.to(device)).cpu())
    return torch.cat(all_embs, dim=0) if all_embs else torch.empty(0, encoder.embedding_dim)



def summarize_manifest(manifest: Dict[str, List[str]]) -> Dict[str, int]:
    counts = [len(paths) for paths in manifest.values() if paths]
    return {
        "num_ids": int(len(counts)),
        "num_images": int(sum(counts)),
        "min_images_per_id": int(min(counts)) if counts else 0,
        "max_images_per_id": int(max(counts)) if counts else 0,
    }



def load_generation_score_map(score_path: Path) -> Dict[str, Dict[str, float]]:
    if not score_path.exists():
        return {}
    with open(score_path) as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}



def cosine_quality_filter(
    gen_manifest: Dict[str, List[str]],
    out_root: Path,
    encoder: EarIDEncoder,
    device: str,
    image_size: int,
    intra_min: float = 0.60,
    inter_max: float = 0.40,
) -> Tuple[Dict[str, List[str]], Dict]:
    logger.info("Computing per-identity embeddings...")
    id_centroids: Dict[str, torch.Tensor] = {}
    id_all_embs: Dict[str, torch.Tensor] = {}
    per_id_stats = {}

    for syn_id, rel_paths in tqdm(gen_manifest.items(), desc="Embedding extraction"):
        paths = [out_root / p for p in rel_paths]
        embs = extract_embeddings(paths, encoder, image_size, device)
        if embs.numel() == 0:
            continue
        id_all_embs[syn_id] = embs
        centroid = F.normalize(embs.mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
        id_centroids[syn_id] = centroid

    filtered_manifest: Dict[str, List[str]] = {}
    intra_stats = []
    for syn_id, rel_paths in gen_manifest.items():
        if syn_id not in id_all_embs:
            continue
        centroid = id_centroids[syn_id]
        embs = id_all_embs[syn_id]
        sims = F.cosine_similarity(embs, centroid.unsqueeze(0).expand_as(embs), dim=1)
        keep_mask = sims >= intra_min
        kept_paths = [p for p, keep in zip(rel_paths, keep_mask.tolist()) if keep]
        if kept_paths:
            filtered_manifest[syn_id] = kept_paths
            mean_sim = sims[keep_mask].mean().item()
            intra_stats.append(mean_sim)
            per_id_stats[syn_id] = {
                "original_images": len(rel_paths),
                "kept_images": len(kept_paths),
                "mean_intra_cosine": float(mean_sim),
            }

    ids = list(filtered_manifest.keys())
    if len(ids) >= 2:
        centroids = torch.stack([id_centroids[i] for i in ids], dim=0)
        inter_sim = centroids @ centroids.T
        mask = ~torch.eye(len(ids), dtype=torch.bool)
        inter_sim_off = inter_sim[mask]
        max_inter = inter_sim_off.max().item()
        mean_inter = inter_sim_off.mean().item()
        inter_violations = int((inter_sim_off > inter_max).sum().item())
    else:
        max_inter = 0.0
        mean_inter = 0.0
        inter_violations = 0

    quality_report = {
        "ids_after_intra_filter": len(filtered_manifest),
        "mean_intra_cosine": float(np.mean(intra_stats)) if intra_stats else 0.0,
        "max_inter_cosine": float(max_inter),
        "mean_inter_cosine": float(mean_inter),
        "inter_violations": inter_violations,
        "per_identity": per_id_stats,
    }
    return filtered_manifest, quality_report



def duplicate_filter(manifest: Dict[str, List[str]], out_root: Path, phash_threshold: int = 10) -> Tuple[Dict[str, List[str]], int]:
    if imagehash is None:
        logger.warning("imagehash not installed; skipping duplicate filtering.")
        return manifest, 0

    filtered = {}
    all_hashes: Dict[str, object] = {}
    total_removed = 0
    for syn_id, rel_paths in tqdm(manifest.items(), desc="pHash dedup"):
        kept = []
        for p in rel_paths:
            full_path = out_root / p
            try:
                h = imagehash.phash(Image.open(full_path))
            except Exception:
                continue
            is_dup = any(abs(h - existing_hash) < phash_threshold for existing_hash in all_hashes.values())
            if is_dup:
                total_removed += 1
                continue
            all_hashes[p] = h
            kept.append(p)
        if kept:
            filtered[syn_id] = kept
    logger.info(f"Duplicate filter removed {total_removed} images.")
    return filtered, total_removed



def generation_score_filter(
    manifest: Dict[str, List[str]],
    score_path: Path,
    min_target_identity_cosine: float | None = None,
    min_anchor_assignment_margin: float | None = None,
    min_visual_clarity_score: float | None = None,
) -> Tuple[Dict[str, List[str]], Dict[str, int]]:
    score_map = load_generation_score_map(score_path)
    if not score_map:
        logger.info("Generation score file not found; skipping single-ear score gate.")
        return manifest, {
            "removed_low_target_identity": 0,
            "removed_low_anchor_assignment_margin": 0,
            "removed_low_visual_clarity": 0,
            "removed_missing_scores": 0,
        }

    filtered: Dict[str, List[str]] = {}
    removed_target = 0
    removed_margin = 0
    removed_visual = 0
    removed_missing = 0

    for syn_id, rel_paths in manifest.items():
        kept = []
        for rel_path in rel_paths:
            score = score_map.get(rel_path)
            if score is None:
                removed_missing += 1
                continue
            if min_target_identity_cosine is not None and float(score.get("target_identity_cosine", -1.0)) < float(min_target_identity_cosine):
                removed_target += 1
                continue
            if min_anchor_assignment_margin is not None and float(score.get("anchor_assignment_margin", -999.0)) < float(min_anchor_assignment_margin):
                removed_margin += 1
                continue
            if min_visual_clarity_score is not None and float(score.get("visual_clarity_score", -1.0)) < float(min_visual_clarity_score):
                removed_visual += 1
                continue
            kept.append(rel_path)
        if kept:
            filtered[syn_id] = kept

    stats = {
        "removed_low_target_identity": int(removed_target),
        "removed_low_anchor_assignment_margin": int(removed_margin),
        "removed_low_visual_clarity": int(removed_visual),
        "removed_missing_scores": int(removed_missing),
    }
    logger.info(
        "Generation score gate removed %d low-identity, %d low-margin, %d low-clarity, %d missing-score images.",
        stats["removed_low_target_identity"],
        stats["removed_low_anchor_assignment_margin"],
        stats["removed_low_visual_clarity"],
        stats["removed_missing_scores"],
    )
    return filtered, stats



def rescue_manifest_from_generation_scores(
    manifest: Dict[str, List[str]],
    score_map: Dict[str, Dict[str, float]],
    keep_top_per_id: int = 2,
    min_target_identity_cosine: float | None = 0.05,
    min_anchor_assignment_margin: float | None = None,
    min_visual_clarity_score: float | None = 0.18,
    force_keep_best_if_still_empty: bool = True,
) -> Tuple[Dict[str, List[str]], Dict[str, object]]:
    rescued: Dict[str, List[str]] = {}
    rescued_without_force = 0

    for syn_id, rel_paths in manifest.items():
        ranked = []
        for rel_path in rel_paths:
            score = score_map.get(rel_path, {})
            target = float(score.get("target_identity_cosine", -1.0))
            visual = float(score.get("visual_clarity_score", -1.0))
            margin = float(score.get("anchor_assignment_margin", -999.0))
            combined = float(score.get("combined_selection_score", 0.60 * target + 0.25 * margin + 0.15 * visual))
            ranked.append((combined, visual, target, margin, rel_path))
        ranked.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)

        kept = []
        for _, visual, target, margin, rel_path in ranked:
            if min_target_identity_cosine is not None and target < float(min_target_identity_cosine):
                continue
            if min_anchor_assignment_margin is not None and margin < float(min_anchor_assignment_margin):
                continue
            if min_visual_clarity_score is not None and visual < float(min_visual_clarity_score):
                continue
            kept.append(rel_path)
            if len(kept) >= int(max(1, keep_top_per_id)):
                break

        if kept:
            rescued[syn_id] = kept
            rescued_without_force += len(kept)

    force_kept = 0
    if not rescued and force_keep_best_if_still_empty:
        logger.warning(
            "Strict filtering removed every generated sample. Force-keeping the best-ranked image per identity as a last-resort fallback."
        )
        for syn_id, rel_paths in manifest.items():
            ranked = []
            for rel_path in rel_paths:
                score = score_map.get(rel_path, {})
                target = float(score.get("target_identity_cosine", -1.0))
                visual = float(score.get("visual_clarity_score", -1.0))
                margin = float(score.get("anchor_assignment_margin", -999.0))
                combined = float(score.get("combined_selection_score", 0.60 * target + 0.25 * margin + 0.15 * visual))
                ranked.append((combined, visual, target, margin, rel_path))
            ranked.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
            if ranked:
                rescued[syn_id] = [ranked[0][4]]
                force_kept += 1

    stats = {
        "fallback_force_kept_best": int(force_kept),
        "fallback_rescued_ids": int(len(rescued)),
        "fallback_rescued_images": int(sum(len(v) for v in rescued.values())),
        "fallback_rescued_without_force": int(rescued_without_force),
        "fallback_keep_top_per_id": int(max(1, keep_top_per_id)),
        "fallback_min_target_identity_cosine": None if min_target_identity_cosine is None else float(min_target_identity_cosine),
        "fallback_min_anchor_assignment_margin": None if min_anchor_assignment_margin is None else float(min_anchor_assignment_margin),
        "fallback_min_single_ear_visual_score": None if min_visual_clarity_score is None else float(min_visual_clarity_score),
    }
    return rescued, stats


def membership_inference_audit(cfg, encoder: EarIDEncoder, device: str) -> Dict[str, object]:
    logger.info("[MIA Audit] Running membership inference proxy attack...")
    dirs = ensure_run_dirs(cfg)

    with open(dirs.manifests / "train_manifest.json") as f:
        train_manifest = json.load(f)
    with open(dirs.manifests / "holdout_manifest.json") as f:
        holdout_manifest = json.load(f)

    member_paths, nonmember_paths = [], []
    for paths in list(train_manifest.values())[:50]:
        member_paths.extend([dirs.root / p for p in paths[:5]])
    for paths in list(holdout_manifest.values())[:50]:
        nonmember_paths.extend([dirs.root / p for p in paths[:5]])

    if not member_paths or not nonmember_paths:
        logger.warning("[MIA Audit] Insufficient images; skipping audit.")
        return {
            "auc": 0.5,
            "should_retrain": False,
            "fpr": [0.0, 1.0],
            "tpr": [0.0, 1.0],
            "num_member_images": len(member_paths),
            "num_nonmember_images": len(nonmember_paths),
        }

    member_embs = extract_embeddings(member_paths, encoder, cfg.data.image_size, device)
    nonmember_embs = extract_embeddings(nonmember_paths, encoder, cfg.data.image_size, device)
    X = tensor_to_numpy(torch.cat([member_embs, nonmember_embs], dim=0), dtype=np.float32)
    y = np.concatenate([np.ones(len(member_embs)), np.zeros(len(nonmember_embs))])

    X_train, X_test, y_train, y_test = train_test_split_safe(X, y, test_size=0.3, random_state=42, stratify=y)
    attack_model = build_attack_model(cfg.filtering.mia_attack_model, int(cfg.filtering.mia_epochs))
    attack_model.fit(X_train, y_train)
    y_pred_proba = attack_model.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_binary(y_test, y_pred_proba))
    fpr, tpr, _ = roc_curve_binary(y_test, y_pred_proba)
    should_retrain = auc > float(cfg.filtering.mia_auc_threshold)
    return {
        "auc": auc,
        "should_retrain": should_retrain,
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "num_member_images": int(len(member_paths)),
        "num_nonmember_images": int(len(nonmember_paths)),
    }



def run_filter_pipeline(cfg, retrain_round: int = 0) -> Dict:
    dirs = ensure_run_dirs(cfg)
    device = cfg.experiment.device if torch.cuda.is_available() else "cpu"

    with open(dirs.manifests / "generated_manifest.json") as f:
        gen_manifest = json.load(f)
    logger.info(f"[Stage 5] Filtering {len(gen_manifest)} identities and {sum(len(v) for v in gen_manifest.values())} images.")

    encoder = load_encoder(
        str(dirs.checkpoints / "earid_encoder.pth"),
        cfg,
        device=device,
        backbone=cfg.encoder.backbone,
        embedding_dim=int(cfg.encoder.embedding_dim),
    )

    score_path = dirs.verification / "generation_selection_scores.json"
    score_map = load_generation_score_map(score_path)

    filtered_manifest, generation_score_stats = generation_score_filter(
        gen_manifest,
        score_path,
        min_target_identity_cosine=cfg.filtering.get("min_target_identity_cosine"),
        min_anchor_assignment_margin=cfg.filtering.get("min_anchor_assignment_margin"),
        min_visual_clarity_score=cfg.filtering.get("min_single_ear_visual_score"),
    )
    filtered_manifest, quality_report = cosine_quality_filter(
        filtered_manifest,
        dirs.root,
        encoder,
        device,
        image_size=int(cfg.data.image_size),
        intra_min=float(cfg.filtering.intra_id_min_cosine),
        inter_max=float(cfg.filtering.inter_id_max_cosine),
    )
    filtered_manifest, num_duplicates_removed = duplicate_filter(
        filtered_manifest,
        dirs.root,
        phash_threshold=int(cfg.filtering.phash_threshold),
    )

    strict_summary = summarize_manifest(filtered_manifest)
    rescue_report = {
        "fallback_rescue_applied": False,
        "fallback_force_kept_best": 0,
        "fallback_rescued_ids": 0,
        "fallback_rescued_images": 0,
        "fallback_rescued_without_force": 0,
    }

    min_final_ids = int(cfg.filtering.get("min_final_ids_for_evaluation", 2))
    min_final_images = int(cfg.filtering.get("min_final_images_for_evaluation", 8))
    if strict_summary["num_ids"] < min_final_ids or strict_summary["num_images"] < min_final_images:
        logger.warning(
            "[Stage 5] Strict filtering left too little data for evaluation (ids=%d, images=%d). Applying relaxed fallback selection.",
            strict_summary["num_ids"],
            strict_summary["num_images"],
        )
        rescued_manifest, rescue_stats = rescue_manifest_from_generation_scores(
            gen_manifest,
            score_map,
            keep_top_per_id=int(cfg.filtering.get("rescue_keep_top_per_id", 2)),
            min_target_identity_cosine=cfg.filtering.get("rescue_min_target_identity_cosine", 0.05),
            min_anchor_assignment_margin=cfg.filtering.get("rescue_min_anchor_assignment_margin", -0.02),
            min_visual_clarity_score=cfg.filtering.get("rescue_min_single_ear_visual_score", 0.18),
            force_keep_best_if_still_empty=bool(cfg.filtering.get("rescue_force_keep_best_if_still_empty", True)),
        )
        rescued_manifest, rescued_duplicates_removed = duplicate_filter(
            rescued_manifest,
            dirs.root,
            phash_threshold=int(cfg.filtering.phash_threshold),
        )
        rescued_summary = summarize_manifest(rescued_manifest)

        if rescued_summary["num_images"] > strict_summary["num_images"]:
            filtered_manifest = rescued_manifest
            num_duplicates_removed = rescued_duplicates_removed
            rescue_report = {
                **rescue_stats,
                "fallback_rescue_applied": True,
                "strict_pre_rescue_ids": int(strict_summary["num_ids"]),
                "strict_pre_rescue_images": int(strict_summary["num_images"]),
                "post_rescue_ids": int(rescued_summary["num_ids"]),
                "post_rescue_images": int(rescued_summary["num_images"]),
            }
            logger.warning(
                "[Stage 5] Using relaxed fallback manifest with %d IDs and %d images.",
                rescued_summary["num_ids"],
                rescued_summary["num_images"],
            )

    mia = membership_inference_audit(cfg, encoder, device)

    with open(dirs.manifests / "filtered_manifest.json", "w") as f:
        json.dump(filtered_manifest, f, indent=2)

    final_summary = summarize_manifest(filtered_manifest)
    report = {
        **quality_report,
        **generation_score_stats,
        **rescue_report,
        "num_duplicates_removed": int(num_duplicates_removed),
        "mia_auc": float(mia["auc"]),
        "privacy_passed": not bool(mia["should_retrain"]),
        "should_retrain_with_dp": bool(mia["should_retrain"]),
        "strict_filtered_ids": int(strict_summary["num_ids"]),
        "strict_filtered_images": int(strict_summary["num_images"]),
        "final_ids": int(final_summary["num_ids"]),
        "final_images": int(final_summary["num_images"]),
        "final_min_images_per_id": int(final_summary["min_images_per_id"]),
        "final_max_images_per_id": int(final_summary["max_images_per_id"]),
        "mia_curve": {"fpr": mia["fpr"], "tpr": mia["tpr"]},
        "mia_member_images": mia["num_member_images"],
        "mia_nonmember_images": mia["num_nonmember_images"],
        "retrain_round": retrain_round,
    }

    for path in [dirs.logs / "filter_report.json", dirs.verification / "filter_report.json"]:
        with open(path, "w") as f:
            json.dump(report, f, indent=2)

    if report["should_retrain_with_dp"] and retrain_round < int(cfg.filtering.get("dp_retrain_max_rounds", 1)):
        logger.warning("Privacy audit exceeded threshold; retraining encoder with DP-SGD once.")
        from training.train_encoder import train_encoder

        train_encoder(cfg, dp_enabled=True)
        return run_filter_pipeline(cfg, retrain_round=retrain_round + 1)

    logger.info(f"[Stage 5] Filtering complete. Final dataset: {report['final_ids']} IDs, {report['final_images']} images")
    return report
