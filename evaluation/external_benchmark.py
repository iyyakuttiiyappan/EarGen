from __future__ import annotations

import csv
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from data.prepare import (
    SideHandlingConfig,
    _aggregate_known_side_fraction,
    _cfg_section,
    _split_identity_by_side,
    discover_identities,
    get_detector,
    infer_ear_side,
    preprocess_image,
)
from evaluation.evaluate import _prepare_eval_views, compute_eer, compute_tar_at_far
from generation.quality import single_ear_visual_metrics
from models.encoder import load_encoder
from models.side_classifier import INDEX_TO_SIDE, load_side_classifier
from utils.compat import roc_auc_binary, tensor_to_numpy
from utils.logger import get_logger
from utils.paths import ensure_run_dirs, resolve_path, repo_root

logger = get_logger("external_benchmark")
SUPPORTED_DATASETS = ["EarVN1", "AMI", "IITDelhi", "UERC"]
KNOWN_SIDES = {"left", "right"}


def _sanitize_embedding_tensor(tensor: torch.Tensor, *, renormalize: bool = True) -> tuple[torch.Tensor, Dict[str, int]]:
    if tensor.numel() == 0:
        return tensor, {"nonfinite_rows": 0, "zero_norm_rows": 0}
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    nonfinite_rows = int((~torch.isfinite(tensor).all(dim=1)).sum().item())
    cleaned = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    if renormalize:
        norms = torch.linalg.norm(cleaned, dim=1, keepdim=True)
        zero_rows = int((norms.squeeze(1) <= 1e-12).sum().item())
        cleaned = cleaned / torch.clamp(norms, min=1e-12)
    else:
        zero_rows = 0
    return cleaned, {"nonfinite_rows": nonfinite_rows, "zero_norm_rows": zero_rows}


def _sanitize_embedding_array(embs: np.ndarray, *, renormalize: bool = True) -> tuple[np.ndarray, Dict[str, int]]:
    arr = np.asarray(embs, dtype=np.float32)
    if arr.size == 0:
        return arr, {"nonfinite_rows": 0, "zero_norm_rows": 0}
    if arr.ndim == 1:
        arr = arr[None, :]
    nonfinite_rows = int((~np.isfinite(arr).all(axis=1)).sum())
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    if renormalize:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        zero_rows = int((norms.squeeze(1) <= 1e-12).sum())
        arr = arr / np.clip(norms, 1e-12, None)
    else:
        zero_rows = 0
    return arr, {"nonfinite_rows": nonfinite_rows, "zero_norm_rows": zero_rows}


def _sanitize_score_array(scores: np.ndarray) -> tuple[np.ndarray, int]:
    arr = np.asarray(scores, dtype=np.float32)
    if arr.size == 0:
        return arr, 0
    mask = np.isfinite(arr)
    removed = int((~mask).sum())
    return arr[mask], removed


PROTOCOL_PRESET_OVERRIDES = {
    "single_shot_strict": {
        "gallery_selection": "random",
        "probe_selection": "random",
        "gallery_images_per_id": 1,
        "probe_images_per_id": 1,
        "template_verification_enabled": False,
        "quality_gate": {"enabled": False},
    },
    "single_shot_quality": {
        "gallery_selection": "quality_top",
        "probe_selection": "quality_next",
        "gallery_images_per_id": 1,
        "probe_images_per_id": 1,
        "template_verification_enabled": False,
        "quality_gate": {"enabled": False},
    },
    "template_quality": {
        "gallery_selection": "quality_top",
        "probe_selection": "quality_next",
        "template_verification_enabled": True,
        "quality_gate": {"enabled": True},
    },
    "latex_template_quality": {
        "gallery_selection": "quality_top",
        "probe_selection": "quality_next",
        "gallery_images_per_id": 2,
        "probe_images_per_id": 4,
        "gallery_images_per_id_by_dataset": None,
        "probe_images_per_id_by_dataset": None,
        "template_verification_enabled": True,
        "quality_gate": {"enabled": True},
    },
}


_SIDE_MODEL_CACHE = {}


def _candidate_side_ckpts(cfg) -> List[Path]:
    candidates = []
    try:
        output_root = resolve_path(str(_cfg_get(getattr(cfg, "paths", {}), "output_root", "./outputs/earsynth")))
    except Exception:
        output_root = repo_root() / "outputs"
    candidates.append(Path(output_root) / "checkpoints" / "side_classifier.pth")
    candidates.append(Path(output_root) / "checkpoints" / "side_classifier_v19.pth")
    candidates.append(repo_root() / "outputs" / "earsynth_earvn" / "checkpoints" / "side_classifier.pth")
    seen = []
    for cand in candidates:
        if cand not in seen:
            seen.append(cand)
    return seen


def _load_side_model_if_available(cfg, device: str = "cpu"):
    key = (str(_cfg_get(getattr(cfg, "paths", {}), "output_root", "./outputs/earsynth")), device)
    if key in _SIDE_MODEL_CACHE:
        return _SIDE_MODEL_CACHE[key]
    for ckpt in _candidate_side_ckpts(cfg):
        if ckpt.exists():
            try:
                model = load_side_classifier(str(ckpt), device=device)
                _SIDE_MODEL_CACHE[key] = model
                return model
            except Exception as exc:
                logger.warning("Failed to load side classifier %s: %s", ckpt, exc)
    _SIDE_MODEL_CACHE[key] = None
    return None


def _side_tensor_from_image(image: np.ndarray, image_size: int = 96) -> torch.Tensor:
    import cv2
    img = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1)))
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)


@torch.no_grad()
def _predict_side_from_image(side_model, image: np.ndarray, image_size: int = 96, mode: str = "tta_consensus") -> Tuple[str | None, float]:
    if side_model is None:
        return None, 0.0
    device = next(side_model.parameters()).device
    orig = _side_tensor_from_image(image, image_size=image_size)
    mode = str(mode or "single")
    if mode in {"single", "none"}:
        probs = side_model.predict_proba(orig.to(device))
        conf, idx = torch.max(probs, dim=1)
        return INDEX_TO_SIDE.get(int(idx.item())), float(conf.item())

    flipped_img = np.ascontiguousarray(np.fliplr(image))
    flipped = _side_tensor_from_image(flipped_img, image_size=image_size)
    probs_orig = side_model.predict_proba(orig.to(device)).squeeze(0)
    probs_flip = side_model.predict_proba(flipped.to(device)).squeeze(0)
    mirrored_flip = torch.stack([probs_flip[1], probs_flip[0]])
    consensus = 0.5 * (probs_orig + mirrored_flip)
    conf, idx = torch.max(consensus, dim=0)
    agreement = float(1.0 - torch.abs(probs_orig[0] - mirrored_flip[0]).item())
    combined_conf = float(0.5 * conf.item() + 0.5 * agreement)
    return INDEX_TO_SIDE.get(int(idx.item())), combined_conf


def _cfg_get(section, key, default=None):
    if section is None:
        return default
    if hasattr(section, "get"):
        return section.get(key, default)
    return getattr(section, key, default)


def _section_set(section, key, value):
    if hasattr(section, "__setitem__"):
        section[key] = value
    else:
        setattr(section, key, value)


def _deep_update_section(section, updates: Dict[str, object]) -> None:
    for key, value in updates.items():
        if isinstance(value, dict):
            current = _cfg_get(section, key, None)
            if current is None:
                current = {}
                _section_set(section, key, current)
            _deep_update_section(current, value)
        else:
            _section_set(section, key, value)


def _apply_protocol_preset(cfg) -> Dict[str, object]:
    ext = getattr(cfg, "external_benchmark", None)
    if ext is None:
        return {"name": "custom", "applied": False}
    preset = str(_cfg_get(ext, "protocol_preset", "custom") or "custom")
    overrides = PROTOCOL_PRESET_OVERRIDES.get(preset)
    if overrides:
        _deep_update_section(ext, overrides)
    return {"name": preset, "applied": bool(overrides)}


def _ensure_dirs(root: Path) -> Dict[str, Path]:
    dirs = {
        "root": root,
        "processed": root / "processed",
        "results": root / "results",
        "plots": root / "plots",
        "embeddings": root / "embeddings",
        "manifests": root / "manifests",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def _normalize_path_string(value: str | Path) -> str:
    return os.path.expandvars(str(value).strip())


def _probe_dir(path: Path) -> Dict[str, object]:
    probe = {
        "requested": str(path),
        "exists": False,
        "is_dir": False,
        "resolved": str(path),
        "num_child_entries": 0,
        "num_images_recursive": 0,
    }
    try:
        probe["exists"] = bool(path.exists())
        probe["is_dir"] = bool(path.is_dir())
        probe["resolved"] = str(path.resolve()) if path.exists() else str(path)
        if path.exists() and path.is_dir():
            entries = list(path.iterdir())
            probe["num_child_entries"] = int(len(entries))
            from data.prepare import _image_files

            probe["num_images_recursive"] = int(len(_image_files(path)))
            probe["sample_children"] = [p.name for p in sorted(entries)[:8]]
    except Exception as exc:  # pragma: no cover - debug aid only
        probe["error"] = str(exc)
    return probe


def _case_insensitive_match(path: Path) -> Path | None:
    parent = path.parent
    target = path.name.lower()
    if not parent.exists() or not parent.is_dir():
        return None
    for child in parent.iterdir():
        if child.name.lower() == target:
            return child
    return None


def _find_image_bearing_descendant(path: Path, max_depth: int = 2) -> Path | None:
    from data.prepare import _image_files

    if not path.exists() or not path.is_dir():
        return None
    if len(_image_files(path)) > 0:
        return path

    frontier = [(path, 0)]
    best = None
    best_count = 0
    while frontier:
        current, depth = frontier.pop(0)
        if depth >= max_depth:
            continue
        try:
            children = [p for p in current.iterdir() if p.is_dir()]
        except Exception:
            continue
        for child in children:
            try:
                count = len(_image_files(child))
            except Exception:
                count = 0
            if count > best_count:
                best = child
                best_count = count
            frontier.append((child, depth + 1))
    return best if best_count > 0 else None


def _external_dataset_folder(cfg, dataset_key: str) -> Path:
    ext = getattr(cfg, "external_benchmark", {})
    root = resolve_path(_normalize_path_string(_cfg_get(ext, "data_root", "./test_data")))
    ds_map = _cfg_get(ext, "datasets", {}) or {}
    folder = _cfg_get(ds_map, dataset_key, None)
    if folder is None and hasattr(cfg, "paths"):
        path_ds_map = _cfg_get(cfg.paths, "datasets", {}) or {}
        folder = _cfg_get(path_ds_map, dataset_key, None)
    if folder is None:
        folder = {"EarVN1": "EarVN1.0"}.get(dataset_key, dataset_key)
    folder = _normalize_path_string(folder or dataset_key)
    return (root / folder).resolve()


def _resolve_existing_external_dataset_dir(cfg, dataset_key: str) -> Tuple[Path, Dict[str, object]]:
    requested = _external_dataset_folder(cfg, dataset_key)
    probe = {"requested": str(requested)}
    candidate = Path(_normalize_path_string(requested))
    if candidate.exists() and candidate.is_dir():
        nested = _find_image_bearing_descendant(candidate, max_depth=2)
        if nested is not None and nested != candidate and len(list(candidate.iterdir())) <= 3:
            probe["fallback"] = "descendant_with_images"
            probe["descendant"] = str(nested)
            candidate = nested
        probe["final"] = str(candidate)
        probe["probe"] = _probe_dir(candidate)
        return candidate, probe

    ci = _case_insensitive_match(candidate)
    if ci is not None and ci.exists() and ci.is_dir():
        nested = _find_image_bearing_descendant(ci, max_depth=2)
        candidate = nested or ci
        probe["fallback"] = "case_insensitive_parent_match"
        probe["final"] = str(candidate)
        probe["probe"] = _probe_dir(candidate)
        return candidate, probe

    parent = candidate.parent
    desc = _find_image_bearing_descendant(parent, max_depth=2) if parent.exists() and parent.is_dir() else None
    if desc is not None and dataset_key.lower() in desc.as_posix().lower():
        probe["fallback"] = "parent_descendant_search"
        probe["final"] = str(desc)
        probe["probe"] = _probe_dir(desc)
        return desc, probe

    probe["final"] = str(candidate)
    probe["probe"] = _probe_dir(candidate)
    return candidate, probe


def _merge_side_cfg(cfg, dataset_key: str) -> SideHandlingConfig:
    base_side_cfg = _cfg_get(cfg.data, "side_handling", {}) or {}
    profile = _cfg_get(cfg.data.dataset_profiles, dataset_key, {}) or {}
    profile_side_cfg = _cfg_get(profile, "side_handling", {}) or {}
    merged = dict(base_side_cfg)
    merged.update(dict(profile_side_cfg))
    if not merged:
        merged = {"enabled": False}
    return SideHandlingConfig(merged)


def _dataset_profile(cfg, dataset_key: str):
    return _cfg_get(cfg.data.dataset_profiles, dataset_key, {}) or {}


def _discover_external_dataset(cfg, dataset_key: str):
    dataset_root, resolve_debug = _resolve_existing_external_dataset_dir(cfg, dataset_key)
    profile = _dataset_profile(cfg, dataset_key)
    ignore_dirnames = list(_cfg_get(cfg.data.discovery, "ignore_dirnames", []))
    strategy = _cfg_get(profile, "strategy", _cfg_get(cfg.data.discovery, "strategy", "auto"))
    filename_id_regex = _cfg_get(profile, "filename_id_regex", _cfg_get(cfg.data.discovery, "filename_id_regex", None))
    if not dataset_root.exists() or not dataset_root.is_dir():
        return {}, {
            "dataset": dataset_key,
            "dataset_root": str(dataset_root),
            "requested_dataset_root": str(_external_dataset_folder(cfg, dataset_key)),
            "missing": True,
            "num_images": 0,
            "num_identities": 0,
            "resolve_debug": resolve_debug,
        }, profile
    identities, summary = discover_identities(
        dataset_root,
        dataset_name=dataset_key,
        strategy=strategy,
        filename_id_regex=filename_id_regex,
        ignore_dirnames=ignore_dirnames,
    )
    summary["requested_dataset_root"] = str(_external_dataset_folder(cfg, dataset_key))
    summary["resolve_debug"] = resolve_debug
    if not identities:
        descendant = _find_image_bearing_descendant(dataset_root, max_depth=3)
        if descendant is not None and descendant != dataset_root:
            retry_identities, retry_summary = discover_identities(
                descendant,
                dataset_name=dataset_key,
                strategy=strategy,
                filename_id_regex=filename_id_regex,
                ignore_dirnames=ignore_dirnames,
            )
            if retry_identities:
                retry_summary["requested_dataset_root"] = str(_external_dataset_folder(cfg, dataset_key))
                retry_summary["resolve_debug"] = {**resolve_debug, "retry_descendant": str(descendant)}
                return retry_identities, retry_summary, profile
    return identities, summary, profile


def _cap_identity_paths(paths: List[Path], max_images: int | None, seed: int) -> List[Path]:
    chosen = list(paths)
    if max_images is not None and len(chosen) > int(max_images):
        rng = random.Random(int(seed))
        rng.shuffle(chosen)
        chosen = chosen[: int(max_images)]
    return sorted(chosen)


def _quality_score_from_image(image: np.ndarray) -> Tuple[float, Dict[str, float]]:
    metrics = single_ear_visual_metrics(image)
    score = (
        0.60 * float(metrics.get("single_ear_score", 0.0))
        + 0.20 * float(metrics.get("sharpness_score", 0.0))
        + 0.10 * float(metrics.get("edge_score", 0.0))
        + 0.10 * float(metrics.get("fill_score", 0.0))
    )
    metrics["quality_score"] = float(np.clip(score, 0.0, 1.0))
    return metrics["quality_score"], metrics


def _quality_sort_paths(paths: List[str], path_meta: Dict[str, Dict[str, object]]) -> List[str]:
    return sorted(
        paths,
        key=lambda p: (
            -float(path_meta.get(str(p), {}).get("quality_score", 0.0)),
            str(p),
        ),
    )


def _quality_gate_manifest(
    manifest: Dict[str, List[str]],
    path_meta: Dict[str, Dict[str, object]],
    *,
    top_fraction: float,
    min_images_per_id: int,
    max_images_per_id: int | None,
) -> Dict[str, List[str]]:
    gated: Dict[str, List[str]] = {}
    for identity_id, paths in manifest.items():
        ranked = _quality_sort_paths(list(paths), path_meta)
        keep_n = max(int(min_images_per_id), int(round(len(ranked) * float(top_fraction))))
        if max_images_per_id is not None:
            keep_n = min(keep_n, int(max_images_per_id))
        chosen = ranked[:keep_n]
        if len(chosen) >= int(min_images_per_id):
            gated[identity_id] = chosen
    return gated


def preprocess_external_dataset(cfg, dataset_key: str, out_root: Path) -> Dict[str, object]:
    ext = getattr(cfg, "external_benchmark", {})
    min_images_per_id = int(_cfg_get(ext, "min_images_per_id", 2))
    max_images_per_id = _cfg_get(ext, "max_images_per_id", 12)
    seed = int(_cfg_get(ext, "seed", 42))
    selection_pool_per_id = _cfg_get(ext, "selection_pool_per_id", None)
    if selection_pool_per_id is None and max_images_per_id is not None:
        selection_pool_per_id = min(max(int(max_images_per_id) * 3, int(max_images_per_id)), 36)
    selection_pool_per_id = int(selection_pool_per_id) if selection_pool_per_id is not None else None
    quality_rank_selection = bool(_cfg_get(ext, "quality_rank_selection", True))

    identities, discovery_summary, profile = _discover_external_dataset(cfg, dataset_key)
    dataset_root = _external_dataset_folder(cfg, dataset_key)
    out_dir = out_root / dataset_key
    out_dir.mkdir(parents=True, exist_ok=True)

    if not identities:
        return {
            "dataset": dataset_key,
            "dataset_root": str(dataset_root),
            "discovery": discovery_summary,
            "dataset_probe": discovery_summary.get("resolve_debug"),
            "manifest": {},
            "metadata": {},
            "status": "missing_or_empty",
        }

    filtered_identities = {}
    dropped_small = 0
    for identity_id, paths in identities.items():
        if len(paths) < min_images_per_id:
            dropped_small += 1
            continue
        pool_cap = selection_pool_per_id if selection_pool_per_id is not None else max_images_per_id
        filtered_identities[identity_id] = _cap_identity_paths(paths, max_images=pool_cap, seed=seed + sum(ord(ch) for ch in identity_id) % 10007)

    detector_name = _cfg_get(profile, "detector", _cfg_get(cfg.data, "ear_detector", "passthrough"))
    align = bool(_cfg_get(profile, "align", _cfg_get(cfg.data, "align", False)))
    detector = get_detector(detector_name)

    side_cfg = _merge_side_cfg(cfg, dataset_key)
    known_side_fraction = _aggregate_known_side_fraction({dataset_key: discovery_summary})
    side_model = _load_side_model_if_available(cfg, device="cpu")
    stage_note = None
    if bool(_cfg_section(side_cfg, "enabled", False)):
        auto_disable = bool(_cfg_section(side_cfg, "auto_disable_if_low_known_side_fraction", True))
        min_known_fraction = float(_cfg_section(side_cfg, "min_known_side_fraction", 0.15))
        if auto_disable and known_side_fraction < min_known_fraction:
            if side_model is not None and bool(_cfg_get(ext, "use_side_model_for_canonicalization", True)):
                stage_note = (
                    f"known side fraction {known_side_fraction:.3f} < {min_known_fraction:.3f}; "
                    "keeping canonical flip enabled via learned side classifier, while disabling side split"
                )
                side_cfg["split_identity_by_side"] = False
                side_cfg["canonical_flip"] = True
                side_cfg["min_images_per_identity_after_split"] = 1
            else:
                stage_note = (
                    f"known side fraction {known_side_fraction:.3f} < {min_known_fraction:.3f}; "
                    "disabling side split/canonical flip for external benchmark"
                )
                side_cfg["split_identity_by_side"] = False
                side_cfg["canonical_flip"] = False
                side_cfg["min_images_per_identity_after_split"] = 1

    manifest: Dict[str, List[str]] = defaultdict(list)
    path_meta: Dict[str, Dict[str, object]] = {}
    processed_count = 0
    failed_count = 0
    dropped_unknown_side = 0
    canonical_side = None
    min_images_per_side = 1
    if bool(_cfg_section(side_cfg, "enabled", False)):
        canonical_side = str(_cfg_section(side_cfg, "canonical_target", "left")).lower() if bool(_cfg_section(side_cfg, "canonical_flip", False)) else None
        min_images_per_side = max(1, int(_cfg_section(side_cfg, "min_images_per_identity_after_split", 2)))

    side_counter: Counter[str] = Counter()
    predicted_side_count = 0
    for identity_id, img_paths in tqdm(filtered_identities.items(), desc=f"External preprocess {dataset_key}"):
        for img_path in img_paths:
            out_identity = identity_id
            side = None
            if bool(_cfg_section(side_cfg, "enabled", False)):
                out_identity, side = _split_identity_by_side(identity_id, img_path, side_cfg)
                if not out_identity:
                    dropped_unknown_side += 1
                    continue
            processed = preprocess_image(
                img_path,
                detector,
                target_size=int(_cfg_get(ext, "image_size", _cfg_get(cfg.data, "image_size", 224))),
                align=align,
                side=side,
                canonical_side=canonical_side if side in KNOWN_SIDES else None,
            )
            if processed is None:
                failed_count += 1
                continue
            if side not in KNOWN_SIDES and side_model is not None and bool(_cfg_get(ext, "use_side_model_for_canonicalization", True)):
                pred_side, pred_conf = _predict_side_from_image(
                    side_model,
                    processed,
                    image_size=int(_cfg_get(ext, "side_model_image_size", 96)),
                    mode=str(_cfg_get(ext, "side_model_prediction_mode", "tta_consensus")),
                )
                if pred_side in KNOWN_SIDES and pred_conf >= float(_cfg_get(ext, "side_model_min_confidence", 0.55)):
                    side = pred_side
                    predicted_side_count += 1
                    if canonical_side in KNOWN_SIDES and side != canonical_side:
                        processed = np.ascontiguousarray(np.fliplr(processed))
            side_counter[side or "unknown"] += 1
            quality_score, quality_metrics = _quality_score_from_image(processed)
            id_dir = out_dir / out_identity
            id_dir.mkdir(parents=True, exist_ok=True)
            out_name = id_dir / f"{img_path.stem}_proc.jpg"
            Image.fromarray(processed).save(out_name, quality=95)
            manifest[out_identity].append(str(out_name))
            path_meta[str(out_name)] = {
                "source_path": str(img_path),
                "identity": out_identity,
                "person_identity": identity_id,
                "side": side or infer_ear_side(img_path) or "unknown",
                "quality_score": float(quality_score),
                "quality_metrics": {k: float(v) for k, v in quality_metrics.items()},
            }
            processed_count += 1

    kept_manifest: Dict[str, List[str]] = {}
    dropped_small_after = 0
    dropped_after_quality_ranking = 0
    for identity_id, rel_paths in manifest.items():
        ranked_paths = _quality_sort_paths(sorted(rel_paths), path_meta) if quality_rank_selection else sorted(rel_paths)
        if max_images_per_id is not None and len(ranked_paths) > int(max_images_per_id):
            dropped_after_quality_ranking += len(ranked_paths) - int(max_images_per_id)
            ranked_paths = ranked_paths[: int(max_images_per_id)]
        if len(ranked_paths) < min_images_per_side:
            dropped_small_after += 1
            continue
        kept_manifest[identity_id] = ranked_paths

    summary = {
        "dataset": dataset_key,
        "dataset_root": str(dataset_root),
        "status": "ok" if kept_manifest else "empty_after_preprocess",
        "discovery": discovery_summary,
        "dataset_probe": discovery_summary.get("resolve_debug"),
        "preprocess": {
            "processed_images": int(processed_count),
            "failed_images": int(failed_count),
            "kept_identities": int(len(kept_manifest)),
            "dropped_small_before_preprocess": int(dropped_small),
            "dropped_unknown_side_images": int(dropped_unknown_side),
            "dropped_small_after_side_split": int(dropped_small_after),
            "dropped_after_quality_ranking": int(dropped_after_quality_ranking),
            "selection_pool_per_id": selection_pool_per_id,
            "quality_rank_selection": bool(quality_rank_selection),
            "side_counts": dict(side_counter),
            "known_side_fraction": float(known_side_fraction),
            "predicted_side_count": int(predicted_side_count),
            "side_model_used": bool(side_model is not None),
            "note": stage_note,
        },
        "manifest": kept_manifest,
        "metadata": path_meta,
    }
    return summary


def _sample_scores(arr: np.ndarray, max_count: int | None, rng: np.random.Generator) -> np.ndarray:
    if max_count is None or len(arr) <= int(max_count):
        return arr
    idx = rng.choice(len(arr), size=int(max_count), replace=False)
    return arr[idx]


def _pair_metrics_from_score_arrays(
    genuine: np.ndarray,
    impostor: np.ndarray,
    *,
    max_genuine_pairs: int | None = 20000,
    max_impostor_pairs: int | None = 20000,
    seed: int = 42,
) -> Dict[str, object]:
    genuine = np.asarray(genuine, dtype=np.float32)
    impostor = np.asarray(impostor, dtype=np.float32)
    genuine, dropped_genuine_nonfinite = _sanitize_score_array(genuine)
    impostor, dropped_impostor_nonfinite = _sanitize_score_array(impostor)
    rng = np.random.default_rng(int(seed))
    genuine = _sample_scores(genuine, max_genuine_pairs, rng)
    impostor = _sample_scores(impostor, max_impostor_pairs, rng)
    if len(genuine) == 0 or len(impostor) == 0:
        return {
            "status": "skipped",
            "reason": "need both genuine and impostor pairs",
            "eer": None,
            "auc": None,
            "tar_at_far_1": None,
            "tar_at_far_0_1": None,
            "n_genuine_pairs": int(len(genuine)),
            "n_impostor_pairs": int(len(impostor)),
            "dropped_nonfinite_genuine_pairs": int(dropped_genuine_nonfinite),
            "dropped_nonfinite_impostor_pairs": int(dropped_impostor_nonfinite),
            "roc_curve": None,
            "genuine_scores": genuine.tolist(),
            "impostor_scores": impostor.tolist(),
        }

    y_true = np.concatenate([np.ones(len(genuine), dtype=np.int64), np.zeros(len(impostor), dtype=np.int64)])
    y_score = np.concatenate([genuine, impostor]).astype(np.float64)
    eer, fpr, tpr = compute_eer(y_true, y_score)
    auc = roc_auc_binary(y_true, y_score)
    tar_far_1 = compute_tar_at_far(y_true, y_score, target_far=0.01)
    tar_far_0_1 = compute_tar_at_far(y_true, y_score, target_far=0.001)
    fnr = 1.0 - np.asarray(tpr)
    return {
        "status": "ok",
        "eer": float(eer),
        "auc": float(auc),
        "tar_at_far_1": float(tar_far_1),
        "tar_at_far_0_1": float(tar_far_0_1),
        "n_genuine_pairs": int(len(genuine)),
        "n_impostor_pairs": int(len(impostor)),
        "dropped_nonfinite_genuine_pairs": int(dropped_genuine_nonfinite),
        "dropped_nonfinite_impostor_pairs": int(dropped_impostor_nonfinite),
        "roc_curve": {"fpr": np.asarray(fpr).tolist(), "tpr": np.asarray(tpr).tolist()},
        "det_curve": {"fpr": np.asarray(fpr).tolist(), "fnr": fnr.tolist()},
        "genuine_scores": genuine.tolist(),
        "impostor_scores": impostor.tolist(),
        "genuine_mean": float(np.mean(genuine)),
        "genuine_std": float(np.std(genuine)),
        "impostor_mean": float(np.mean(impostor)),
        "impostor_std": float(np.std(impostor)),
    }


def compute_pair_metrics_sampled(
    embs: torch.Tensor,
    labels: np.ndarray,
    *,
    max_genuine_pairs: int | None = 20000,
    max_impostor_pairs: int | None = 20000,
    seed: int = 42,
) -> Dict[str, object]:
    embs_np, _ = _sanitize_embedding_array(tensor_to_numpy(embs, dtype=np.float32))
    labels_np = np.asarray(labels)
    n = len(labels_np)
    if n < 2:
        return {
            "status": "skipped",
            "reason": "need at least two images",
            "eer": None,
            "auc": None,
            "tar_at_far_1": None,
            "tar_at_far_0_1": None,
            "n_genuine_pairs": 0,
            "n_impostor_pairs": 0,
            "roc_curve": None,
            "genuine_scores": [],
            "impostor_scores": [],
        }

    sim = embs_np @ embs_np.T
    tri_i, tri_j = np.triu_indices(n, 1)
    scores = sim[tri_i, tri_j]
    same = labels_np[tri_i] == labels_np[tri_j]
    genuine = np.asarray(scores[same], dtype=np.float32)
    impostor = np.asarray(scores[~same], dtype=np.float32)
    return _pair_metrics_from_score_arrays(
        genuine,
        impostor,
        max_genuine_pairs=max_genuine_pairs,
        max_impostor_pairs=max_impostor_pairs,
        seed=seed,
    )


def compute_pair_metrics_conditioned_by_side(
    embs: torch.Tensor,
    labels: np.ndarray,
    sides: List[str],
    *,
    condition: str,
    max_genuine_pairs: int | None = 20000,
    max_impostor_pairs: int | None = 20000,
    seed: int = 42,
) -> Dict[str, object]:
    embs_np, _ = _sanitize_embedding_array(tensor_to_numpy(embs, dtype=np.float32))
    labels_np = np.asarray(labels)
    sides_np = np.asarray(sides, dtype=object)
    n = len(labels_np)
    if n < 2:
        return {"status": "skipped", "reason": "need at least two images", "condition": condition}

    tri_i, tri_j = np.triu_indices(n, 1)
    s_i = sides_np[tri_i]
    s_j = sides_np[tri_j]
    known = np.isin(s_i, list(KNOWN_SIDES)) & np.isin(s_j, list(KNOWN_SIDES))
    if condition == "same_side":
        mask = known & (s_i == s_j)
    elif condition == "cross_side":
        mask = known & (s_i != s_j)
    else:
        raise ValueError(f"Unknown condition: {condition}")
    if not np.any(mask):
        return {
            "status": "skipped",
            "reason": "no eligible known-side pairs",
            "condition": condition,
            "n_known_pairs": 0,
        }

    sim = embs_np @ embs_np.T
    scores = sim[tri_i, tri_j][mask]
    same_id = (labels_np[tri_i] == labels_np[tri_j])[mask]
    genuine = np.asarray(scores[same_id], dtype=np.float32)
    impostor = np.asarray(scores[~same_id], dtype=np.float32)
    metrics = _pair_metrics_from_score_arrays(
        genuine,
        impostor,
        max_genuine_pairs=max_genuine_pairs,
        max_impostor_pairs=max_impostor_pairs,
        seed=seed,
    )
    metrics["condition"] = condition
    metrics["n_known_pairs"] = int(mask.sum())
    return metrics


def _quality_rank_paths_for_protocol(paths: List[str], path_meta: Dict[str, Dict[str, object]] | None) -> List[str]:
    if not path_meta:
        return sorted(paths)
    return _quality_sort_paths(list(paths), path_meta)


def build_gallery_probe(
    manifest: Dict[str, List[str]],
    gallery_images_per_id: int = 1,
    probe_images_per_id: int | None = None,
    seed: int = 42,
    *,
    path_meta: Dict[str, Dict[str, object]] | None = None,
    gallery_selection: str = "random",
    probe_selection: str = "random",
):
    rng = random.Random(int(seed))
    gallery_paths: List[str] = []
    gallery_labels: List[str] = []
    probe_paths: List[str] = []
    probe_labels: List[str] = []
    kept_ids = []
    for identity_id in sorted(manifest.keys()):
        paths = list(manifest[identity_id])
        if len(paths) <= int(gallery_images_per_id):
            continue
        if str(gallery_selection) == "quality_top":
            ordered = _quality_rank_paths_for_protocol(paths, path_meta)
        else:
            ordered = list(paths)
            rng.shuffle(ordered)
        gallery = sorted(ordered[: int(gallery_images_per_id)])
        remaining = [p for p in ordered if p not in set(gallery)]
        if str(probe_selection) == "quality_next":
            probe = remaining
        elif str(probe_selection) == "quality_bottom":
            probe = list(reversed(_quality_rank_paths_for_protocol(remaining, path_meta)))
        else:
            probe = list(remaining)
            rng.shuffle(probe)
        if probe_images_per_id is not None and len(probe) > int(probe_images_per_id):
            probe = probe[: int(probe_images_per_id)]
        if not probe:
            continue
        kept_ids.append(identity_id)
        gallery_paths.extend(gallery)
        gallery_labels.extend([identity_id] * len(gallery))
        probe_paths.extend(sorted(probe))
        probe_labels.extend([identity_id] * len(probe))
    return {
        "gallery_paths": [Path(p) for p in gallery_paths],
        "gallery_labels": gallery_labels,
        "probe_paths": [Path(p) for p in probe_paths],
        "probe_labels": probe_labels,
        "num_ids": len(kept_ids),
        "gallery_selection": str(gallery_selection),
        "probe_selection": str(probe_selection),
    }


def compute_template_verification_metrics(
    manifest: Dict[str, List[str]],
    all_paths: List[Path],
    embs: torch.Tensor,
    *,
    gallery_images_per_id: int,
    probe_images_per_id: int | None,
    seed: int,
    path_meta: Dict[str, Dict[str, object]] | None,
    gallery_selection: str,
    probe_selection: str,
    max_impostor_pairs: int | None,
) -> Dict[str, object]:
    gp = build_gallery_probe(
        manifest,
        gallery_images_per_id=gallery_images_per_id,
        probe_images_per_id=probe_images_per_id,
        seed=seed,
        path_meta=path_meta,
        gallery_selection=gallery_selection,
        probe_selection=probe_selection,
    )
    path_to_index = {str(p): idx for idx, p in enumerate(all_paths)}
    if not gp["gallery_paths"] or not gp["probe_paths"]:
        return {"status": "skipped", "reason": "empty gallery or probe templates"}

    def _mean_emb(paths: List[Path]) -> torch.Tensor:
        idx = [path_to_index[str(p)] for p in paths if str(p) in path_to_index]
        if not idx:
            return torch.empty(0, embs.shape[1])
        pooled = embs[idx].mean(dim=0, keepdim=True)
        pooled, _ = _sanitize_embedding_tensor(pooled)
        return pooled

    gallery_by_id: Dict[str, List[Path]] = defaultdict(list)
    for p, lab in zip(gp["gallery_paths"], gp["gallery_labels"]):
        gallery_by_id[str(lab)].append(p)
    probe_by_id: Dict[str, List[Path]] = defaultdict(list)
    for p, lab in zip(gp["probe_paths"], gp["probe_labels"]):
        probe_by_id[str(lab)].append(p)

    common_ids = [iid for iid in sorted(gallery_by_id.keys()) if iid in probe_by_id]
    if len(common_ids) < 2:
        return {"status": "skipped", "reason": "need at least two template identities"}
    gallery_templates = []
    probe_templates = []
    valid_ids = []
    for iid in common_ids:
        g = _mean_emb(gallery_by_id[iid])
        p = _mean_emb(probe_by_id[iid])
        if g.numel() == 0 or p.numel() == 0:
            continue
        gallery_templates.append(g.squeeze(0))
        probe_templates.append(p.squeeze(0))
        valid_ids.append(iid)
    if len(valid_ids) < 2:
        return {"status": "skipped", "reason": "insufficient valid templates"}

    gallery_t = torch.stack(gallery_templates, dim=0)
    probe_t = torch.stack(probe_templates, dim=0)
    sim = gallery_t @ probe_t.T
    genuine = torch.diag(sim).detach().cpu().numpy().astype(np.float32)
    tri_i, tri_j = np.where(~np.eye(len(valid_ids), dtype=bool))
    impostor = sim.detach().cpu().numpy()[tri_i, tri_j].astype(np.float32)
    metrics = _pair_metrics_from_score_arrays(
        genuine,
        impostor,
        max_genuine_pairs=None,
        max_impostor_pairs=max_impostor_pairs,
        seed=seed,
    )
    metrics.update({
        "protocol": "template_gallery_probe",
        "num_template_ids": int(len(valid_ids)),
        "gallery_selection": str(gallery_selection),
        "probe_selection": str(probe_selection),
    })
    return metrics


def compute_identification_metrics(gallery_embs: torch.Tensor, gallery_labels: List[str], probe_embs: torch.Tensor, probe_labels: List[str]) -> Dict[str, object]:
    gallery_embs, _ = _sanitize_embedding_tensor(gallery_embs)
    probe_embs, _ = _sanitize_embedding_tensor(probe_embs)
    if gallery_embs.numel() == 0 or probe_embs.numel() == 0 or not gallery_labels or not probe_labels:
        return {
            "status": "skipped",
            "reason": "empty gallery or probe",
            "rank1": None,
            "rank5": None,
            "rank10": None,
            "cmc": [],
            "num_gallery": int(gallery_embs.shape[0] if gallery_embs.ndim == 2 else 0),
            "num_probe": int(probe_embs.shape[0] if probe_embs.ndim == 2 else 0),
            "num_ids": 0,
        }

    label_to_embs: Dict[str, List[torch.Tensor]] = defaultdict(list)
    for emb, label in zip(gallery_embs, gallery_labels):
        label_to_embs[str(label)].append(emb)

    id_labels = sorted(label_to_embs.keys())
    centroids = []
    for label in id_labels:
        stacked = torch.stack(label_to_embs[label], dim=0)
        cent, _ = _sanitize_embedding_tensor(stacked.mean(dim=0, keepdim=True))
        cent = cent.squeeze(0)
        centroids.append(cent)
    gallery_centroids = torch.stack(centroids, dim=0)

    sim = probe_embs @ gallery_centroids.T
    order = torch.argsort(sim, dim=1, descending=True)
    id_to_index = {label: idx for idx, label in enumerate(id_labels)}
    target_indices = torch.tensor([id_to_index[str(lbl)] for lbl in probe_labels], dtype=torch.long)

    ranks = []
    for row, target_idx in zip(order, target_indices):
        match_rank = int((row == target_idx).nonzero(as_tuple=False)[0].item()) + 1
        ranks.append(match_rank)
    ranks_np = np.asarray(ranks, dtype=np.int64)
    max_rank = min(max(1, len(id_labels)), 20)
    cmc = [float(np.mean(ranks_np <= k)) for k in range(1, max_rank + 1)]
    return {
        "status": "ok",
        "rank1": float(np.mean(ranks_np <= 1)),
        "rank5": float(np.mean(ranks_np <= min(5, max_rank))),
        "rank10": float(np.mean(ranks_np <= min(10, max_rank))),
        "cmc": cmc,
        "num_gallery": int(len(gallery_labels)),
        "num_probe": int(len(probe_labels)),
        "num_ids": int(len(id_labels)),
    }


def _prepare_eval_views_extended(
    image: np.ndarray,
    image_size: int,
    center_crop_fraction: float | None,
    use_horizontal_flip_tta: bool,
) -> torch.Tensor:
    views = [_prepare_eval_views(image, image_size, center_crop_fraction)]
    if use_horizontal_flip_tta:
        flipped = np.ascontiguousarray(np.fliplr(image))
        views.append(_prepare_eval_views(flipped, image_size, center_crop_fraction))
    return torch.cat(views, dim=0)


def _load_embeddings_for_paths(
    paths: List[Path],
    encoder,
    cfg,
    ext_cfg,
    device: str,
    *,
    use_horizontal_flip_tta: bool = False,
) -> torch.Tensor:
    center_crop_fraction = _cfg_get(ext_cfg, "center_crop_tta_fraction", 0.92) if bool(_cfg_get(ext_cfg, "use_center_crop_tta", True)) else None
    image_size = int(_cfg_get(ext_cfg, "image_size", _cfg_get(cfg.data, "image_size", 224)))
    batch_size = max(1, int(_cfg_get(ext_cfg, "embedding_batch_size", 8)))
    use_amp = bool(_cfg_get(ext_cfg, "use_amp", True)) and str(device).startswith("cuda")
    cpu_fallback_on_oom = bool(_cfg_get(ext_cfg, "cpu_fallback_on_oom", True))
    clear_cache_every = max(1, int(_cfg_get(ext_cfg, "clear_cache_every_n_batches", 16)))

    def _encode_on_device(active_device: str) -> torch.Tensor:
        encoder.to(active_device).eval()
        all_embs: List[torch.Tensor] = []
        with torch.inference_mode():
            for batch_idx, start in enumerate(range(0, len(paths), batch_size)):
                chunk = paths[start:start + batch_size]
                batch_views: List[torch.Tensor] = []
                view_counts: List[int] = []
                for path in chunk:
                    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
                    views = _prepare_eval_views_extended(image, image_size, center_crop_fraction, use_horizontal_flip_tta)
                    batch_views.append(views)
                    view_counts.append(int(views.shape[0]))
                views_tensor = torch.cat(batch_views, dim=0).to(active_device, non_blocking=True)
                amp_enabled = use_amp and str(active_device).startswith("cuda")
                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    batch_embs = encoder(views_tensor)
                batch_embs, batch_stats = _sanitize_embedding_tensor(batch_embs)
                split_embs = torch.split(batch_embs, view_counts, dim=0)
                for emb_group in split_embs:
                    pooled, pooled_stats = _sanitize_embedding_tensor(emb_group.mean(dim=0, keepdim=True))
                    if batch_stats["nonfinite_rows"] or batch_stats["zero_norm_rows"] or pooled_stats["nonfinite_rows"] or pooled_stats["zero_norm_rows"]:
                        logger.warning(
                            "Sanitized benchmark embeddings on %s: batch_nonfinite=%d batch_zero=%d pooled_nonfinite=%d pooled_zero=%d",
                            active_device,
                            batch_stats["nonfinite_rows"],
                            batch_stats["zero_norm_rows"],
                            pooled_stats["nonfinite_rows"],
                            pooled_stats["zero_norm_rows"],
                        )
                    all_embs.append(pooled.detach().cpu())
                del views_tensor, batch_embs, split_embs, batch_views
                if str(active_device).startswith("cuda") and ((batch_idx + 1) % clear_cache_every == 0):
                    torch.cuda.empty_cache()
        emb_dim = int(getattr(encoder, "embedding_dim", 512))
        return torch.cat(all_embs, dim=0) if all_embs else torch.empty(0, emb_dim)

    try:
        return _encode_on_device(device)
    except torch.cuda.OutOfMemoryError:
        if not str(device).startswith("cuda"):
            raise
        logger.warning(
            "CUDA OOM while extracting benchmark embeddings for %d images on %s. "
            "Retrying on CPU; consider lowering external_benchmark.embedding_batch_size.",
            len(paths),
            device,
        )
        torch.cuda.empty_cache()
        if not cpu_fallback_on_oom:
            raise
        return _encode_on_device("cpu")


def _side_conditioned_metrics(
    embs: torch.Tensor,
    all_labels: List[str],
    all_paths: List[Path],
    path_meta: Dict[str, Dict[str, object]] | None,
    ext_cfg,
) -> Dict[str, object]:
    if not path_meta:
        return {"same_side": {"status": "skipped", "reason": "no metadata"}, "cross_side": {"status": "skipped", "reason": "no metadata"}}
    sides = [str(path_meta.get(str(p), {}).get("side", infer_ear_side(p) or "unknown")) for p in all_paths]
    seed = int(_cfg_get(ext_cfg, "seed", 42))
    max_genuine_pairs = _cfg_get(ext_cfg, "max_genuine_pairs", 20000)
    max_impostor_pairs = _cfg_get(ext_cfg, "max_impostor_pairs", 20000)
    return {
        "same_side": compute_pair_metrics_conditioned_by_side(
            embs,
            np.asarray(all_labels),
            sides,
            condition="same_side",
            max_genuine_pairs=max_genuine_pairs,
            max_impostor_pairs=max_impostor_pairs,
            seed=seed,
        ),
        "cross_side": compute_pair_metrics_conditioned_by_side(
            embs,
            np.asarray(all_labels),
            sides,
            condition="cross_side",
            max_genuine_pairs=max_genuine_pairs,
            max_impostor_pairs=max_impostor_pairs,
            seed=seed,
        ),
    }


def evaluate_manifest_from_embeddings(
    dataset_key: str,
    model_label: str,
    ckpt_path: str,
    manifest: Dict[str, List[str]],
    all_paths: List[Path],
    all_labels: List[str],
    embs: torch.Tensor,
    *,
    embeddings_file: str | None = None,
    gallery_images_per_id: int = 1,
    probe_images_per_id: int | None = None,
    seed: int = 42,
    path_meta: Dict[str, Dict[str, object]] | None = None,
    ext_cfg=None,
    protocol: Dict[str, object] | None = None,
) -> Dict[str, object]:
    gallery_selection = str(_cfg_get(ext_cfg, "gallery_selection", "random"))
    probe_selection = str(_cfg_get(ext_cfg, "probe_selection", "random"))
    verification = compute_pair_metrics_sampled(
        embs,
        np.asarray(all_labels),
        max_genuine_pairs=_cfg_get(ext_cfg, "max_genuine_pairs", 20000),
        max_impostor_pairs=_cfg_get(ext_cfg, "max_impostor_pairs", 20000),
        seed=seed,
    )
    verification["side_conditioned"] = _side_conditioned_metrics(embs, all_labels, all_paths, path_meta, ext_cfg)

    gp = build_gallery_probe(
        manifest,
        gallery_images_per_id=gallery_images_per_id,
        probe_images_per_id=probe_images_per_id,
        seed=seed,
        path_meta=path_meta,
        gallery_selection=gallery_selection,
        probe_selection=probe_selection,
    )
    path_to_index = {str(p): idx for idx, p in enumerate(all_paths)}
    gallery_idx = [path_to_index[str(p)] for p in gp["gallery_paths"] if str(p) in path_to_index]
    probe_idx = [path_to_index[str(p)] for p in gp["probe_paths"] if str(p) in path_to_index]
    gallery_embs = embs[gallery_idx] if gallery_idx else torch.empty(0, embs.shape[1])
    probe_embs = embs[probe_idx] if probe_idx else torch.empty(0, embs.shape[1])
    identification = compute_identification_metrics(gallery_embs, gp["gallery_labels"], probe_embs, gp["probe_labels"])

    verification_template = compute_template_verification_metrics(
        manifest,
        all_paths,
        embs,
        gallery_images_per_id=gallery_images_per_id,
        probe_images_per_id=probe_images_per_id,
        seed=seed,
        path_meta=path_meta,
        gallery_selection=gallery_selection,
        probe_selection=probe_selection,
        max_impostor_pairs=_cfg_get(ext_cfg, "max_impostor_pairs", 20000),
    ) if bool(_cfg_get(ext_cfg, "template_verification_enabled", True)) else {"status": "skipped", "reason": "disabled"}

    protocol_payload = dict(protocol or {})
    protocol_payload.update({
        "protocol_preset": str(_cfg_get(ext_cfg, "protocol_preset", "custom") or "custom"),
        "gallery_selection": gallery_selection,
        "probe_selection": probe_selection,
        "gallery_images_per_id": int(gallery_images_per_id),
        "probe_images_per_id": None if probe_images_per_id is None else int(probe_images_per_id),
        "template_verification_enabled": bool(_cfg_get(ext_cfg, "template_verification_enabled", True)),
    })

    return {
        "status": "ok",
        "dataset": dataset_key,
        "model": model_label,
        "checkpoint": str(ckpt_path),
        "num_ids": int(len(manifest)),
        "num_images": int(sum(len(v) for v in manifest.values())),
        "embeddings_file": embeddings_file,
        "protocol": protocol_payload,
        "verification": verification,
        "verification_template": verification_template,
        "identification": identification,
    }


def evaluate_manifest_with_model(
    cfg,
    dataset_key: str,
    manifest: Dict[str, List[str]],
    ckpt_path: str,
    model_label: str,
    embeddings_dir: Path | None = None,
    *,
    path_meta: Dict[str, Dict[str, object]] | None = None,
    use_horizontal_flip_tta: bool = False,
) -> Dict[str, object]:
    ext = getattr(cfg, "external_benchmark", {})
    requested_device = str(_cfg_get(ext, "device", _cfg_get(cfg.experiment, "device", "cuda")))
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    else:
        device = requested_device
    encoder = load_encoder(
        ckpt_path,
        cfg=None,
        device=device,
        backbone=_cfg_get(cfg.evaluation, "backbone", _cfg_get(cfg.encoder, "backbone", "resnet50")),
        embedding_dim=int(_cfg_get(cfg.evaluation, "embedding_dim", _cfg_get(cfg.encoder, "embedding_dim", 512))),
    )

    all_paths: List[Path] = []
    all_labels: List[str] = []
    for identity_id in sorted(manifest.keys()):
        paths = [Path(p) for p in manifest[identity_id]]
        all_paths.extend(paths)
        all_labels.extend([identity_id] * len(paths))
    if not all_paths:
        return {"status": "skipped", "reason": "empty manifest", "dataset": dataset_key, "model": model_label}

    embs = _load_embeddings_for_paths(
        all_paths,
        encoder,
        cfg,
        ext,
        device,
        use_horizontal_flip_tta=use_horizontal_flip_tta,
    )
    embs, emb_stats = _sanitize_embedding_tensor(embs)
    embeddings_file = None
    if embeddings_dir is not None:
        embeddings_dir.mkdir(parents=True, exist_ok=True)
        emb_path = embeddings_dir / f"{dataset_key}__{model_label}.npz"
        np.savez_compressed(
            emb_path,
            embeddings=tensor_to_numpy(embs, dtype=np.float32),
            labels=np.asarray(all_labels, dtype=object),
            paths=np.asarray([str(p) for p in all_paths], dtype=object),
        )
        embeddings_file = str(emb_path.resolve())

    gallery_images_per_id = int(_cfg_get(ext, "gallery_images_per_id", 1))
    probe_images_per_id = _cfg_get(ext, "probe_images_per_id", None)
    if isinstance(_cfg_get(ext, "gallery_images_per_id_by_dataset", None), dict):
        gallery_images_per_id = int(_cfg_get(_cfg_get(ext, "gallery_images_per_id_by_dataset", {}), dataset_key, gallery_images_per_id))
    if isinstance(_cfg_get(ext, "probe_images_per_id_by_dataset", None), dict):
        probe_images_per_id = _cfg_get(_cfg_get(ext, "probe_images_per_id_by_dataset", {}), dataset_key, probe_images_per_id)

    return evaluate_manifest_from_embeddings(
        dataset_key,
        model_label,
        ckpt_path,
        manifest,
        all_paths,
        all_labels,
        embs,
        embeddings_file=embeddings_file,
        gallery_images_per_id=gallery_images_per_id,
        probe_images_per_id=probe_images_per_id,
        seed=int(_cfg_get(ext, "seed", 42)),
        path_meta=path_meta,
        ext_cfg=ext,
        protocol={
            "horizontal_flip_tta": bool(use_horizontal_flip_tta),
            "embedding_sanitization": emb_stats,
        },
    )


def _load_npz_embeddings(path: Path) -> Dict[str, object]:
    data = np.load(path, allow_pickle=True)
    return {
        "embeddings": np.asarray(data["embeddings"], dtype=np.float32),
        "labels": [str(x) for x in data["labels"].tolist()],
        "paths": [str(x) for x in data["paths"].tolist()],
    }


def fuse_embedding_tensors(tensors: List[torch.Tensor], weights: Optional[List[float]] = None, mode: str = "concat") -> torch.Tensor:
    if not tensors:
        raise ValueError("No tensors provided for fusion")
    if weights is None:
        weights = [1.0] * len(tensors)
    if len(weights) != len(tensors):
        raise ValueError("weights length must match tensors length")
    normed = [_sanitize_embedding_tensor(t, renormalize=True)[0] for t in tensors]
    if mode == "mean":
        fused = sum(float(w) * t for w, t in zip(weights, normed))
    elif mode == "concat":
        fused = torch.cat([float(w) * t for w, t in zip(weights, normed)], dim=1)
    else:
        raise ValueError(f"Unknown fusion mode: {mode}")
    fused, _ = _sanitize_embedding_tensor(fused, renormalize=True)
    return fused


def evaluate_fusion_from_saved_embeddings(
    cfg,
    dataset_key: str,
    manifest: Dict[str, List[str]],
    embeddings_dir: Path,
    model_labels: List[str],
    fusion_label: str,
    *,
    path_meta: Dict[str, Dict[str, object]] | None = None,
) -> Dict[str, object] | None:
    ext = getattr(cfg, "external_benchmark", {})
    npz_payloads = []
    for model_label in model_labels:
        npz_path = embeddings_dir / f"{dataset_key}__{model_label}.npz"
        if not npz_path.exists():
            return None
        npz_payloads.append(_load_npz_embeddings(npz_path))

    base_paths = npz_payloads[0]["paths"]
    base_labels = npz_payloads[0]["labels"]
    path_to_idx_by_model = [{p: i for i, p in enumerate(payload["paths"])} for payload in npz_payloads]
    common_paths = [p for p in base_paths if all(p in mapping for mapping in path_to_idx_by_model)]
    if not common_paths:
        return None
    common_labels = []
    fused_inputs = []
    for payload, mapping in zip(npz_payloads, path_to_idx_by_model):
        idxs = [mapping[p] for p in common_paths]
        fused_inputs.append(torch.as_tensor(payload["embeddings"][idxs], dtype=torch.float32))
    label_map = {p: base_labels[path_to_idx_by_model[0][p]] for p in common_paths}
    common_labels = [label_map[p] for p in common_paths]

    weights_cfg = _cfg_get(ext, "fusion_weights", {}) or {}
    weights = [float(weights_cfg.get(label, 1.0)) for label in model_labels]
    fusion_mode = str(_cfg_get(ext, "fusion_mode", "concat"))
    fused_embs = fuse_embedding_tensors(fused_inputs, weights=weights, mode=fusion_mode)

    emb_path = embeddings_dir / f"{dataset_key}__{fusion_label}.npz"
    np.savez_compressed(
        emb_path,
        embeddings=tensor_to_numpy(fused_embs, dtype=np.float32),
        labels=np.asarray(common_labels, dtype=object),
        paths=np.asarray(common_paths, dtype=object),
    )

    all_paths = [Path(p) for p in common_paths]
    # Rebuild manifest against common paths only.
    common_set = set(common_paths)
    common_manifest = {
        identity_id: [p for p in paths if str(p) in common_set]
        for identity_id, paths in manifest.items()
    }
    common_manifest = {k: v for k, v in common_manifest.items() if v}

    return evaluate_manifest_from_embeddings(
        dataset_key,
        fusion_label,
        "+".join(model_labels),
        common_manifest,
        all_paths,
        common_labels,
        fused_embs,
        embeddings_file=str(emb_path.resolve()),
        gallery_images_per_id=int(_cfg_get(ext, "gallery_images_per_id", 1)),
        probe_images_per_id=_cfg_get(ext, "probe_images_per_id", None),
        seed=int(_cfg_get(ext, "seed", 42)),
        path_meta=path_meta,
        ext_cfg=ext,
        protocol={
            "fusion": {
                "enabled": True,
                "fusion_mode": fusion_mode,
                "source_models": model_labels,
                "weights": weights,
            }
        },
    )


def _plot_curve_overlay(items: List[Tuple[str, List[float], List[float]]], out_path: Path, title: str, xlabel: str, ylabel: str, diagonal: bool = True) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    valid = [(label, x, y) for label, x, y in items if x is not None and y is not None and len(x) and len(y)]
    if not valid:
        return
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for label, x, y in valid:
        ax.plot(x, y, linewidth=2, label=label)
    if diagonal:
        ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _plot_hist_overlay(score_map: Dict[str, Iterable[float]], out_path: Path, title: str, xlabel: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    valid = {k: np.asarray(list(v), dtype=np.float32) for k, v in score_map.items() if v is not None and len(v)}
    if not valid:
        return
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    bins = np.linspace(-0.2, 1.0, 60)
    for label, scores in valid.items():
        ax.hist(scores, bins=bins, histtype="step", linewidth=2, density=True, label=label)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _plot_bar_metric(rows: List[Dict[str, object]], metric_path: Tuple[str, ...], out_path: Path, title: str, ylabel: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    models = sorted({str(row["model"]) for row in rows})
    datasets = sorted({str(row["dataset"]) for row in rows})
    if not models or not datasets:
        return
    values = np.full((len(models), len(datasets)), np.nan, dtype=np.float32)
    for i, model in enumerate(models):
        for j, dataset in enumerate(datasets):
            row = next((r for r in rows if str(r["model"]) == model and str(r["dataset"]) == dataset), None)
            val = row
            for key in metric_path:
                val = None if val is None else val.get(key)
            if val is not None:
                values[i, j] = float(val)
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    x = np.arange(len(datasets))
    width = 0.8 / max(1, len(models))
    for i, model in enumerate(models):
        ax.bar(x + (i - (len(models) - 1) / 2) * width, values[i], width=width, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=0)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _plot_cmc_overlay(items: List[Tuple[str, List[float]]], out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    valid = [(label, cmc) for label, cmc in items if cmc]
    if not valid:
        return
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for label, cmc in valid:
        xs = np.arange(1, len(cmc) + 1)
        ax.plot(xs, cmc, linewidth=2, label=label)
    ax.set_title(title)
    ax.set_xlabel("Rank")
    ax.set_ylabel("Identification rate")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _render_plots(rows: List[Dict[str, object]], plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    models = sorted({str(r["model"]) for r in rows if r.get("status") == "ok"})
    datasets = sorted({str(r["dataset"]) for r in rows if r.get("status") == "ok"})

    for model in models:
        model_rows = [r for r in rows if str(r["model"]) == model and r.get("status") == "ok"]
        _plot_curve_overlay(
            [
                (
                    f"{r['dataset']} (EER={r.get('verification', {}).get('eer', float('nan')):.3f})",
                    r.get("verification", {}).get("roc_curve", {}).get("fpr", []),
                    r.get("verification", {}).get("roc_curve", {}).get("tpr", []),
                )
                for r in model_rows if r.get("verification", {}).get("roc_curve")
            ],
            plots_dir / f"{model}_roc_all_datasets.png",
            title=f"Verification ROC across datasets — {model}",
            xlabel="False positive rate",
            ylabel="True positive rate",
        )
        _plot_cmc_overlay(
            [
                (
                    f"{r['dataset']} (Rank-1={r.get('identification', {}).get('rank1', float('nan')):.3f})",
                    r.get("identification", {}).get("cmc", []),
                )
                for r in model_rows if r.get("identification", {}).get("cmc")
            ],
            plots_dir / f"{model}_cmc_all_datasets.png",
            title=f"Identification CMC across datasets — {model}",
        )
        _plot_hist_overlay(
            {f"{r['dataset']} genuine": r.get("verification", {}).get("genuine_scores", []) for r in model_rows},
            plots_dir / f"{model}_genuine_score_density_all_datasets.png",
            title=f"Genuine score density across datasets — {model}",
            xlabel="Cosine similarity",
        )
        _plot_hist_overlay(
            {f"{r['dataset']} impostor": r.get("verification", {}).get("impostor_scores", []) for r in model_rows},
            plots_dir / f"{model}_impostor_score_density_all_datasets.png",
            title=f"Impostor score density across datasets — {model}",
            xlabel="Cosine similarity",
        )

    for dataset in datasets:
        ds_rows = [r for r in rows if str(r["dataset"]) == dataset and r.get("status") == "ok"]
        _plot_curve_overlay(
            [
                (
                    f"{r['model']} (EER={r.get('verification', {}).get('eer', float('nan')):.3f})",
                    r.get("verification", {}).get("roc_curve", {}).get("fpr", []),
                    r.get("verification", {}).get("roc_curve", {}).get("tpr", []),
                )
                for r in ds_rows if r.get("verification", {}).get("roc_curve")
            ],
            plots_dir / f"{dataset}_model_roc_comparison.png",
            title=f"Model comparison ROC — {dataset}",
            xlabel="False positive rate",
            ylabel="True positive rate",
        )
        _plot_cmc_overlay(
            [
                (
                    f"{r['model']} (Rank-1={r.get('identification', {}).get('rank1', float('nan')):.3f})",
                    r.get("identification", {}).get("cmc", []),
                )
                for r in ds_rows
            ],
            plots_dir / f"{dataset}_model_cmc_comparison.png",
            title=f"Model comparison CMC — {dataset}",
        )

        side_rows = [
            r for r in ds_rows
            if r.get("verification", {}).get("side_conditioned", {}).get("same_side", {}).get("status") == "ok"
            and r.get("verification", {}).get("side_conditioned", {}).get("cross_side", {}).get("status") == "ok"
        ]
        for row in side_rows:
            side_metrics = row.get("verification", {}).get("side_conditioned", {})
            _plot_curve_overlay(
                [
                    (
                        f"same-side (EER={side_metrics['same_side'].get('eer', float('nan')):.3f})",
                        side_metrics["same_side"].get("roc_curve", {}).get("fpr", []),
                        side_metrics["same_side"].get("roc_curve", {}).get("tpr", []),
                    ),
                    (
                        f"cross-side (EER={side_metrics['cross_side'].get('eer', float('nan')):.3f})",
                        side_metrics["cross_side"].get("roc_curve", {}).get("fpr", []),
                        side_metrics["cross_side"].get("roc_curve", {}).get("tpr", []),
                    ),
                ],
                plots_dir / f"{dataset}_{row['model']}_same_vs_cross_side_roc.png",
                title=f"Same-side vs cross-side ROC — {dataset} / {row['model']}",
                xlabel="False positive rate",
                ylabel="True positive rate",
            )

    _plot_bar_metric(rows, ("verification", "eer"), plots_dir / "summary_eer_bar.png", "Verification EER by dataset", "EER")
    _plot_bar_metric(rows, ("identification", "rank1"), plots_dir / "summary_rank1_bar.png", "Identification Rank-1 by dataset", "Rank-1")
    _plot_bar_metric(rows, ("verification", "tar_at_far_0_1"), plots_dir / "summary_tar_far_0_1_bar.png", "TAR @ FAR=0.1% by dataset", "TAR")


def _latest_existing(paths: Iterable[Path]) -> Optional[Path]:
    existing = []
    seen = set()
    for path in paths:
        try:
            p = Path(path)
        except TypeError:
            continue
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        if p.exists() and p.is_file():
            existing.append(p)
    if not existing:
        return None
    existing.sort(key=lambda p: (p.stat().st_mtime, str(p)), reverse=True)
    return existing[0]



def _iter_output_checkpoint_candidates(filename: str, dirs) -> List[Path]:
    candidates: List[Path] = []
    roots: List[Path] = []
    repo_outputs = repo_root() / "outputs"
    for root in [dirs.checkpoints, dirs.root / "checkpoints", dirs.root, repo_outputs]:
        try:
            root = Path(root)
        except TypeError:
            continue
        if root.exists() and root.is_dir() and root not in roots:
            roots.append(root)
    for root in roots:
        direct = root / filename
        if direct.exists() and direct.is_file():
            candidates.append(direct)
        if root.name == "checkpoints":
            continue
        try:
            candidates.extend(sorted(root.glob(f"**/checkpoints/{filename}")))
            candidates.extend(sorted(root.glob(f"**/{filename}")))
        except Exception:
            continue
    return candidates



def _models_from_existing_reports() -> Dict[str, str]:
    outputs_root = repo_root() / "outputs"
    if not outputs_root.exists():
        return {}
    report_paths = sorted(
        outputs_root.glob("**/external_benchmark/results/benchmark_report.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for report_path in report_paths:
        try:
            with open(report_path) as f:
                data = json.load(f)
            models = data.get("models", {}) or {}
            resolved = {}
            stage2 = models.get("identification_stage2")
            stage7 = models.get("verification_stage7")
            if stage2 and Path(stage2).exists():
                resolved["identification_stage2"] = str(Path(stage2))
            if stage7 and Path(stage7).exists():
                resolved["verification_stage7"] = str(Path(stage7))
            if resolved:
                return resolved
        except Exception:  # pragma: no cover - advisory only
            continue
    return {}



def _resolve_models(cfg, dirs) -> Dict[str, str]:
    ext = getattr(cfg, "external_benchmark", {})
    models_cfg = _cfg_get(ext, "models", {}) or {}
    resolved: Dict[str, str] = {}

    def _add_if_exists(alias: str, candidate: str | Path | None):
        if not candidate:
            return False
        path = Path(resolve_path(candidate)) if not isinstance(candidate, Path) else candidate
        if path.exists() and path.is_file():
            resolved[alias] = str(path)
            return True
        return False

    # 1) explicit config overrides
    for alias, value in dict(models_cfg).items():
        if str(value).lower() == "auto":
            continue
        _add_if_exists(alias, value)

    # 2) environment overrides
    env_map = {
        "identification_stage2": ["EARSYNTH_STAGE2_CKPT", "EARSYNTH_IDENTIFICATION_CKPT"],
        "verification_stage7": ["EARSYNTH_STAGE7_CKPT", "EARSYNTH_VERIFICATION_CKPT"],
    }
    for alias, keys in env_map.items():
        if alias in resolved:
            continue
        for key in keys:
            value = os.environ.get(key)
            if _add_if_exists(alias, value):
                break

    # 3) canonical local checkpoint names
    stage2_names = ["earid_encoder.pth", "identification_stage2.pth", "encoder_stage2.pth"]
    stage7_names = ["verification_model.pth", "verification_stage7.pth", "verifier_stage7.pth"]
    if "identification_stage2" not in resolved:
        stage2 = _latest_existing([dirs.checkpoints / name for name in stage2_names])
        if stage2 is not None:
            resolved["identification_stage2"] = str(stage2)
    if "verification_stage7" not in resolved:
        verification = _latest_existing([dirs.checkpoints / name for name in stage7_names])
        if verification is not None:
            resolved["verification_stage7"] = str(verification)

    # 4) evaluation report fallback
    eval_results_path = dirs.verification / "evaluation_results.json"
    if eval_results_path.exists():
        try:
            with open(eval_results_path) as f:
                data = json.load(f)
            ckpt = data.get("used_encoder_checkpoint")
            src = data.get("primary_real_holdout_source", "primary")
            if ckpt and Path(ckpt).exists() and ckpt not in resolved.values():
                resolved[f"primary_{src}"] = str(ckpt)
            if "identification_stage2" not in resolved:
                baseline_ckpt = data.get("baseline_stage2_real_holdout", {}).get("used_encoder_checkpoint")
                if baseline_ckpt and Path(baseline_ckpt).exists():
                    resolved["identification_stage2"] = str(Path(baseline_ckpt))
        except Exception:  # pragma: no cover - advisory only
            pass

    # 5) previous benchmark report fallback
    report_models = _models_from_existing_reports()
    for alias, path_str in report_models.items():
        if alias not in resolved and Path(path_str).exists():
            resolved[alias] = path_str

    # 6) recursive search inside outputs/ for common names
    if "identification_stage2" not in resolved:
        stage2 = _latest_existing(_iter_output_checkpoint_candidates("earid_encoder.pth", dirs))
        if stage2 is None:
            stage2 = _latest_existing(_iter_output_checkpoint_candidates("identification_stage2.pth", dirs))
        if stage2 is not None:
            resolved["identification_stage2"] = str(stage2)
    if "verification_stage7" not in resolved:
        verification = _latest_existing(_iter_output_checkpoint_candidates("verification_model.pth", dirs))
        if verification is None:
            verification = _latest_existing(_iter_output_checkpoint_candidates("verification_stage7.pth", dirs))
        if verification is None:
            verification = _latest_existing(_iter_output_checkpoint_candidates("verifier_stage7.pth", dirs))
        if verification is not None:
            resolved["verification_stage7"] = str(verification)

    if resolved:
        logger.info("Resolved external benchmark models: %s", resolved)
    else:
        logger.warning(
            "Could not resolve benchmark checkpoints. Checked output root=%s checkpoints=%s repo_outputs=%s",
            dirs.root,
            dirs.checkpoints,
            repo_root() / "outputs",
        )
    return resolved


def _save_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def _save_summary_csv(rows: List[Dict[str, object]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "protocol_preset", "model", "dataset", "num_ids", "num_images",
                "verification_eer", "verification_auc", "tar_at_far_1", "tar_at_far_0_1",
                "template_verification_eer", "template_verification_auc", "template_tar_at_far_1", "template_tar_at_far_0_1",
                "rank1", "rank5", "rank10", "num_gallery", "num_probe",
                "horizontal_flip_tta", "flip_match_mode", "gallery_selection", "probe_selection", "gallery_images_per_id", "probe_images_per_id", "fusion_enabled",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "protocol_preset": row.get("protocol", {}).get("protocol_preset", "custom"),
                "model": row["model"],
                "dataset": row["dataset"],
                "num_ids": row.get("num_ids"),
                "num_images": row.get("num_images"),
                "verification_eer": row.get("verification", {}).get("eer"),
                "verification_auc": row.get("verification", {}).get("auc"),
                "tar_at_far_1": row.get("verification", {}).get("tar_at_far_1"),
                "tar_at_far_0_1": row.get("verification", {}).get("tar_at_far_0_1"),
                "template_verification_eer": row.get("verification_template", {}).get("eer"),
                "template_verification_auc": row.get("verification_template", {}).get("auc"),
                "template_tar_at_far_1": row.get("verification_template", {}).get("tar_at_far_1"),
                "template_tar_at_far_0_1": row.get("verification_template", {}).get("tar_at_far_0_1"),
                "rank1": row.get("identification", {}).get("rank1"),
                "rank5": row.get("identification", {}).get("rank5"),
                "rank10": row.get("identification", {}).get("rank10"),
                "num_gallery": row.get("identification", {}).get("num_gallery"),
                "num_probe": row.get("identification", {}).get("num_probe"),
                "horizontal_flip_tta": row.get("protocol", {}).get("horizontal_flip_tta"),
                "flip_match_mode": row.get("protocol", {}).get("flip_match_mode"),
                "gallery_selection": row.get("protocol", {}).get("gallery_selection"),
                "probe_selection": row.get("protocol", {}).get("probe_selection"),
                "gallery_images_per_id": row.get("protocol", {}).get("gallery_images_per_id"),
                "probe_images_per_id": row.get("protocol", {}).get("probe_images_per_id"),
                "fusion_enabled": bool(row.get("protocol", {}).get("fusion")),
            })


def _quality_gate_config(ext_cfg) -> Dict[str, object]:
    qcfg = dict(_cfg_get(ext_cfg, "quality_gate", {}) or {})
    qcfg.setdefault("enabled", True)
    qcfg.setdefault("datasets", ["UERC"])
    qcfg.setdefault("top_fraction", 0.5)
    qcfg.setdefault("min_images_per_id", 2)
    qcfg.setdefault("max_images_per_id", None)
    return qcfg


def _build_protocol_audit(
    dataset_summaries: Dict[str, Dict[str, object]],
    rows: List[Dict[str, object]],
    quality_rows: List[Dict[str, object]],
) -> Dict[str, object]:
    audit: Dict[str, object] = {"datasets": {}, "recommendations": []}
    for dataset_key, summary in dataset_summaries.items():
        preprocess = summary.get("preprocess", {})
        ds_rows = [r for r in rows if r.get("dataset") == dataset_key and r.get("status") == "ok"]
        q_rows = [r for r in quality_rows if r.get("dataset") == f"{dataset_key}_qgate" and r.get("status") == "ok"]
        best_single_eer = None
        best_model = None
        for row in ds_rows:
            eer = row.get("verification", {}).get("eer")
            if eer is not None and (best_single_eer is None or eer < best_single_eer):
                best_single_eer = float(eer)
                best_model = str(row.get("model"))
        warnings = []
        notes = []
        known_side_fraction = float(preprocess.get("known_side_fraction", 0.0) or 0.0)
        if known_side_fraction < 0.15:
            warnings.append("low_known_side_fraction")
        if best_single_eer is not None and best_single_eer > 0.30:
            warnings.append("poor_verification_generalization")
        fusion_row = next((r for r in ds_rows if str(r.get("model")) == "fusion_stage2_stage7"), None)
        if fusion_row is not None and best_single_eer is not None:
            fusion_eer = fusion_row.get("verification", {}).get("eer")
            if fusion_eer is not None:
                delta = float(best_single_eer) - float(fusion_eer)
                if delta > 0.01:
                    notes.append(f"fusion_improved_eer_by_{delta:.4f}")
                elif delta < -0.01:
                    notes.append(f"fusion_worse_eer_by_{abs(delta):.4f}")
        quality_delta = None
        if q_rows and best_model is not None:
            base_row = next((r for r in ds_rows if str(r.get("model")) == best_model), None)
            q_row = next((r for r in q_rows if str(r.get("model")) == best_model), None)
            if base_row is not None and q_row is not None:
                base_eer = base_row.get("verification", {}).get("eer")
                q_eer = q_row.get("verification", {}).get("eer")
                if base_eer is not None and q_eer is not None:
                    quality_delta = float(base_eer) - float(q_eer)
                    if quality_delta > 0.01:
                        notes.append(f"quality_gate_improved_best_model_eer_by_{quality_delta:.4f}")
        side_summary = {}
        for row in ds_rows:
            side_metrics = row.get("verification", {}).get("side_conditioned", {})
            same_side = side_metrics.get("same_side", {})
            cross_side = side_metrics.get("cross_side", {})
            if same_side.get("status") == "ok" or cross_side.get("status") == "ok":
                side_summary[str(row.get("model"))] = {
                    "same_side_eer": same_side.get("eer"),
                    "cross_side_eer": cross_side.get("eer"),
                    "same_side_pairs": same_side.get("n_known_pairs"),
                    "cross_side_pairs": cross_side.get("n_known_pairs"),
                }
        audit["datasets"][dataset_key] = {
            "preprocess": preprocess,
            "best_single_model": best_model,
            "best_single_eer": best_single_eer,
            "warnings": warnings,
            "notes": notes,
            "quality_gate_delta": quality_delta,
            "same_vs_cross_side": side_summary,
        }

    recs: List[str] = []
    if any("low_known_side_fraction" in entry.get("warnings", []) for entry in audit["datasets"].values()):
        recs.append("Enable horizontal-flip TTA or stronger laterality inference for low-side-coverage datasets.")
    if any("poor_verification_generalization" in entry.get("warnings", []) for entry in audit["datasets"].values()):
        recs.append("Use fusion and protocol auditing first; if EER remains high, revisit dataset-specific preprocessing and train-time domain balance.")
    audit["recommendations"] = recs
    return audit


def run_external_benchmark(cfg) -> Dict[str, object]:
    dirs = ensure_run_dirs(cfg)
    protocol_info = _apply_protocol_preset(cfg)
    ext = getattr(cfg, "external_benchmark", {})
    bench_root = dirs.root / str(_cfg_get(ext, "output_subdir", "external_benchmark"))
    bench_dirs = _ensure_dirs(bench_root)

    datasets = list(_cfg_get(ext, "dataset_keys", SUPPORTED_DATASETS) or SUPPORTED_DATASETS)
    models = _resolve_models(cfg, dirs)
    if not models:
        raise FileNotFoundError(
            "No benchmark checkpoints found. Expected stage-2 and/or stage-7 checkpoints under "
            f"{dirs.checkpoints} or a previous outputs/*/external_benchmark/results/benchmark_report.json. "
            "You can also pass explicit paths with --stage2_ckpt and/or --stage7_ckpt."
        )

    dataset_summaries = {}
    manifests = {}
    metadata = {}
    for dataset_key in datasets:
        summary = preprocess_external_dataset(cfg, dataset_key, bench_dirs["processed"])
        dataset_summaries[dataset_key] = {k: v for k, v in summary.items() if k not in {"manifest", "metadata"}}
        manifest = summary.get("manifest", {})
        manifests[dataset_key] = manifest
        metadata[dataset_key] = summary.get("metadata", {})
        _save_json(bench_dirs["manifests"] / f"{dataset_key}_manifest.json", manifest)
        _save_json(bench_dirs["manifests"] / f"{dataset_key}_metadata.json", metadata[dataset_key])
        _save_json(bench_dirs["results"] / f"{dataset_key}_preprocess_summary.json", dataset_summaries[dataset_key])

    rows: List[Dict[str, object]] = []
    quality_rows: List[Dict[str, object]] = []
    flip_threshold = float(_cfg_get(ext, "horizontal_flip_tta_known_side_threshold", 0.15))
    use_flip_tta_enabled = bool(_cfg_get(ext, "use_horizontal_flip_tta", True))
    force_flip_datasets = set(_cfg_get(ext, "force_horizontal_flip_tta_datasets", []) or [])

    for dataset_key in datasets:
        manifest = manifests.get(dataset_key, {})
        if not manifest:
            logger.warning("Skipping %s: empty manifest after preprocessing.", dataset_key)
            continue
        known_side_fraction = float(dataset_summaries[dataset_key].get("preprocess", {}).get("known_side_fraction", 0.0) or 0.0)
        use_flip = use_flip_tta_enabled and (dataset_key in force_flip_datasets or known_side_fraction < flip_threshold)
        for model_label, ckpt_path in models.items():
            logger.info("Evaluating %s on %s (flip_tta=%s)", model_label, dataset_key, use_flip)
            result = evaluate_manifest_with_model(
                cfg,
                dataset_key,
                manifest,
                ckpt_path,
                model_label,
                embeddings_dir=bench_dirs["embeddings"],
                path_meta=metadata.get(dataset_key),
                use_horizontal_flip_tta=use_flip,
            )
            rows.append(result)
            _save_json(bench_dirs["results"] / f"{dataset_key}__{model_label}.json", result)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        fusion_sources = [label for label in ["identification_stage2", "verification_stage7"] if label in models]
        if len(fusion_sources) >= 2 and bool(_cfg_get(ext, "enable_fusion", True)):
            fusion_result = evaluate_fusion_from_saved_embeddings(
                cfg,
                dataset_key,
                manifest,
                bench_dirs["embeddings"],
                fusion_sources,
                "fusion_stage2_stage7",
                path_meta=metadata.get(dataset_key),
            )
            if fusion_result is not None:
                rows.append(fusion_result)
                _save_json(bench_dirs["results"] / f"{dataset_key}__fusion_stage2_stage7.json", fusion_result)

        qcfg = _quality_gate_config(ext)
        if bool(qcfg.get("enabled", True)) and dataset_key in set(qcfg.get("datasets", [])):
            q_manifest = _quality_gate_manifest(
                manifest,
                metadata.get(dataset_key, {}),
                top_fraction=float(qcfg.get("top_fraction", 0.5)),
                min_images_per_id=int(qcfg.get("min_images_per_id", 2)),
                max_images_per_id=qcfg.get("max_images_per_id", None),
            )
            if q_manifest:
                _save_json(bench_dirs["manifests"] / f"{dataset_key}_qgate_manifest.json", q_manifest)
                for model_label, ckpt_path in models.items():
                    q_result = evaluate_manifest_with_model(
                        cfg,
                        f"{dataset_key}_qgate",
                        q_manifest,
                        ckpt_path,
                        model_label,
                        embeddings_dir=bench_dirs["embeddings"],
                        path_meta=metadata.get(dataset_key),
                        use_horizontal_flip_tta=use_flip,
                    )
                    quality_rows.append(q_result)
                    _save_json(bench_dirs["results"] / f"{dataset_key}_qgate__{model_label}.json", q_result)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                if len(fusion_sources) >= 2 and bool(_cfg_get(ext, "enable_fusion", True)):
                    q_fusion_result = evaluate_fusion_from_saved_embeddings(
                        cfg,
                        f"{dataset_key}_qgate",
                        q_manifest,
                        bench_dirs["embeddings"],
                        fusion_sources,
                        "fusion_stage2_stage7",
                        path_meta=metadata.get(dataset_key),
                    )
                    if q_fusion_result is not None:
                        quality_rows.append(q_fusion_result)
                        _save_json(bench_dirs["results"] / f"{dataset_key}_qgate__fusion_stage2_stage7.json", q_fusion_result)

    _save_summary_csv(rows, bench_dirs["results"] / "summary.csv")
    _save_json(bench_dirs["results"] / "summary.json", {"rows": rows, "models": models, "datasets": dataset_summaries})
    if quality_rows:
        _save_summary_csv(quality_rows, bench_dirs["results"] / "summary_quality_gate.csv")
        _save_json(bench_dirs["results"] / "summary_quality_gate.json", {"rows": quality_rows})
    _render_plots(rows, bench_dirs["plots"])
    if quality_rows:
        _render_plots(quality_rows, bench_dirs["plots"] / "quality_gate")

    audit = _build_protocol_audit(dataset_summaries, rows, quality_rows)
    _save_json(bench_dirs["results"] / "protocol_audit.json", audit)

    report = {
        "status": "ok",
        "benchmark_root": str(bench_root),
        "models": models,
        "datasets": dataset_summaries,
        "num_results": len(rows),
        "num_quality_gate_results": len(quality_rows),
        "summary_json": str(bench_dirs["results"] / "summary.json"),
        "summary_csv": str(bench_dirs["results"] / "summary.csv"),
        "protocol_audit_json": str(bench_dirs["results"] / "protocol_audit.json"),
        "plots_dir": str(bench_dirs["plots"]),
        "quality_gate_plots_dir": str(bench_dirs["plots"] / "quality_gate"),
        "protocol_preset": protocol_info["name"],
        "protocol_preset_applied": bool(protocol_info.get("applied", False)),
    }
    _save_json(bench_dirs["results"] / "benchmark_report.json", report)
    return report
