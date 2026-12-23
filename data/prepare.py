"""
data/prepare.py
Stage 1: data preparation, optional cropping/alignment, and identity-level split.

This revision adds side-aware preprocessing. EarVN1.0 contains both left and
right ears, and mixing them under a single identity label can severely weaken
verification because same-person cross-side pairs are often much harder than
same-side pairs. The pipeline can now:
- infer left/right ear laterality from paths / filenames
- optionally flip one side to a canonical orientation
- optionally split each person identity into side-specific identities

The split between train and hold-out is still performed at the *person* level
before any side expansion, so there is no subject leakage across splits.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageFile, ImageOps
from tqdm import tqdm

from generation.quality import single_ear_visual_metrics
from utils.compat import tensor_to_numpy
from utils.logger import get_logger
from utils.paths import dataset_path, ensure_run_dirs, selected_dataset_keys

logger = get_logger("prepare")

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

ImageFile.LOAD_TRUNCATED_IMAGES = True

_LEFT_TOKENS = {"left", "leftear", "left-ear", "left_ear", "l", "lt"}
_RIGHT_TOKENS = {"right", "rightear", "right-ear", "right_ear", "r", "rt"}
_LEFT_REGEXES = [
    re.compile(r"(?<![a-z0-9])left(?![a-z0-9])", re.IGNORECASE),
    re.compile(r"(?<![a-z0-9])leftear(?![a-z0-9])", re.IGNORECASE),
    re.compile(r"(?:(?<=_)|(?<=-)|(?<=\b)|(?<=\d))l(?:(?=_)|(?=-)|(?=\b)|(?=\d))", re.IGNORECASE),
]
_RIGHT_REGEXES = [
    re.compile(r"(?<![a-z0-9])right(?![a-z0-9])", re.IGNORECASE),
    re.compile(r"(?<![a-z0-9])rightear(?![a-z0-9])", re.IGNORECASE),
    re.compile(r"(?:(?<=_)|(?<=-)|(?<=\b)|(?<=\d))r(?:(?=_)|(?=-)|(?=\b)|(?=\d))", re.IGNORECASE),
]


class HaarEarDetector:
    """Fallback Haar-cascade ear detector."""

    def __init__(self):
        cv2_data = cv2.data.haarcascades
        self.left_cascade = cv2.CascadeClassifier(os.path.join(cv2_data, "haarcascade_mcs_leftear.xml"))
        self.right_cascade = cv2.CascadeClassifier(os.path.join(cv2_data, "haarcascade_mcs_rightear.xml"))

        if self.left_cascade.empty() and self.right_cascade.empty():
            raise RuntimeError(
                "OpenCV Haar ear cascades were not found in this environment. "
                "Use detector='passthrough' for already-cropped ear images."
            )

    def detect(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        for cascade in [self.left_cascade, self.right_cascade]:
            if cascade.empty():
                continue
            ears = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
            if len(ears) > 0:
                x, y, w, h = ears[0]
                return int(x), int(y), int(x + w), int(y + h)
        return None


class PassthroughDetector:
    """Used when images are already cropped to the ear region."""

    def detect(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        h, w = image.shape[:2]
        return 0, 0, int(w), int(h)


class YOLOEarDetector:
    """YOLO-based detector for uncropped profile images."""

    def __init__(self, model_path: str = "yolov8n.pt"):
        from ultralytics import YOLO

        self.model = YOLO(model_path)

    def detect(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        results = self.model(image, verbose=False)
        if not results or len(results[0].boxes) == 0:
            return None
        box = tensor_to_numpy(results[0].boxes[0].xyxy[0].cpu(), dtype=np.int64).astype(int)
        return int(box[0]), int(box[1]), int(box[2]), int(box[3])


class SideHandlingConfig(dict):
    def __getattr__(self, item):
        return self[item]


def _cfg_section(cfg_obj, key: str, default):
    if cfg_obj is None:
        return default
    if hasattr(cfg_obj, "get"):
        return cfg_obj.get(key, default)
    return getattr(cfg_obj, key, default)


def get_detector(name: str):
    name = (name or "passthrough").lower()
    if name in {"manual", "passthrough", "none"}:
        return PassthroughDetector()
    if name == "haar":
        return HaarEarDetector()
    if name == "yolo":
        return YOLOEarDetector()
    if name == "auto":
        try:
            return HaarEarDetector()
        except Exception:
            return PassthroughDetector()
    raise ValueError(f"Unknown detector: {name}")


def _normalize_path_string(value: str | Path) -> str:
    return os.path.expandvars(str(value).strip())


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


def _resolve_existing_training_dataset_dir(cfg, dataset_key: str) -> tuple[Path, dict]:
    requested = dataset_path(cfg, dataset_key)
    probe = {"requested": str(requested)}
    candidate = Path(_normalize_path_string(requested))
    if candidate.exists() and candidate.is_dir():
        nested = _find_image_bearing_descendant(candidate, max_depth=2)
        if nested is not None and nested != candidate and len(list(candidate.iterdir())) <= 3:
            probe["fallback"] = "descendant_with_images"
            probe["descendant"] = str(nested)
            candidate = nested
        probe["final"] = str(candidate)
        return candidate, probe

    ci = _case_insensitive_match(candidate)
    if ci is not None and ci.exists() and ci.is_dir():
        nested = _find_image_bearing_descendant(ci, max_depth=2)
        candidate = nested or ci
        probe["fallback"] = "case_insensitive_parent_match"
        probe["final"] = str(candidate)
        return candidate, probe

    parent = candidate.parent
    desc = _find_image_bearing_descendant(parent, max_depth=2) if parent.exists() and parent.is_dir() else None
    if desc is not None and dataset_key.lower() in desc.as_posix().lower():
        probe["fallback"] = "parent_descendant_search"
        probe["final"] = str(desc)
        return desc, probe

    probe["final"] = str(candidate)
    return candidate, probe


def _load_rgb_image(img_path: Path) -> Optional[np.ndarray]:
    try:
        with Image.open(img_path) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            return np.array(pil_img.convert("RGB"), dtype=np.uint8)
    except Exception:
        pass
    try:
        raw = np.fromfile(str(img_path), dtype=np.uint8)
        if raw.size == 0:
            return None
        decoded = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if decoded is None:
            return None
        if decoded.ndim == 2:
            decoded = cv2.cvtColor(decoded, cv2.COLOR_GRAY2RGB)
        elif decoded.shape[2] == 4:
            decoded = cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGB)
        else:
            decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        return decoded.astype(np.uint8, copy=False)
    except Exception:
        return None


def _resize_with_padding(image: np.ndarray, target_size: int) -> np.ndarray:
    """Resize while preserving aspect ratio, then pad to a square canvas."""
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Cannot resize an empty image.")

    scale = float(target_size) / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    pad_left = max(0, (target_size - new_w) // 2)
    pad_right = max(0, target_size - new_w - pad_left)
    pad_top = max(0, (target_size - new_h) // 2)
    pad_bottom = max(0, target_size - new_h - pad_top)
    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_REPLICATE,
    )
    return padded[:target_size, :target_size].astype(np.uint8)


def infer_ear_side(img_path: Path) -> Optional[str]:
    """Infer ear laterality from directory names and filename tokens.

    Returns "left", "right", or None.
    """
    text_parts = [part.lower() for part in img_path.parts]
    tokens: List[str] = []
    for part in text_parts:
        tokens.extend([tok for tok in re.split(r"[^a-z0-9]+", part) if tok])

    token_set = set(tokens)
    if token_set & _LEFT_TOKENS and not token_set & _RIGHT_TOKENS:
        return "left"
    if token_set & _RIGHT_TOKENS and not token_set & _LEFT_TOKENS:
        return "right"

    joined = " ".join(text_parts)
    left_hit = any(rx.search(joined) for rx in _LEFT_REGEXES)
    right_hit = any(rx.search(joined) for rx in _RIGHT_REGEXES)
    if left_hit and not right_hit:
        return "left"
    if right_hit and not left_hit:
        return "right"
    return None


def _quality_score_from_image(image: np.ndarray) -> Tuple[float, Dict[str, float]]:
    metrics = single_ear_visual_metrics(image)
    score = (
        0.70 * float(metrics.get("single_ear_score", 0.0))
        + 0.20 * float(metrics.get("sharpness_score", 0.0))
        + 0.10 * float(metrics.get("fill_score", 0.0))
    )
    score = float(np.clip(score, 0.0, 1.0))
    metrics["quality_score"] = score
    return score, {k: float(v) for k, v in metrics.items()}


def _quality_sort_relpaths(rel_paths: List[str], metadata: Dict[str, Dict[str, object]]) -> List[str]:
    return sorted(rel_paths, key=lambda p: float(metadata.get(p, {}).get("quality_score", 0.0)), reverse=True)


def _identity_dataset_key(identity_id: str) -> str:
    return str(identity_id).split("__", 1)[0]


def _profile_value_for_identity(cfg, identity_id: str, key: str, default=None):
    dataset_key = _identity_dataset_key(identity_id)
    profiles = _cfg_section(cfg.data, "dataset_profiles", {}) or {}
    profile = profiles.get(dataset_key, {}) if hasattr(profiles, 'get') else {}
    if hasattr(profile, 'get') and profile.get(key, None) is not None:
        return profile.get(key)
    return _cfg_section(cfg.data, key, default)


def preprocess_image(
    img_path: Path,
    detector,
    target_size: int = 128,
    align: bool = False,
    side: Optional[str] = None,
    canonical_side: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Load, crop, optionally canonicalise side, resize, and return RGB uint8."""
    img = _load_rgb_image(img_path)
    if img is None:
        return None

    box = detector.detect(img)
    if box is None:
        return None

    x1, y1, x2, y2 = box
    pad_x = int((x2 - x1) * 0.10)
    pad_y = int((y2 - y1) * 0.10)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(img.shape[1], x2 + pad_x)
    y2 = min(img.shape[0], y2 + pad_y)

    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    if canonical_side in {"left", "right"} and side in {"left", "right"} and side != canonical_side:
        crop = np.ascontiguousarray(np.fliplr(crop))

    resized = _resize_with_padding(crop, target_size=target_size)
    return resized.astype(np.uint8)


def _image_files(dataset_root: Path) -> List[Path]:
    """Return all supported image files under dataset_root.

    Uses os.walk(..., followlinks=True) instead of Path.rglob so external test
    sets stored through symlinked identity folders on NFS are still discovered.
    """
    paths: List[Path] = []
    root = Path(dataset_root)
    if not root.exists() or not root.is_dir():
        return paths

    for dirpath, dirnames, filenames in os.walk(str(root), followlinks=True):
        dirnames[:] = [d for d in dirnames if not d.startswith('.')]
        for filename in filenames:
            suffix = Path(filename).suffix.lower()
            if suffix in SUPPORTED_EXTS:
                paths.append(Path(dirpath) / filename)
    return sorted(paths)


def _normalise_rel_parts(path: Path, dataset_root: Path, ignore_dirnames: Iterable[str]) -> List[str]:
    ignore = {x.lower() for x in ignore_dirnames}
    rel = path.relative_to(dataset_root)
    return [part for part in rel.parts[:-1] if part.lower() not in ignore]


def _group_by_first_dir(image_paths: List[Path], dataset_root: Path, ignore_dirnames: Iterable[str]) -> Dict[str, List[Path]]:
    grouped: Dict[str, List[Path]] = defaultdict(list)
    for img in image_paths:
        dirs = _normalise_rel_parts(img, dataset_root, ignore_dirnames)
        if dirs:
            grouped[dirs[0]].append(img)
    return dict(grouped)


def _group_by_last_dir(image_paths: List[Path], dataset_root: Path, ignore_dirnames: Iterable[str]) -> Dict[str, List[Path]]:
    grouped: Dict[str, List[Path]] = defaultdict(list)
    for img in image_paths:
        dirs = _normalise_rel_parts(img, dataset_root, ignore_dirnames)
        if dirs:
            grouped[dirs[-1]].append(img)
    return dict(grouped)


def _group_by_filename_regex(image_paths: List[Path], pattern: str) -> Dict[str, List[Path]]:
    regex = re.compile(pattern)
    grouped: Dict[str, List[Path]] = defaultdict(list)
    for img in image_paths:
        match = regex.search(img.stem)
        if match:
            grouped[match.group(1)].append(img)
    return dict(grouped)


def _group_by_filename_prefix(image_paths: List[Path]) -> Dict[str, List[Path]]:
    grouped: Dict[str, List[Path]] = defaultdict(list)
    for img in image_paths:
        stem = img.stem
        match = re.match(r"^([A-Za-z]*\d+|\d+|[A-Za-z]+\d+)[_\- ]", stem)
        if not match:
            match = re.match(r"^([A-Za-z0-9]+)", stem)
        if match:
            grouped[match.group(1)].append(img)
    return dict(grouped)


def _score_grouping(groups: Dict[str, List[Path]]) -> Tuple[int, float, int, float]:
    if not groups:
        return 0, 0.0, 0, 0.0
    sizes = [len(v) for v in groups.values()]
    groups_with_multiple = sum(1 for n in sizes if n >= 2)
    avg_size = float(np.mean(sizes)) if sizes else 0.0
    suspicious_names = {"left", "right", "l", "r", "images", "image", "cropped", "train", "test", "val", "validation"}
    suspicious_fraction = float(sum(1 for k in groups.keys() if str(k).strip().lower() in suspicious_names) / max(1, len(groups)))
    penalty = 0.0 if suspicious_fraction < 0.5 else suspicious_fraction
    return groups_with_multiple, avg_size, len(groups), penalty


def discover_identities(
    dataset_root: Path,
    dataset_name: str,
    strategy: str = "auto",
    filename_id_regex: Optional[str] = None,
    ignore_dirnames: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, List[Path]], Dict[str, object]]:
    """Discover person identities for a dataset."""
    ignore_dirnames = list(ignore_dirnames or [])
    image_paths = _image_files(dataset_root)
    if not image_paths:
        return {}, {
            "dataset": dataset_name,
            "dataset_root": str(dataset_root),
            "num_images": 0,
            "num_identities": 0,
            "discovery_mode": strategy,
            "notes": "No images found",
        }

    candidates: List[Tuple[str, Dict[str, List[Path]]]] = []
    if strategy in {"auto", "directory"}:
        candidates.append(("first_dir", _group_by_first_dir(image_paths, dataset_root, ignore_dirnames)))
        candidates.append(("last_dir", _group_by_last_dir(image_paths, dataset_root, ignore_dirnames)))
    if strategy in {"auto", "flat_filename"} and filename_id_regex:
        candidates.append(("filename_regex", _group_by_filename_regex(image_paths, filename_id_regex)))
    if strategy in {"auto", "flat_filename"}:
        candidates.append(("filename_prefix", _group_by_filename_prefix(image_paths)))

    if not candidates:
        raise ValueError(f"No discovery candidates available for dataset {dataset_name} with strategy={strategy}")

    ranked = sorted(
        candidates,
        key=lambda item: (
            _score_grouping(item[1])[0],
            _score_grouping(item[1])[1],
            _score_grouping(item[1])[2],
            -_score_grouping(item[1])[3],
        ),
        reverse=True,
    )
    chosen_name, chosen_groups = ranked[0]

    identities: Dict[str, List[Path]] = {}
    for raw_id, paths in chosen_groups.items():
        clean_id = str(raw_id).strip().replace("/", "_")
        if not clean_id:
            continue
        identities[f"{dataset_name}__{clean_id}"] = sorted(paths)

    side_counts = Counter(infer_ear_side(p) or "unknown" for p in image_paths)
    sizes = [len(v) for v in identities.values()]
    summary = {
        "dataset": dataset_name,
        "dataset_root": str(dataset_root),
        "num_images": len(image_paths),
        "num_identities": len(identities),
        "discovery_mode": chosen_name,
        "avg_images_per_identity": float(np.mean(sizes)) if sizes else 0.0,
        "min_images_per_identity": int(min(sizes)) if sizes else 0,
        "max_images_per_identity": int(max(sizes)) if sizes else 0,
        "side_counts": dict(side_counts),
        "candidate_scores": {
            name: {
                "groups_with_multiple_images": _score_grouping(groups)[0],
                "avg_group_size": _score_grouping(groups)[1],
                "num_groups": _score_grouping(groups)[2],
                "generic_group_name_penalty": _score_grouping(groups)[3],
            }
            for name, groups in candidates
        },
    }
    return identities, summary


def load_selected_datasets(cfg) -> Tuple[Dict[str, List[Path]], Dict[str, Dict[str, object]]]:
    """Load the configured datasets and merge them into one identity dictionary."""
    all_ids: Dict[str, List[Path]] = {}
    inventory: Dict[str, Dict[str, object]] = {}
    ignore_dirnames = list(cfg.data.discovery.ignore_dirnames)

    for dataset_key in selected_dataset_keys(cfg):
        ds_root, resolve_debug = _resolve_existing_training_dataset_dir(cfg, dataset_key)
        profile = cfg.data.dataset_profiles.get(dataset_key, {})
        strategy = profile.get("strategy", cfg.data.discovery.strategy)
        filename_id_regex = profile.get("filename_id_regex", cfg.data.discovery.filename_id_regex)

        if not ds_root.exists() or not ds_root.is_dir():
            logger.warning(f"Dataset not found: {ds_root} — skipping {dataset_key}.")
            inventory[dataset_key] = {
                "dataset": dataset_key,
                "dataset_root": str(ds_root),
                "requested_dataset_root": str(dataset_path(cfg, dataset_key)),
                "resolve_debug": resolve_debug,
                "num_images": 0,
                "num_identities": 0,
                "missing": True,
            }
            continue

        identities, summary = discover_identities(
            ds_root,
            dataset_name=dataset_key,
            strategy=strategy,
            filename_id_regex=filename_id_regex,
            ignore_dirnames=ignore_dirnames,
        )
        summary["requested_dataset_root"] = str(dataset_path(cfg, dataset_key))
        summary["resolve_debug"] = resolve_debug
        inventory[dataset_key] = summary
        all_ids.update(identities)
        logger.info(
            f"{dataset_key}: {summary['num_identities']} identities, "
            f"{summary['num_images']} images (mode={summary['discovery_mode']})"
        )

    return all_ids, inventory


def make_closed_set_split(
    identities: Dict[str, List[Path]],
    train_fraction: float,
    min_images: int,
    max_images: Optional[int],
    seed: int,
) -> Tuple[Dict[str, List[Path]], Dict[str, List[Path]], Dict[str, int]]:
    """Split at the person-identity level into train and hold-out pools."""
    rng = random.Random(seed)

    valid_ids = {}
    dropped = 0
    truncated_images = 0
    for key, paths in identities.items():
        if len(paths) < min_images:
            dropped += 1
            continue
        chosen = list(paths)
        rng.shuffle(chosen)
        if max_images is not None and len(chosen) > max_images:
            truncated_images += len(chosen) - max_images
            chosen = chosen[:max_images]
        valid_ids[key] = sorted(chosen)

    all_keys = sorted(valid_ids.keys())
    rng.shuffle(all_keys)
    if len(all_keys) >= 2:
        n_train = int(round(len(all_keys) * train_fraction))
        n_train = max(1, min(len(all_keys) - 1, n_train))
    else:
        n_train = len(all_keys)
    train_keys = all_keys[:n_train]
    holdout_keys = all_keys[n_train:]

    train_pool = {k: valid_ids[k] for k in train_keys}
    holdout_pool = {k: valid_ids[k] for k in holdout_keys}
    stats = {
        "dropped_identities": dropped,
        "truncated_images": truncated_images,
        "train_identities": len(train_pool),
        "holdout_identities": len(holdout_pool),
    }
    return train_pool, holdout_pool, stats


def _split_identity_by_side(identity_id: str, img_path: Path, side_cfg) -> Tuple[str, Optional[str]]:
    side = infer_ear_side(img_path) if bool(_cfg_section(side_cfg, "infer_from_path", True)) else None
    split_by_side = bool(_cfg_section(side_cfg, "split_identity_by_side", False))
    require_known = bool(_cfg_section(side_cfg, "require_known_side", False))
    unknown_policy = str(_cfg_section(side_cfg, "unknown_side_policy", "keep")).lower()

    if side is None:
        if require_known or unknown_policy == "drop":
            return "", None
        return identity_id, None

    if split_by_side:
        return f"{identity_id}__{side}", side
    return identity_id, side


def write_split(
    split: Dict[str, List[Path]],
    out_dir: Path,
    detector,
    target_size: int,
    align: bool,
    split_name: str,
    side_cfg=None,
    cfg=None,
) -> Tuple[Dict[str, List[str]], Dict[str, int], Dict[str, Dict[str, object]]]:
    """Preprocess and save images for a split.

    v19 adds quality-ranked capping and per-path metadata export so later stages
    can train a side classifier and optionally curate harder datasets such as
    UERC before encoder training.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, List[str]] = defaultdict(list)
    metadata: Dict[str, Dict[str, object]] = {}
    processed_count = 0
    failed_count = 0
    dropped_unknown_side = 0
    dropped_after_quality_cap = 0
    canonical_side = None
    min_images_per_side = 1
    if side_cfg is not None and bool(_cfg_section(side_cfg, "enabled", False)):
        canonical_side = str(_cfg_section(side_cfg, "canonical_target", "left")).lower() if bool(_cfg_section(side_cfg, "canonical_flip", False)) else None
        min_images_per_side = max(1, int(_cfg_section(side_cfg, "min_images_per_identity_after_split", 2)))

    side_counter: Counter[str] = Counter()

    for identity_id, img_paths in tqdm(split.items(), desc=f"Processing {split_name}"):
        for img_path in img_paths:
            out_identity = identity_id
            side = None
            if side_cfg is not None and bool(_cfg_section(side_cfg, "enabled", False)):
                out_identity, side = _split_identity_by_side(identity_id, img_path, side_cfg)
                if not out_identity:
                    dropped_unknown_side += 1
                    continue
                side_counter[side or "unknown"] += 1
            id_dir = out_dir / out_identity
            id_dir.mkdir(parents=True, exist_ok=True)

            processed = preprocess_image(
                img_path,
                detector,
                target_size,
                align,
                side=side,
                canonical_side=canonical_side,
            )
            if processed is None:
                failed_count += 1
                continue
            out_name = id_dir / f"{img_path.stem}_proc.jpg"
            Image.fromarray(processed).save(out_name, quality=95)
            rel_out = str(out_name.relative_to(out_dir.parent.parent))
            quality_score, quality_metrics = _quality_score_from_image(processed)
            manifest[out_identity].append(rel_out)
            metadata[rel_out] = {
                "source_path": str(img_path),
                "identity": out_identity,
                "person_identity": identity_id,
                "dataset": _identity_dataset_key(identity_id),
                "side": side or infer_ear_side(img_path) or "unknown",
                "quality_score": float(quality_score),
                "quality_metrics": quality_metrics,
            }
            processed_count += 1

    kept_manifest: Dict[str, List[str]] = {}
    kept_metadata: Dict[str, Dict[str, object]] = {}
    dropped_small_ids = 0
    for identity_id, rel_paths in manifest.items():
        rel_paths = sorted(rel_paths)
        quality_rank = True if cfg is None else bool(_cfg_section(cfg.data, "quality_rank_selection", True))
        if quality_rank:
            rel_paths = _quality_sort_relpaths(rel_paths, metadata)
        cap_value = None if cfg is None else _profile_value_for_identity(cfg, identity_id, "processed_max_images_per_id", None)
        if cap_value is not None and len(rel_paths) > int(cap_value):
            dropped_after_quality_cap += len(rel_paths) - int(cap_value)
            rel_paths = rel_paths[: int(cap_value)]
        if len(rel_paths) < min_images_per_side:
            dropped_small_ids += 1
            continue
        kept_manifest[identity_id] = rel_paths
        for rel in rel_paths:
            kept_metadata[rel] = metadata[rel]

    stats = {
        "processed_images": int(processed_count),
        "failed_images": int(failed_count),
        "kept_identities": int(len(kept_manifest)),
        "dropped_unknown_side_images": int(dropped_unknown_side),
        "dropped_small_side_identities": int(dropped_small_ids),
        "dropped_after_quality_cap": int(dropped_after_quality_cap),
        "side_counts": dict(side_counter),
    }
    return kept_manifest, stats, kept_metadata


def _aggregate_known_side_fraction(inventory: Dict[str, Dict[str, object]]) -> float:
    known = 0
    total = 0
    for summary in inventory.values():
        side_counts = summary.get("side_counts", {}) if isinstance(summary, dict) else {}
        if not isinstance(side_counts, dict):
            continue
        for key, value in side_counts.items():
            v = int(value)
            total += v
            if str(key).lower() in {"left", "right"}:
                known += v
    return float(known / max(1, total))


def _run_preprocessing_with_side_cfg(train_pool, holdout_pool, dirs, detector, cfg, align, side_cfg):
    train_manifest, train_stats, train_meta = write_split(
        train_pool,
        dirs.processed / "train",
        detector,
        int(cfg.data.image_size),
        align,
        "train",
        side_cfg=side_cfg,
        cfg=cfg,
    )
    holdout_manifest, holdout_stats, holdout_meta = write_split(
        holdout_pool,
        dirs.processed / "holdout",
        detector,
        int(cfg.data.image_size),
        align,
        "holdout",
        side_cfg=side_cfg,
        cfg=cfg,
    )
    return train_manifest, train_stats, train_meta, holdout_manifest, holdout_stats, holdout_meta


def prepare_dataset(cfg) -> None:
    """Full Stage 1 pipeline."""
    dirs = ensure_run_dirs(cfg)

    logger.info("[Stage 1] Loading datasets...")
    all_ids, inventory = load_selected_datasets(cfg)
    logger.info(f"Total discovered identities: {len(all_ids)}")

    inventory_path = dirs.verification / "dataset_inventory.json"
    with open(inventory_path, "w") as f:
        json.dump(inventory, f, indent=2)

    total_discovered_images = int(sum(int(v.get("num_images", 0)) for v in inventory.values() if isinstance(v, dict)))
    if not all_ids or total_discovered_images <= 0:
        raise ValueError(
            "Stage 1 discovered no training identities/images. "
            f"Inspect {inventory_path} and confirm cfg.paths.data_root / cfg.paths.datasets point to real image folders."
        )

    logger.info("[Stage 1] Creating closed-set split...")
    train_pool, holdout_pool, split_stats = make_closed_set_split(
        all_ids,
        train_fraction=float(cfg.data.train_split),
        min_images=int(cfg.data.min_images_per_id),
        max_images=cfg.data.max_images_per_id,
        seed=int(cfg.data.seed),
    )

    active_key = selected_dataset_keys(cfg)[0] if selected_dataset_keys(cfg) else "EarVN1"
    profile = cfg.data.dataset_profiles.get(active_key, {})
    detector_name = profile.get("detector", cfg.data.ear_detector)
    align = bool(profile.get("align", cfg.data.align))
    base_side_cfg = _cfg_section(cfg.data, "side_handling", {})
    profile_side_cfg = profile.get("side_handling", {}) if hasattr(profile, "get") else {}
    side_cfg = dict(base_side_cfg) if isinstance(base_side_cfg, dict) else dict(base_side_cfg) if base_side_cfg else {}
    if profile_side_cfg:
        side_cfg.update(dict(profile_side_cfg))
    side_cfg = SideHandlingConfig(side_cfg) if side_cfg else SideHandlingConfig({"enabled": False})

    logger.info(f"[Stage 1] Initialising detector: {detector_name}")
    detector = get_detector(detector_name)

    stage1_fallback_note = None
    known_side_fraction = _aggregate_known_side_fraction(inventory)
    if bool(_cfg_section(side_cfg, "enabled", False)):
        auto_disable = bool(_cfg_section(side_cfg, "auto_disable_if_low_known_side_fraction", True))
        min_known_fraction = float(_cfg_section(side_cfg, "min_known_side_fraction", 0.15))
        if auto_disable and known_side_fraction < min_known_fraction:
            stage1_fallback_note = (
                f"known side fraction {known_side_fraction:.3f} < {min_known_fraction:.3f}; "
                "disabling side split/canonical flip for this run"
            )
            logger.warning("[Stage 1] %s", stage1_fallback_note)
            side_cfg["split_identity_by_side"] = False
            side_cfg["canonical_flip"] = False
            side_cfg["min_images_per_identity_after_split"] = 1
        logger.info(
            "[Stage 1] Side-aware preprocessing enabled (split_identity_by_side=%s, canonical_flip=%s, canonical_target=%s, known_side_fraction=%.3f)",
            bool(_cfg_section(side_cfg, "split_identity_by_side", False)),
            bool(_cfg_section(side_cfg, "canonical_flip", False)),
            _cfg_section(side_cfg, "canonical_target", "left"),
            known_side_fraction,
        )

    for stale_dir in [dirs.processed / "train", dirs.processed / "holdout"]:
        if stale_dir.exists():
            shutil.rmtree(stale_dir, ignore_errors=True)

    logger.info("[Stage 1] Preprocessing train pool...")
    train_manifest, train_stats, train_meta, holdout_manifest, holdout_stats, holdout_meta = _run_preprocessing_with_side_cfg(
        train_pool,
        holdout_pool,
        dirs,
        detector,
        cfg,
        align,
        side_cfg,
    )

    if (not train_manifest or not holdout_manifest) and bool(_cfg_section(side_cfg, "enabled", False)):
        stage1_fallback_note = stage1_fallback_note or "initial side-aware preprocessing produced an empty split; retrying with relaxed side handling"
        logger.warning("[Stage 1] %s", stage1_fallback_note)
        relaxed_side_cfg = SideHandlingConfig(dict(side_cfg))
        relaxed_side_cfg["split_identity_by_side"] = False
        relaxed_side_cfg["canonical_flip"] = False
        relaxed_side_cfg["min_images_per_identity_after_split"] = 1
        train_manifest, train_stats, train_meta, holdout_manifest, holdout_stats, holdout_meta = _run_preprocessing_with_side_cfg(
            train_pool,
            holdout_pool,
            dirs,
            detector,
            cfg,
            align,
            relaxed_side_cfg,
        )
        side_cfg = relaxed_side_cfg

    if not train_manifest or sum(len(v) for v in train_manifest.values()) <= 0:
        raise ValueError(
            "Stage 1 produced an empty training manifest after preprocessing. "
            f"Inspect dataset_inventory.json and the preprocessing stats in train_preprocessing / holdout_preprocessing; image decoding or identity grouping likely failed."
        )
    if not holdout_manifest or sum(len(v) for v in holdout_manifest.values()) <= 0:
        raise ValueError(
            "Stage 1 produced an empty hold-out manifest after preprocessing. "
            "Reduce data.min_images_per_id, confirm the dataset split is valid, or inspect dataset_inventory.json."
        )

    with open(dirs.manifests / "train_manifest.json", "w") as f:
        json.dump(train_manifest, f, indent=2)
    with open(dirs.manifests / "holdout_manifest.json", "w") as f:
        json.dump(holdout_manifest, f, indent=2)
    with open(dirs.manifests / "train_path_metadata.json", "w") as f:
        json.dump(train_meta, f, indent=2)
    with open(dirs.manifests / "holdout_path_metadata.json", "w") as f:
        json.dump(holdout_meta, f, indent=2)

    summary = {
        "selected_datasets": selected_dataset_keys(cfg),
        "total_identities_discovered": len(all_ids),
        "train_identities": len(train_manifest),
        "holdout_identities": len(holdout_manifest),
        "train_images": sum(len(v) for v in train_manifest.values()),
        "holdout_images": sum(len(v) for v in holdout_manifest.values()),
        "image_size": int(cfg.data.image_size),
        "seed": int(cfg.data.seed),
        "split_stats": split_stats,
        "side_handling": dict(side_cfg),
        "known_side_fraction": float(known_side_fraction),
        "stage1_fallback_note": stage1_fallback_note,
        "train_preprocessing": train_stats,
        "holdout_preprocessing": holdout_stats,
        "train_metadata_path": str(dirs.manifests / "train_path_metadata.json"),
        "holdout_metadata_path": str(dirs.manifests / "holdout_path_metadata.json"),
        "inventory_path": str(inventory_path),
    }
    with open(dirs.manifests / "split_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("[Stage 1] Done.")
    logger.info(f"Train images   : {summary['train_images']}")
    logger.info(f"Hold-out images: {summary['holdout_images']}")
    logger.info(f"Manifests saved to: {dirs.manifests}")
