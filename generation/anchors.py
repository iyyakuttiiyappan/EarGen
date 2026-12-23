"""
generation/anchors.py
Stage 3: anchor / prototype planning for synthetic generation.

Two modes are supported:
- ``real_id_augment`` (default in this bundle): build one prototype per *real*
  training identity and plan identity-preserving synthetic variants for that same
  identity. This is the recommended path for verification improvement because it
  keeps labels grounded in real identities.
- ``diffusion_anchor``: legacy manifold-aware novel-ID anchor sampling.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data.dataset import EarEncoderDataset, encoder_val_augmentations
from models.encoder import load_encoder
from utils.logger import get_logger
from utils.paths import ensure_run_dirs

logger = get_logger("anchor_sampling")


class _ImagePathDataset(Dataset):
    def __init__(self, rel_paths: List[str], root: Path, image_size: int):
        self.rel_paths = list(rel_paths)
        self.root = Path(root)
        self.transform = encoder_val_augmentations(image_size)

    def __len__(self) -> int:
        return len(self.rel_paths)

    def __getitem__(self, idx: int):
        rel = self.rel_paths[idx]
        img = np.array(Image.open(self.root / rel).convert("RGB"))
        return self.transform(img), rel


@torch.no_grad()
def extract_real_centroids(cfg, encoder) -> torch.Tensor:
    dirs = ensure_run_dirs(cfg)
    device = next(encoder.parameters()).device
    dataset = EarEncoderDataset(dirs.manifests / "train_manifest.json", image_size=cfg.data.image_size, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=int(cfg.data.num_workers),
        pin_memory=device.type == "cuda",
    )
    id_embs: Dict[int, List[torch.Tensor]] = {}
    encoder.eval()
    for images, labels in tqdm(loader, desc="Extracting real centroids"):
        embs = encoder(images.to(device))
        for emb, lbl in zip(embs.cpu(), labels):
            id_embs.setdefault(int(lbl.item()), []).append(emb)
    centroids = []
    for lbl in sorted(id_embs.keys()):
        stack = torch.stack(id_embs[lbl], dim=0)
        centroids.append(F.normalize(stack.mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0))
    result = torch.stack(centroids, dim=0)
    logger.info("Extracted %d real identity centroids.", len(result))
    return result


@torch.no_grad()
def extract_real_identity_bank(cfg, encoder) -> Dict[str, Dict[str, object]]:
    """
    Build a bank of real-ID prototypes from the stage-1 train manifest.

    Returns a dictionary of the form:
      {
        identity_id: {
          "centroid": Tensor[D],
          "paths": [rel_path, ...],
          "embeddings": Tensor[N, D],
        }
      }
    """
    dirs = ensure_run_dirs(cfg)
    device = next(encoder.parameters()).device
    with open(dirs.manifests / "train_manifest.json") as f:
        manifest: Dict[str, List[str]] = json.load(f)

    bank: Dict[str, Dict[str, object]] = {}
    batch_size = 128
    for iid in tqdm(sorted(manifest.keys()), desc="Building real-ID bank"):
        rel_paths = list(manifest[iid])
        if len(rel_paths) < int(cfg.synthetic.get("min_source_images_per_id", 2)):
            continue
        max_per_id = cfg.synthetic.get("max_real_images_per_id_for_plan")
        if max_per_id and int(max_per_id) > 0:
            rel_paths = rel_paths[: int(max_per_id)]

        ds = _ImagePathDataset(rel_paths, root=dirs.root, image_size=int(cfg.data.image_size))
        loader = DataLoader(
            ds,
            batch_size=min(batch_size, max(1, len(ds))),
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
        embs: List[torch.Tensor] = []
        kept_paths: List[str] = []
        for images, batch_paths in loader:
            out = encoder(images.to(device)).cpu()
            embs.append(out)
            kept_paths.extend(list(batch_paths))
        if not embs:
            continue
        emb_tensor = torch.cat(embs, dim=0)
        centroid = F.normalize(emb_tensor.mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
        bank[iid] = {
            "centroid": centroid,
            "paths": kept_paths,
            "embeddings": emb_tensor,
        }
    logger.info("Built real-ID bank for %d identities.", len(bank))
    return bank


@torch.no_grad()
def build_real_identity_anchor_plan(cfg, encoder) -> Dict[str, object]:
    bank = extract_real_identity_bank(cfg, encoder)
    if not bank:
        raise RuntimeError("No eligible real identities found for synthetic planning.")

    seed = int(cfg.synthetic.get("seed", cfg.data.seed))
    rng = torch.Generator().manual_seed(seed)
    variants_per_id = int(cfg.anchoring.images_per_id)
    jitter_eps = float(cfg.anchoring.get("intra_id_epsilon", 0.02))

    anchors: Dict[str, List[float]] = {}
    variants: Dict[str, List[List[float]]] = {}
    variant_sources: Dict[str, List[str]] = {}
    source_paths: Dict[str, List[str]] = {}

    target_identities = sorted(bank.keys())
    for iid in tqdm(target_identities, desc="Planning real-ID variants"):
        centroid: torch.Tensor = bank[iid]["centroid"]  # type: ignore[assignment]
        paths: List[str] = list(bank[iid]["paths"])  # type: ignore[assignment]
        embs: torch.Tensor = bank[iid]["embeddings"]  # type: ignore[assignment]

        anchors[iid] = centroid.tolist()
        source_paths[iid] = list(paths)

        id_variants: List[List[float]] = []
        id_sources: List[str] = []
        for variant_idx in range(variants_per_id):
            src_index = variant_idx % len(paths)
            src_emb = embs[src_index]
            target = F.normalize(0.65 * centroid + 0.35 * src_emb, p=2, dim=0)
            if jitter_eps > 0:
                noise = torch.randn(target.shape[0], generator=rng)
                noise = noise - float(torch.dot(noise, target)) * target
                noise_norm = float(noise.norm(p=2).item())
                if noise_norm > 1e-8:
                    noise = noise / noise_norm
                    scale = float(torch.rand(1, generator=rng).item()) * jitter_eps
                    target = F.normalize(target + scale * noise, p=2, dim=0)
            id_variants.append(target.tolist())
            id_sources.append(paths[src_index])
        variants[iid] = id_variants
        variant_sources[iid] = id_sources

    centroids = torch.stack([bank[iid]["centroid"] for iid in target_identities], dim=0)
    pairwise = centroids @ centroids.T
    off_diag = pairwise[~torch.eye(len(target_identities), dtype=torch.bool)] if len(target_identities) > 1 else torch.tensor([])

    diagnostics: Dict[str, object] = {
        "anchor_strategy": "real_identity_preserving",
        "mode": "real_id_augment",
        "num_real_centroids": int(len(target_identities)),
        "num_selected_anchors": int(len(target_identities)),
        "images_per_identity": int(variants_per_id),
        "mean_real_centroid_similarity": float(off_diag.mean().item()) if off_diag.numel() else 0.0,
        "max_real_centroid_similarity": float(off_diag.max().item()) if off_diag.numel() else 0.0,
        "min_real_centroid_similarity": float(off_diag.min().item()) if off_diag.numel() else 0.0,
        "max_real_images_per_id_for_plan": cfg.synthetic.get("max_real_images_per_id_for_plan"),
    }

    return {
        "num_ids": int(len(target_identities)),
        "images_per_id": int(variants_per_id),
        "embedding_dim": int(cfg.encoder.embedding_dim),
        "epsilon": float(jitter_eps),
        "anchor_strategy": "real_identity_preserving",
        "mode": "real_id_augment",
        "anchors": anchors,
        "variants": variants,
        "variant_sources": variant_sources,
        "source_paths": source_paths,
        "diagnostics": diagnostics,
    }


def tammes_sample(n_points: int, dim: int, n_iterations: int = 5000, lr: float = 0.01, seed: int = 123) -> torch.Tensor:
    torch.manual_seed(seed)
    points = F.normalize(torch.randn(n_points, dim), p=2, dim=1)
    points.requires_grad_(True)
    optimizer = torch.optim.Adam([points], lr=lr)

    for _ in tqdm(range(n_iterations), desc="Tammes optimisation", leave=False):
        optimizer.zero_grad(set_to_none=True)
        normed = F.normalize(points, p=2, dim=1)
        sim = normed @ normed.T
        mask = ~torch.eye(n_points, dtype=torch.bool, device=sim.device)
        repulsion = torch.exp(6.0 * sim[mask]).mean()
        repulsion.backward()
        optimizer.step()
        with torch.no_grad():
            points.data = F.normalize(points.data, p=2, dim=1)

    return F.normalize(points.detach(), p=2, dim=1)


def apply_exclusion_zone(anchors: torch.Tensor, real_centroids: torch.Tensor, min_cosine_dist: float = 0.30) -> torch.Tensor:
    cos_dist = 1.0 - (anchors @ real_centroids.T)
    min_dist_per_anchor = cos_dist.min(dim=1).values
    keep_mask = min_dist_per_anchor >= min_cosine_dist
    filtered = anchors[keep_mask]
    logger.info(
        "Exclusion zone: %d -> %d anchors (threshold=%.3f)",
        anchors.shape[0],
        filtered.shape[0],
        min_cosine_dist,
    )
    return filtered


def manifold_mixup_sample(
    real_centroids: torch.Tensor,
    n_points: int,
    *,
    min_cosine_dist_to_real: float = 0.10,
    max_cosine_dist_to_real: float = 0.28,
    min_pairwise_cosine_dist: float = 0.08,
    mix_components: int = 3,
    dirichlet_alpha: float = 1.0,
    tangent_noise_std: float = 0.02,
    max_trials: int = 50000,
    seed: int = 123,
) -> torch.Tensor:
    """Legacy novel-ID anchor sampling near the real centroid manifold."""
    if real_centroids.ndim != 2 or real_centroids.shape[0] < 2:
        raise ValueError("manifold_mixup_sample requires at least two real centroids")

    rng = torch.Generator().manual_seed(seed)
    real = F.normalize(real_centroids.detach().cpu(), p=2, dim=1)
    dim = int(real.shape[1])
    accepted: List[torch.Tensor] = []
    attempts = 0
    mix_components = max(2, min(int(mix_components), int(real.shape[0])))

    while len(accepted) < int(n_points) and attempts < int(max_trials):
        attempts += 1
        idx = torch.randperm(real.shape[0], generator=rng)[:mix_components]
        basis = real[idx]
        weights = torch.rand(mix_components, generator=rng).pow(max(1e-3, 1.0 / max(1e-3, float(dirichlet_alpha))))
        weights = weights / weights.sum().clamp(min=1e-8)
        candidate = F.normalize((weights.unsqueeze(1) * basis).sum(dim=0, keepdim=True), p=2, dim=1).squeeze(0)

        if float(tangent_noise_std) > 0:
            noise = torch.randn(dim, generator=rng)
            noise = noise - float(torch.dot(noise, candidate)) * candidate
            noise_norm = float(noise.norm(p=2).item())
            if noise_norm > 1e-8:
                noise = noise / noise_norm
                scale = torch.randn(1, generator=rng).abs().item() * float(tangent_noise_std)
                candidate = F.normalize(candidate + scale * noise, p=2, dim=0)

        cos_to_real = real @ candidate
        min_cos_dist_to_real = float((1.0 - cos_to_real).min().item())
        if min_cos_dist_to_real < float(min_cosine_dist_to_real):
            continue
        if min_cos_dist_to_real > float(max_cosine_dist_to_real):
            continue

        if accepted:
            accepted_tensor = torch.stack(accepted, dim=0)
            min_pair_dist = float((1.0 - (accepted_tensor @ candidate)).min().item())
            if min_pair_dist < float(min_pairwise_cosine_dist):
                continue

        accepted.append(candidate)

    if not accepted:
        raise RuntimeError("manifold_mixup_sample could not find any anchors under the current constraints")

    if len(accepted) < int(n_points):
        logger.warning(
            "Manifold-aware anchor sampling found only %d/%d anchors after %d attempts. Consider relaxing the distance constraints.",
            len(accepted),
            int(n_points),
            attempts,
        )
    else:
        logger.info(
            "Manifold-aware anchor sampling accepted %d anchors in %d attempts.",
            len(accepted),
            attempts,
        )
    return torch.stack(accepted, dim=0)


def epsilon_ball_variants(anchor: torch.Tensor, k: int, epsilon: float = 0.05, seed: int = 0) -> torch.Tensor:
    rng = torch.Generator().manual_seed(seed)
    D = anchor.shape[0]
    anchor_norm = F.normalize(anchor.unsqueeze(0), p=2, dim=1).squeeze(0)
    variants = []
    for _ in range(k):
        noise = F.normalize(torch.randn(D, generator=rng), p=2, dim=0)
        noise = noise - (noise @ anchor_norm) * anchor_norm
        noise = F.normalize(noise, p=2, dim=0)
        scale = torch.rand(1, generator=rng).item() * epsilon
        variants.append(F.normalize(anchor_norm + scale * noise, p=2, dim=0))
    return torch.stack(variants, dim=0)


def _sample_anchor_pool(cfg, real_centroids: torch.Tensor, oversample: int, embedding_dim: int) -> Tuple[torch.Tensor, Dict[str, object]]:
    strategy = str(cfg.anchoring.get("anchor_strategy", "manifold_mixup")).lower()
    diagnostics: Dict[str, object] = {"anchor_strategy": strategy}

    if strategy == "tammes":
        candidate_anchors = tammes_sample(
            n_points=oversample,
            dim=embedding_dim,
            n_iterations=int(cfg.anchoring.tammes_iterations),
            lr=float(cfg.anchoring.tammes_lr),
            seed=int(cfg.anchoring.seed),
        )
        valid_anchors = apply_exclusion_zone(
            candidate_anchors,
            real_centroids,
            min_cosine_dist=float(cfg.anchoring.exclusion_cosine_distance),
        )
        diagnostics.update({
            "num_candidate_anchors": int(candidate_anchors.shape[0]),
            "num_valid_anchors": int(valid_anchors.shape[0]),
        })
        return valid_anchors, diagnostics

    if strategy != "manifold_mixup":
        raise ValueError(f"Unknown anchoring.anchor_strategy: {strategy}")

    manifold_candidates = manifold_mixup_sample(
        real_centroids,
        n_points=oversample,
        min_cosine_dist_to_real=float(cfg.anchoring.get("min_anchor_cosine_distance_to_real", 0.10)),
        max_cosine_dist_to_real=float(cfg.anchoring.get("max_anchor_cosine_distance_to_real", 0.28)),
        min_pairwise_cosine_dist=float(cfg.anchoring.get("min_anchor_pairwise_cosine_distance", 0.08)),
        mix_components=int(cfg.anchoring.get("manifold_mixup_components", 3)),
        dirichlet_alpha=float(cfg.anchoring.get("manifold_dirichlet_alpha", 1.0)),
        tangent_noise_std=float(cfg.anchoring.get("manifold_noise_std", 0.02)),
        max_trials=int(cfg.anchoring.get("manifold_max_trials", 50000)),
        seed=int(cfg.anchoring.seed),
    )
    diagnostics.update({
        "num_candidate_anchors": int(oversample),
        "num_valid_anchors": int(manifold_candidates.shape[0]),
    })
    return manifold_candidates, diagnostics


def _sample_legacy_diffusion_anchors(cfg, encoder) -> Dict[str, object]:
    logger.info("[Stage 3] Extracting real identity centroids for legacy novel-ID anchor sampling...")
    real_centroids = extract_real_centroids(cfg, encoder)

    D = int(cfg.encoder.embedding_dim)
    N = int(cfg.anchoring.num_synthetic_ids)
    K = int(cfg.anchoring.images_per_id)
    oversample = max(N * 2, N + 200)

    valid_anchors, diagnostics = _sample_anchor_pool(cfg, real_centroids, oversample=oversample, embedding_dim=D)
    if len(valid_anchors) == 0:
        raise RuntimeError("No valid anchors remained after the configured anchor sampling strategy. Relax the anchoring constraints.")
    if len(valid_anchors) < N:
        logger.warning("Only %d valid anchors available; reducing num_synthetic_ids from %d.", len(valid_anchors), N)
        N = len(valid_anchors)

    anchors = valid_anchors[:N]
    all_variants = {}
    for i, anchor in enumerate(tqdm(anchors, desc="Epsilon-ball sampling")):
        variants = epsilon_ball_variants(anchor, k=K, epsilon=float(cfg.anchoring.intra_id_epsilon), seed=int(cfg.anchoring.seed) + i)
        all_variants[f"syn_id_{i:05d}"] = variants.detach().cpu().tolist()

    diagnostics.update({
        "mode": "diffusion_anchor",
        "num_real_centroids": int(real_centroids.shape[0]),
        "num_selected_anchors": int(anchors.shape[0]),
        "images_per_identity": K,
        "min_cosine_to_real_selected": float((1.0 - (anchors @ real_centroids.T)).min().item()),
        "max_cosine_to_real_selected": float((1.0 - (anchors @ real_centroids.T)).max().item()),
    })

    return {
        "num_ids": N,
        "images_per_id": K,
        "embedding_dim": D,
        "epsilon": float(cfg.anchoring.intra_id_epsilon),
        "anchor_strategy": str(cfg.anchoring.get("anchor_strategy", "manifold_mixup")),
        "exclusion_cosine_distance": float(cfg.anchoring.get("exclusion_cosine_distance", 0.30)),
        "mode": "diffusion_anchor",
        "anchors": {iid: anchors[i].detach().cpu().tolist() for i, iid in enumerate(all_variants)},
        "variants": all_variants,
        "diagnostics": diagnostics,
    }


def sample_identity_anchors(cfg) -> str:
    dirs = ensure_run_dirs(cfg)
    device = torch.device(cfg.experiment.device if torch.cuda.is_available() else "cpu")
    encoder = load_encoder(
        str(dirs.checkpoints / "earid_encoder.pth"),
        cfg,
        device=str(device),
        backbone=cfg.encoder.backbone,
        embedding_dim=int(cfg.encoder.embedding_dim),
    )

    mode = str(cfg.synthetic.get("mode", "real_id_augment")).lower()
    if mode in {"real_id_augment", "diffusion_img2img_real_id", "diffusion_real_id_img2img"}:
        logger.info("[Stage 3] Building real-identity-preserving synthetic plan...")
        anchor_data = build_real_identity_anchor_plan(cfg, encoder)
        if mode != "real_id_augment":
            anchor_data["mode"] = mode
            anchor_data.setdefault("diagnostics", {})["mode"] = mode
    elif mode in {"diffusion_anchor", "legacy_diffusion", "diffusion_img2img", "diffusion_img2img_anchor", "diffusion_anchor_img2img"}:
        logger.info("[Stage 3] Building legacy novel-ID diffusion anchor plan...")
        anchor_data = _sample_legacy_diffusion_anchors(cfg, encoder)
    else:
        raise ValueError(f"Unknown synthetic.mode: {mode}")

    anchor_file = dirs.anchors / "synthetic_anchors.json"
    with open(anchor_file, "w") as f:
        json.dump(anchor_data, f, indent=2)

    anchors_tensor = torch.stack([torch.tensor(v, dtype=torch.float32) for v in anchor_data["anchors"].values()], dim=0)
    torch.save({"anchors": anchors_tensor}, dirs.anchors / "anchors.pt")

    diagnostics = dict(anchor_data.get("diagnostics", {}))
    with open(dirs.verification / "anchor_report.json", "w") as f:
        json.dump(diagnostics, f, indent=2)

    logger.info("[Stage 3] Anchor file saved: %s", anchor_file)
    return str(anchor_file)
