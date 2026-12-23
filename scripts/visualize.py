#!/usr/bin/env python
"""
scripts/visualize.py
Create post-run plots and visualizations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from utils.compat import reduce_to_2d, tensor_to_numpy

from filtering.filter import extract_embeddings
from models.encoder import load_encoder
from utils.config import load_config
from utils.logger import get_logger
from utils.paths import ensure_run_dirs

logger = get_logger("visualize")


def plot_image_grid(manifest: dict, out_root: Path, out_path: Path, n_ids: int = 8, n_imgs: int = 5) -> None:
    selected_ids = list(manifest.keys())[:n_ids]
    if not selected_ids:
        return
    fig, axes = plt.subplots(len(selected_ids), n_imgs, figsize=(n_imgs * 1.7, max(1, len(selected_ids)) * 1.7))
    axes = np.atleast_2d(axes)
    for row, syn_id in enumerate(selected_ids):
        paths = manifest[syn_id][:n_imgs]
        for col in range(n_imgs):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(paths):
                try:
                    img = Image.open(out_root / paths[col]).convert("RGB")
                    ax.imshow(img)
                except Exception:
                    pass
            if col == 0:
                ax.set_ylabel(syn_id.replace("syn_id_", "ID "), fontsize=8, rotation=0, labelpad=28, va="center")
    fig.suptitle("Synthetic ear samples", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_curve(x, y, out_path: Path, title: str, xlabel: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(x, y, linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)




def plot_curve_comparison(curves: list[tuple[str, list, list]], out_path: Path, title: str, xlabel: str, ylabel: str) -> None:
    valid = [(label, x, y) for label, x, y in curves if x is not None and y is not None and len(x) and len(y)]
    if not valid:
        return
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    for label, x, y in valid:
        ax.plot(x, y, linewidth=2, label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

def _has_items(values) -> bool:
    if values is None:
        return False
    if isinstance(values, np.ndarray):
        return values.size > 0
    try:
        return len(values) > 0
    except TypeError:
        return True


def plot_score_histogram(genuine_scores, impostor_scores, out_path: Path, title: str) -> None:
    if not _has_items(genuine_scores) and not _has_items(impostor_scores):
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(-0.2, 1.0, 50)
    if _has_items(genuine_scores):
        ax.hist(genuine_scores, bins=bins, alpha=0.6, label=f"Genuine ({len(genuine_scores)})")
    if _has_items(impostor_scores):
        ax.hist(impostor_scores, bins=bins, alpha=0.6, label=f"Impostor ({len(impostor_scores)})")
    ax.set_title(title)
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_hist(values, out_path: Path, title: str, xlabel: str, bins=None) -> None:
    if not _has_items(values):
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    hist_bins = 40 if bins is None else bins
    ax.hist(values, bins=hist_bins, alpha=0.75)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_tsne(real_embs: np.ndarray, syn_embs: np.ndarray, out_path: Path) -> None:
    if len(real_embs) == 0 or len(syn_embs) == 0:
        return
    combined = np.concatenate([real_embs, syn_embs], axis=0)
    coords = reduce_to_2d(combined, random_state=42)
    n_real = len(real_embs)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(coords[:n_real, 0], coords[:n_real, 1], s=14, alpha=0.6, label="Real hold-out")
    ax.scatter(coords[n_real:, 0], coords[n_real:, 1], s=14, alpha=0.6, label="Synthetic")
    ax.set_title("t-SNE of real vs synthetic embeddings")
    ax.legend()
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def generate_visualizations(cfg) -> dict:
    dirs = ensure_run_dirs(cfg)
    out_root = dirs.root
    plots_dir = dirs.plots
    vis_dir = dirs.visualizations

    filtered_path = dirs.manifests / "filtered_manifest.json"
    if not filtered_path.exists():
        logger.error("filtered_manifest.json not found. Run stages 1-7 first.")
        return {}
    with open(filtered_path) as f:
        filtered_manifest = json.load(f)

    if filtered_manifest:
        plot_image_grid(filtered_manifest, out_root, vis_dir / "synthetic_grid.png", n_ids=8, n_imgs=6)

    filter_report = {}
    filter_report_path = dirs.verification / "filter_report.json"
    if filter_report_path.exists():
        with open(filter_report_path) as f:
            filter_report = json.load(f)
    if filter_report.get("mia_curve"):
        plot_curve(
            filter_report["mia_curve"]["fpr"],
            filter_report["mia_curve"]["tpr"],
            plots_dir / "mia_roc.png",
            title=f"MIA ROC (AUC={filter_report.get('mia_auc', 0.5):.3f})",
            xlabel="False positive rate",
            ylabel="True positive rate",
        )

    evaluation_results = {}
    eval_path = dirs.verification / "evaluation_results.json"
    if eval_path.exists():
        with open(eval_path) as f:
            evaluation_results = json.load(f)
    if evaluation_results.get("roc_curve"):
        plot_curve(
            evaluation_results["roc_curve"]["fpr"],
            evaluation_results["roc_curve"]["tpr"],
            plots_dir / "verification_roc.png",
            title=f"Verification ROC (EER={evaluation_results.get('eer', 0):.3f})",
            xlabel="False positive rate",
            ylabel="True positive rate",
        )
        plot_score_histogram(
            evaluation_results.get("genuine_scores", []),
            evaluation_results.get("impostor_scores", []),
            plots_dir / "verification_score_histogram.png",
            title="Verification score distributions",
        )

    baseline_eval = evaluation_results.get("baseline_stage2_real_holdout") or {}
    adapted_eval = evaluation_results.get("adapted_real_holdout") or {}
    comparison_curves = []
    if baseline_eval.get("roc_curve"):
        comparison_curves.append((
            f"Stage-2 baseline (EER={baseline_eval.get('eer', 0):.3f})",
            baseline_eval["roc_curve"].get("fpr", []),
            baseline_eval["roc_curve"].get("tpr", []),
        ))
    if adapted_eval.get("roc_curve"):
        comparison_curves.append((
            f"Adapted mixed real+synthetic (EER={adapted_eval.get('eer', 0):.3f})",
            adapted_eval["roc_curve"].get("fpr", []),
            adapted_eval["roc_curve"].get("tpr", []),
        ))
    if comparison_curves:
        plot_curve_comparison(
            comparison_curves,
            plots_dir / "verification_roc_comparison.png",
            title="Real hold-out ROC: baseline vs adapted",
            xlabel="False positive rate",
            ylabel="True positive rate",
        )

    synthetic_audit = {}
    synthetic_audit_path = dirs.verification / "synthetic_identity_audit.json"
    if synthetic_audit_path.exists():
        with open(synthetic_audit_path) as f:
            synthetic_audit = json.load(f)
    if synthetic_audit.get("roc_curve"):
        plot_curve(
            synthetic_audit["roc_curve"]["fpr"],
            synthetic_audit["roc_curve"]["tpr"],
            plots_dir / "synthetic_identity_roc.png",
            title=f"Synthetic identity ROC (EER={synthetic_audit.get('synthetic_verification_eer', 0):.3f})",
            xlabel="False positive rate",
            ylabel="True positive rate",
        )
        plot_score_histogram(
            synthetic_audit.get("genuine_scores", []),
            synthetic_audit.get("impostor_scores", []),
            plots_dir / "synthetic_identity_score_histogram.png",
            title="Synthetic same-ID vs different-ID score distributions",
        )
    plot_hist(
        synthetic_audit.get("target_variant_cosines", []),
        plots_dir / "target_variant_cosine_histogram.png",
        title="Generated vs intended target-variant cosine",
        xlabel="Cosine similarity",
        bins=np.linspace(-0.2, 1.0, 50),
    )
    plot_hist(
        synthetic_audit.get("anchor_assignment_margins", []),
        plots_dir / "anchor_assignment_margin_histogram.png",
        title="Anchor assignment margin",
        xlabel="Target-anchor cosine minus nearest-other-anchor cosine",
        bins=np.linspace(-1.0, 1.0, 50),
    )

    encoder_ckpt = dirs.checkpoints / "earid_encoder.pth"
    holdout_manifest_path = dirs.manifests / "holdout_manifest.json"
    if encoder_ckpt.exists() and holdout_manifest_path.exists() and filtered_manifest:
        with open(holdout_manifest_path) as f:
            holdout = json.load(f)
        try:
            device = cfg.experiment.device if torch.cuda.is_available() else "cpu"
            encoder = load_encoder(
                str(encoder_ckpt),
                cfg,
                device=device,
                backbone=cfg.encoder.backbone,
                embedding_dim=int(cfg.encoder.embedding_dim),
            )
            syn_paths = []
            for _, paths in list(filtered_manifest.items())[:30]:
                syn_paths.extend([out_root / p for p in paths[:3]])
            real_paths = []
            for _, paths in list(holdout.items())[:30]:
                real_paths.extend([out_root / p for p in paths[:3]])
            if syn_paths and real_paths:
                syn_embs = extract_embeddings(syn_paths, encoder, cfg.data.image_size, device)
                real_embs = extract_embeddings(real_paths, encoder, cfg.data.image_size, device)
                plot_tsne(tensor_to_numpy(real_embs, dtype=np.float32), tensor_to_numpy(syn_embs, dtype=np.float32), plots_dir / "embeddings_tsne.png")
        except Exception as exc:
            logger.warning(f"Skipping embedding visualization: {exc}")

    summary = {
        "plots_dir": str(plots_dir),
        "visualizations_dir": str(vis_dir),
    }
    with open(dirs.verification / "visualization_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    generate_visualizations(cfg)


if __name__ == "__main__":
    main()
