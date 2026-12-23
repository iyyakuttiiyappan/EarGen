#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from data.prepare import prepare_dataset
from evaluation.external_benchmark import run_external_benchmark, _resolve_existing_external_dataset_dir
from training.train_encoder import train_encoder
from utils.config import load_config
from utils.logger import get_logger
from utils.paths import get_run_dirs, resolve_path

logger = get_logger("cross_dataset_transfer")


def _cfg_get(section, key: str, default=None):
    if section is None:
        return default
    if hasattr(section, "get"):
        return section.get(key, default)
    return getattr(section, key, default)


def _cfg_set(section, key: str, value) -> None:
    if hasattr(section, "__setitem__"):
        section[key] = value
    else:
        setattr(section, key, value)


def _ensure_section(cfg, key: str):
    section = _cfg_get(cfg, key, None)
    if section is None:
        section = {}
        _cfg_set(cfg, key, section)
    return section


def _safe_float(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except Exception:
        return None


def _load_csv_rows(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    if not path.exists():
        return rows
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({k: v for k, v in row.items()})
    return rows


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with open(path, "w", newline="") as f:
            f.write("")
        return
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def _plot_heatmap(
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title: str,
    out_path: Path,
    value_format: str = ".3f",
    lower_is_better: bool = False,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6.0, 1.3 * len(col_labels)), max(3.5, 0.65 * len(row_labels))))
    im = ax.imshow(matrix, aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=35, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_title(title)

    # annotate cells
    finite_vals = matrix[np.isfinite(matrix)]
    threshold = float(np.nanmean(finite_vals)) if finite_vals.size else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            text = "--" if not np.isfinite(val) else format(val, value_format)
            color = "white" if np.isfinite(val) and ((val < threshold) if lower_is_better else (val > threshold)) else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8)

    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.set_ylabel("metric")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_generalization_bar(rows: List[Dict[str, object]], metric_key: str, out_path: Path, title: str, lower_is_better: bool) -> None:
    sources = []
    diagonal_vals = []
    off_diag_vals = []
    for row in rows:
        if row.get("source_kind") != "real_single_dataset":
            continue
        source = str(row["train_source"])
        source_dataset = str(row["train_dataset"])
        same = _safe_float(row.get(f"same_dataset_{metric_key}"))
        cross = _safe_float(row.get(f"cross_dataset_mean_{metric_key}"))
        if same is None and cross is None:
            continue
        sources.append(source)
        diagonal_vals.append(np.nan if same is None else same)
        off_diag_vals.append(np.nan if cross is None else cross)

    if not sources:
        return

    x = np.arange(len(sources))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(7.0, 1.2 * len(sources)), 4.5))
    ax.bar(x - width / 2, diagonal_vals, width=width, label="same-dataset")
    ax.bar(x + width / 2, off_diag_vals, width=width, label="cross-dataset mean")
    ax.set_xticks(x)
    ax.set_xticklabels(sources, rotation=25, ha="right")
    ax.set_title(title)
    ax.set_ylabel(metric_key)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _derive_experiment_root(cfg, override: Optional[str]) -> Path:
    if override:
        return resolve_path(override)
    base = resolve_path(str(cfg.paths.output_root))
    return (base.parent / f"{base.name}_cross_dataset_transfer").resolve()


def _count_images_under(root: Path) -> int:
    if not root.exists() or not root.is_dir():
        return 0
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
    count = 0
    for dirpath, _, filenames in os.walk(str(root), followlinks=True):
        for name in filenames:
            if Path(name).suffix.lower() in exts:
                count += 1
    return count


def _choose_source_dataset_dir(cfg, dataset_key: str) -> Tuple[Optional[Path], Dict[str, object]]:
    debug: Dict[str, object] = {'dataset': dataset_key, 'candidates': []}

    # Candidate 1: configured training data root + dataset mapping.
    train_root = None
    try:
        data_root = resolve_path(str(cfg.paths.data_root))
        ds_map = _cfg_get(cfg.paths, 'datasets', {}) or {}
        folder = _cfg_get(ds_map, dataset_key, dataset_key)
        train_root = (data_root / str(folder)).resolve()
        debug['candidates'].append({'source': 'paths.data_root', 'path': str(train_root), 'num_images': _count_images_under(train_root)})
    except Exception as exc:
        debug['candidates'].append({'source': 'paths.data_root', 'error': str(exc)})

    # Candidate 2: external benchmark data root resolution.
    try:
        ext_root, ext_debug = _resolve_existing_external_dataset_dir(cfg, dataset_key)
        debug['external_debug'] = ext_debug
        debug['candidates'].append({'source': 'external_benchmark', 'path': str(ext_root), 'num_images': _count_images_under(ext_root)})
    except Exception as exc:
        debug['candidates'].append({'source': 'external_benchmark', 'error': str(exc)})
        ext_root = None

    # Candidate 3/4: common fallbacks under repo root.
    repo = ROOT
    extra_candidates = [repo / 'test_data' / dataset_key, repo / 'data' / 'test_data' / dataset_key]
    if dataset_key == 'EarVN1':
        extra_candidates.extend([repo / 'test_data' / 'EarVN1.0', repo / 'data' / 'test_data' / 'EarVN1.0'])
    for extra in extra_candidates:
        debug['candidates'].append({'source': 'fallback', 'path': str(extra.resolve()), 'num_images': _count_images_under(extra)})

    ranked: List[Tuple[int, Path, str]] = []
    for cand in debug['candidates']:
        path_str = cand.get('path')
        if not path_str:
            continue
        p = Path(path_str)
        n = int(cand.get('num_images') or 0)
        if n > 0:
            ranked.append((n, p, str(cand.get('source'))))

    if not ranked:
        debug['selected'] = None
        return None, debug

    # Prefer explicitly configured locations before broad repo fallbacks. Without
    # this priority, an unrelated local benchmark folder can override a caller's
    # configured external root just because it contains more images.
    if train_root is not None and _count_images_under(train_root) > 0:
        selected = train_root
        selected_from = 'paths.data_root'
    elif ext_root is not None and _count_images_under(ext_root) > 0:
        selected = ext_root
        selected_from = 'external_benchmark'
    else:
        ranked.sort(key=lambda x: x[0], reverse=True)
        _, selected, selected_from = ranked[0]

    debug['selected'] = {'path': str(selected), 'source': selected_from, 'num_images': _count_images_under(selected)}
    return selected, debug


def _rewrite_cfg_for_single_source_dataset(cfg, dataset_key: str, dataset_root: Path) -> None:
    dataset_root = dataset_root.resolve()
    _cfg_set(cfg.paths, 'data_root', str(dataset_root.parent))
    _cfg_set(cfg.paths, 'datasets', {dataset_key: dataset_root.name})
    _cfg_set(cfg.data, 'active_datasets', [dataset_key])


def _resolve_baseline_models(cfg) -> Dict[str, str]:
    dirs = get_run_dirs(cfg)
    models: Dict[str, str] = {}
    stage2 = dirs.checkpoints / "earid_encoder.pth"
    stage7 = dirs.checkpoints / "verification_model.pth"
    if stage2.exists():
        models["identification_stage2"] = str(stage2)
    if stage7.exists():
        models["verification_stage7"] = str(stage7)
    return models


def _primary_baseline_model_label(models: Dict[str, str]) -> Optional[str]:
    for label in ["fusion_stage2_stage7", "verification_stage7", "identification_stage2"]:
        if label in models:
            return label
    return None


def _augment_summary_rows(
    summary_csv: Path,
    *,
    train_source: str,
    train_kind: str,
    protocol_preset: Optional[str],
    output_root: Path,
) -> List[Dict[str, object]]:
    rows = _load_csv_rows(summary_csv)
    augmented = []
    for row in rows:
        item = dict(row)
        item["train_source"] = train_source
        item["source_kind"] = train_kind
        item["experiment_output_root"] = str(output_root)
        if protocol_preset is not None:
            item["requested_protocol_preset"] = protocol_preset
        augmented.append(item)
    return augmented


def _filter_primary_rows(all_rows: List[Dict[str, object]], baseline_primary_model: Optional[str]) -> List[Dict[str, object]]:
    primary: List[Dict[str, object]] = []
    for row in all_rows:
        if row.get("source_kind") == "real_single_dataset":
            if str(row.get("model")) == "identification_stage2":
                primary.append(dict(row))
        elif row.get("source_kind") == "synthetic_pipeline":
            if baseline_primary_model and str(row.get("model")) == baseline_primary_model:
                primary.append(dict(row))
    return primary


def _matrix_from_rows(rows: List[Dict[str, object]], metric_key: str) -> Tuple[np.ndarray, List[str], List[str]]:
    row_names = []
    col_names = sorted({str(r["dataset"]) for r in rows})
    for r in rows:
        name = str(r["train_source"])
        if name not in row_names:
            row_names.append(name)
    matrix = np.full((len(row_names), len(col_names)), np.nan, dtype=float)
    row_index = {name: i for i, name in enumerate(row_names)}
    col_index = {name: j for j, name in enumerate(col_names)}
    for r in rows:
        v = _safe_float(r.get(metric_key))
        if v is None:
            continue
        matrix[row_index[str(r["train_source"])]][col_index[str(r["dataset"])] ] = v
    return matrix, row_names, col_names


def _summarize_generalization(primary_rows: List[Dict[str, object]], metric_keys: Sequence[str]) -> List[Dict[str, object]]:
    by_source: Dict[str, List[Dict[str, object]]] = {}
    for row in primary_rows:
        by_source.setdefault(str(row["train_source"]), []).append(row)

    summaries: List[Dict[str, object]] = []
    for source, rows in by_source.items():
        first = rows[0]
        summary = {
            "train_source": source,
            "source_kind": first.get("source_kind"),
            "train_dataset": first.get("train_dataset", source),
            "model": first.get("model"),
        }
        train_dataset = str(summary["train_dataset"])
        for metric_key in metric_keys:
            same_vals = [_safe_float(r.get(metric_key)) for r in rows if str(r.get("dataset")) == train_dataset]
            same_vals = [v for v in same_vals if v is not None]
            cross_vals = [_safe_float(r.get(metric_key)) for r in rows if str(r.get("dataset")) != train_dataset]
            cross_vals = [v for v in cross_vals if v is not None]
            summary[f"same_dataset_{metric_key}"] = float(np.mean(same_vals)) if same_vals else None
            summary[f"cross_dataset_mean_{metric_key}"] = float(np.mean(cross_vals)) if cross_vals else None
            if same_vals and cross_vals:
                summary[f"generalization_gap_{metric_key}"] = float(np.mean(cross_vals) - np.mean(same_vals))
            else:
                summary[f"generalization_gap_{metric_key}"] = None
        summaries.append(summary)
    return summaries


def _benchmark_real_source(
    *,
    config_path: str,
    source_dataset: str,
    target_datasets: Sequence[str],
    experiment_root: Path,
    protocol_preset: Optional[str],
    embedding_batch_size: Optional[int],
    device: Optional[str],
    reuse_existing: bool,
    source_train_fp16: bool,
) -> Tuple[Path, Path, List[Dict[str, object]], Dict[str, object]]:
    cfg = load_config(config_path)
    source_root = experiment_root / f"train_on_{source_dataset}"
    _cfg_set(cfg.paths, "output_root", str(source_root))

    source_dataset_dir, source_resolve_debug = _choose_source_dataset_dir(cfg, source_dataset)
    if source_dataset_dir is None:
        report = {
            'status': 'skipped',
            'reason': f'No image-bearing directory found for source dataset {source_dataset}',
            'source_dataset': source_dataset,
            'source_resolve_debug': source_resolve_debug,
        }
        return source_root, source_root / 'results' / 'summary.csv', [], report

    _rewrite_cfg_for_single_source_dataset(cfg, source_dataset, source_dataset_dir)
    encoder_cfg = _ensure_section(cfg, "encoder")
    _cfg_set(encoder_cfg, "fp16", bool(source_train_fp16))
    if not bool(source_train_fp16):
        logger.info("Disabling FP16/AMP for per-source training run on %s to improve stability.", source_dataset)

    dirs = get_run_dirs(cfg)
    ckpt_path = dirs.checkpoints / "earid_encoder.pth"
    if reuse_existing and ckpt_path.exists():
        logger.info("Reusing existing stage-2 checkpoint for %s: %s", source_dataset, ckpt_path)
    else:
        logger.info("Preparing data for source dataset %s from %s", source_dataset, source_dataset_dir)
        prepare_dataset(cfg)
        train_manifest_path = dirs.manifests / 'train_manifest.json'
        holdout_manifest_path = dirs.manifests / 'holdout_manifest.json'
        try:
            train_manifest = json.loads(train_manifest_path.read_text()) if train_manifest_path.exists() else {}
            holdout_manifest = json.loads(holdout_manifest_path.read_text()) if holdout_manifest_path.exists() else {}
        except Exception:
            train_manifest, holdout_manifest = {}, {}
        train_images = sum(len(v) for v in train_manifest.values()) if isinstance(train_manifest, dict) else 0
        holdout_images = sum(len(v) for v in holdout_manifest.values()) if isinstance(holdout_manifest, dict) else 0
        if train_images <= 0 or holdout_images <= 0:
            report = {
                'status': 'skipped',
                'reason': f'Stage-1 produced an empty split for source dataset {source_dataset}',
                'source_dataset': source_dataset,
                'source_dataset_dir': str(source_dataset_dir),
                'source_resolve_debug': source_resolve_debug,
                'train_images': int(train_images),
                'holdout_images': int(holdout_images),
                'split_summary_path': str(dirs.manifests / 'split_summary.json'),
            }
            return source_root, source_root / 'results' / 'summary.csv', [], report
        logger.info("Training stage-2 encoder for source dataset %s", source_dataset)
        train_encoder(cfg, dp_enabled=bool(_cfg_get(cfg.encoder, "dp_enabled", False)))

    eval_cfg = load_config(config_path)
    _cfg_set(eval_cfg.paths, "output_root", str(source_root))
    _rewrite_cfg_for_single_source_dataset(eval_cfg, source_dataset, source_dataset_dir)
    ext = _ensure_section(eval_cfg, "external_benchmark")
    _cfg_set(ext, "dataset_keys", list(target_datasets))
    _cfg_set(ext, "models", {"identification_stage2": str(ckpt_path)})
    _cfg_set(ext, "enable_fusion", False)
    if protocol_preset:
        _cfg_set(ext, "protocol_preset", protocol_preset)
    if embedding_batch_size is not None:
        _cfg_set(ext, "embedding_batch_size", int(embedding_batch_size))
    if device:
        _cfg_set(ext, "device", device)

    report = run_external_benchmark(eval_cfg)
    report["source_dataset"] = source_dataset
    report["source_dataset_dir"] = str(source_dataset_dir)
    report["source_resolve_debug"] = source_resolve_debug
    rows = _augment_summary_rows(Path(report["summary_csv"]), train_source=source_dataset, train_kind="real_single_dataset", protocol_preset=protocol_preset, output_root=source_root)
    for row in rows:
        row["train_dataset"] = source_dataset
    return source_root, Path(report["summary_csv"]), rows, report


def _benchmark_synthetic_baseline(
    *,
    baseline_config_path: str,
    target_datasets: Sequence[str],
    experiment_root: Path,
    protocol_preset: Optional[str],
    embedding_batch_size: Optional[int],
    device: Optional[str],
) -> Tuple[Optional[Path], Optional[Path], List[Dict[str, object]], Dict[str, object], Optional[str]]:
    baseline_cfg_orig = load_config(baseline_config_path)
    explicit_models = _resolve_baseline_models(baseline_cfg_orig)
    if not explicit_models:
        logger.warning("No synthetic baseline checkpoints found under %s; skipping synthetic baseline.", get_run_dirs(baseline_cfg_orig).checkpoints)
        return None, None, [], {}, None

    eval_cfg = load_config(baseline_config_path)
    baseline_root = experiment_root / "synthetic_pipeline_eval"
    _cfg_set(eval_cfg.paths, "output_root", str(baseline_root))
    ext = _ensure_section(eval_cfg, "external_benchmark")
    _cfg_set(ext, "dataset_keys", list(target_datasets))
    _cfg_set(ext, "models", explicit_models)
    _cfg_set(ext, "enable_fusion", True)
    if protocol_preset:
        _cfg_set(ext, "protocol_preset", protocol_preset)
    if embedding_batch_size is not None:
        _cfg_set(ext, "embedding_batch_size", int(embedding_batch_size))
    if device:
        _cfg_set(ext, "device", device)

    report = run_external_benchmark(eval_cfg)
    rows = _augment_summary_rows(Path(report["summary_csv"]), train_source="synthetic_pipeline", train_kind="synthetic_pipeline", protocol_preset=protocol_preset, output_root=baseline_root)
    for row in rows:
        row["train_dataset"] = "synthetic_pipeline"
    primary = _primary_baseline_model_label({str(r["model"]): str(r["model"]) for r in rows})
    return baseline_root, Path(report["summary_csv"]), rows, report, primary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train on each real dataset separately and benchmark cross-dataset generalization.")
    parser.add_argument("--config", default="configs/base.yaml", help="Base config used for single-dataset training runs.")
    parser.add_argument("--synthetic_baseline_config", default=None, help="Optional config whose checkpoints represent the synthetic-trained model baseline.")
    parser.add_argument("--source_datasets", nargs="+", default=None, help="Datasets to train on individually. Defaults to all cfg.paths.datasets keys.")
    parser.add_argument("--target_datasets", nargs="+", default=None, help="Datasets to evaluate on. Defaults to cfg.external_benchmark.dataset_keys.")
    parser.add_argument("--output_root", default=None, help="Root folder where transfer experiment outputs are saved.")
    parser.add_argument("--protocol_preset", default=None, help="Optional benchmark protocol preset, e.g. single_shot_strict, template_quality, or latex_template_quality.")
    parser.add_argument("--embedding_batch_size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--reuse_existing", action="store_true", help="Reuse per-source stage-2 checkpoints if already present.")
    parser.add_argument("--source_train_fp16", action="store_true", help="Enable FP16/AMP for per-source real-dataset stage-2 training. Disabled by default for stability.")
    parser.add_argument("--skip_synthetic_baseline", action="store_true")
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    ext_cfg = _cfg_get(base_cfg, "external_benchmark", {}) or {}
    source_datasets = list(args.source_datasets or list(_cfg_get(base_cfg.paths, "datasets", {}).keys()))
    target_datasets = list(args.target_datasets or list(_cfg_get(ext_cfg, "dataset_keys", source_datasets)))
    experiment_root = _derive_experiment_root(base_cfg, args.output_root)
    results_dir = experiment_root / "results"
    plots_dir = experiment_root / "plots"
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Cross-dataset transfer study root: %s", experiment_root)
    logger.info("Training sources: %s", source_datasets)
    logger.info("Evaluation targets: %s", target_datasets)

    all_rows: List[Dict[str, object]] = []
    source_reports: Dict[str, object] = {}

    for source_dataset in source_datasets:
        source_root, summary_csv, rows, report = _benchmark_real_source(
            config_path=args.config,
            source_dataset=source_dataset,
            target_datasets=target_datasets,
            experiment_root=experiment_root,
            protocol_preset=args.protocol_preset,
            embedding_batch_size=args.embedding_batch_size,
            device=args.device,
            reuse_existing=bool(args.reuse_existing),
            source_train_fp16=bool(args.source_train_fp16),
        )
        source_reports[source_dataset] = {
            "output_root": str(source_root),
            "summary_csv": str(summary_csv),
            "report": report,
        }
        all_rows.extend(rows)

    baseline_report = {}
    baseline_primary_model = None
    if not args.skip_synthetic_baseline:
        baseline_config = args.synthetic_baseline_config or args.config
        baseline_root, baseline_summary_csv, baseline_rows, baseline_report_payload, baseline_primary_model = _benchmark_synthetic_baseline(
            baseline_config_path=baseline_config,
            target_datasets=target_datasets,
            experiment_root=experiment_root,
            protocol_preset=args.protocol_preset,
            embedding_batch_size=args.embedding_batch_size,
            device=args.device,
        )
        if baseline_rows:
            baseline_report = {
                "config": baseline_config,
                "output_root": str(baseline_root) if baseline_root else None,
                "summary_csv": str(baseline_summary_csv) if baseline_summary_csv else None,
                "report": baseline_report_payload,
                "primary_model": baseline_primary_model,
            }
            all_rows.extend(baseline_rows)

    raw_rows_out = results_dir / "transfer_raw_rows.csv"
    _write_csv(raw_rows_out, all_rows)

    primary_rows = _filter_primary_rows(all_rows, baseline_primary_model)
    primary_out = results_dir / "transfer_primary_rows.csv"
    _write_csv(primary_out, primary_rows)

    metric_keys = ["verification_eer", "verification_auc", "tar_at_far_1", "tar_at_far_0_1", "rank1", "rank5", "rank10"]
    if any(_safe_float(r.get("template_verification_eer")) is not None for r in primary_rows):
        metric_keys.extend(["template_verification_eer", "template_verification_auc", "template_tar_at_far_1", "template_tar_at_far_0_1"])

    generalization_rows = _summarize_generalization(primary_rows, metric_keys)
    _write_csv(results_dir / "generalization_summary.csv", generalization_rows)

    # matrices and heatmaps for key metrics
    plotted_metrics = [
        ("verification_eer", True, "Cross-dataset verification EER"),
        ("rank1", False, "Cross-dataset Rank-1"),
        ("tar_at_far_0_1", False, "Cross-dataset TAR @ FAR=0.1%"),
    ]
    if any(_safe_float(r.get("template_verification_eer")) is not None for r in primary_rows):
        plotted_metrics.append(("template_verification_eer", True, "Cross-dataset template verification EER"))
        plotted_metrics.append(("template_tar_at_far_0_1", False, "Cross-dataset template TAR @ FAR=0.1%"))

    matrix_payload = {}
    for metric_key, lower_is_better, title in plotted_metrics:
        matrix, row_labels, col_labels = _matrix_from_rows(primary_rows, metric_key)
        matrix_payload[metric_key] = {
            "rows": row_labels,
            "cols": col_labels,
            "values": matrix.tolist(),
            "lower_is_better": lower_is_better,
        }
        _plot_heatmap(
            matrix,
            row_labels,
            col_labels,
            title,
            plots_dir / f"{metric_key}_heatmap.png",
            lower_is_better=lower_is_better,
        )

    _plot_generalization_bar(generalization_rows, "verification_eer", plots_dir / "generalization_gap_verification_eer.png", "Same-dataset vs cross-dataset mean EER", lower_is_better=True)
    _plot_generalization_bar(generalization_rows, "rank1", plots_dir / "generalization_gap_rank1.png", "Same-dataset vs cross-dataset mean Rank-1", lower_is_better=False)

    report = {
        "status": "ok",
        "experiment_root": str(experiment_root),
        "config": str(Path(args.config).resolve()),
        "synthetic_baseline_config": str(Path(args.synthetic_baseline_config).resolve()) if args.synthetic_baseline_config else None,
        "protocol_preset": args.protocol_preset,
        "source_datasets": source_datasets,
        "target_datasets": target_datasets,
        "reuse_existing": bool(args.reuse_existing),
        "source_train_fp16": bool(args.source_train_fp16),
        "baseline_primary_model": baseline_primary_model,
        "raw_rows_csv": str(raw_rows_out),
        "primary_rows_csv": str(primary_out),
        "generalization_summary_csv": str(results_dir / "generalization_summary.csv"),
        "matrix_json": str(results_dir / "metric_matrices.json"),
        "plots_dir": str(plots_dir),
        "source_reports": source_reports,
        "baseline_report": baseline_report,
    }
    _write_json(results_dir / "metric_matrices.json", matrix_payload)
    _write_json(results_dir / "cross_dataset_transfer_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
