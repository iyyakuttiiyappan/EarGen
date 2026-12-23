#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.external_benchmark import run_external_benchmark
from utils.config import load_config


def _section_get(section, key, default=None):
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


def _as_list(value: Any) -> list[float] | None:
    """Return value as a numeric list when possible."""
    if value is None:
        return None
    if isinstance(value, dict):
        return None
    if isinstance(value, (str, bytes)):
        return None
    try:
        out = [float(v) for v in value]
    except Exception:
        return None
    return out if out else None


def _iter_named_dicts(obj: Any, prefix: str = "") -> Iterable[tuple[str, dict[str, Any]]]:
    """Yield every dictionary in a nested benchmark report with a readable path name."""
    if isinstance(obj, dict):
        if obj:
            yield prefix or "report", obj
        for key, value in obj.items():
            child_prefix = f"{prefix}/{key}" if prefix else str(key)
            yield from _iter_named_dicts(value, child_prefix)
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            child_prefix = f"{prefix}/{i}" if prefix else str(i)
            yield from _iter_named_dicts(value, child_prefix)


def _find_curve(report: dict[str, Any], x_names: tuple[str, ...], y_names: tuple[str, ...]) -> list[tuple[str, list[float], list[float]]]:
    """Find curves such as FPR/TPR or FAR/TAR regardless of exact nesting."""
    curves: list[tuple[str, list[float], list[float]]] = []
    for name, dct in _iter_named_dicts(report):
        lower_map = {str(k).lower(): k for k in dct.keys()}
        x_key = next((lower_map[n] for n in x_names if n in lower_map), None)
        y_key = next((lower_map[n] for n in y_names if n in lower_map), None)
        if x_key is None or y_key is None:
            continue
        x = _as_list(dct.get(x_key))
        y = _as_list(dct.get(y_key))
        if x and y and len(x) == len(y) and len(x) >= 2:
            curves.append((name, x, y))
    return curves


def _clean_label(path_name: str) -> str:
    parts = [p for p in path_name.split("/") if p]
    # Prefer a compact label that usually contains dataset and model names.
    return " / ".join(parts[-3:]) if len(parts) > 3 else " / ".join(parts)


def _plot_curves(curves: list[tuple[str, list[float], list[float]]], xlabel: str, ylabel: str, title: str, output_path: Path, xscale_log: bool = False) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(9, 6))
    for name, x, y in curves:
        plt.plot(x, y, marker="o", linewidth=1.5, markersize=3, label=_clean_label(name))
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    if xscale_log and all(v > 0 for _, x, _ in curves for v in x):
        plt.xscale("log")
    plt.legend(fontsize=8, loc="best")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def _plot_scalar_bars(report: dict[str, Any], output_path: Path) -> bool:
    """Fallback: plot common scalar metrics when no curve arrays are present."""
    import matplotlib.pyplot as plt

    metric_names = {
        "auc", "roc_auc", "eer", "accuracy", "acc", "tar_at_far_1e-2", "tar_at_far_1e-3",
        "tar@far=0.01", "tar@far=0.001", "rank1", "rank_1", "top1", "top_1"
    }
    rows: list[tuple[str, str, float]] = []
    for name, dct in _iter_named_dicts(report):
        for key, value in dct.items():
            if str(key).lower() in metric_names and isinstance(value, (int, float)) and math.isfinite(float(value)):
                rows.append((_clean_label(name), str(key), float(value)))

    if not rows:
        return False

    # Keep the plot readable.
    rows = rows[:80]
    labels = [f"{label}\n{metric}" for label, metric, _ in rows]
    values = [value for _, _, value in rows]
    plt.figure(figsize=(max(10, 0.35 * len(rows)), 6))
    plt.bar(range(len(values)), values)
    plt.xticks(range(len(values)), labels, rotation=75, ha="right", fontsize=7)
    plt.ylabel("Metric value")
    plt.title("External benchmark scalar metrics")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    return True


def make_superimposed_plots(report: dict[str, Any], output_dir: Path) -> list[str]:
    """Create overlaid plots for all datasets/models found in the report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    roc_curves = _find_curve(
        report,
        x_names=("fpr", "false_positive_rate", "far"),
        y_names=("tpr", "true_positive_rate", "tar", "genuine_accept_rate"),
    )
    if roc_curves:
        path = output_dir / "superimposed_roc_far_tar.png"
        _plot_curves(roc_curves, "FPR / FAR", "TPR / TAR", "Synthetic-trained verification on real datasets", path, xscale_log=True)
        written.append(str(path))

    pr_curves = _find_curve(
        report,
        x_names=("recall",),
        y_names=("precision",),
    )
    if pr_curves:
        path = output_dir / "superimposed_precision_recall.png"
        _plot_curves(pr_curves, "Recall", "Precision", "Precision-recall comparison", path)
        written.append(str(path))

    det_curves = _find_curve(
        report,
        x_names=("far", "fpr", "false_accept_rate"),
        y_names=("frr", "fnr", "false_reject_rate"),
    )
    if det_curves:
        path = output_dir / "superimposed_det_far_frr.png"
        _plot_curves(det_curves, "FAR / FPR", "FRR / FNR", "DET comparison", path, xscale_log=True)
        written.append(str(path))

    if not written:
        path = output_dir / "benchmark_scalar_metrics.png"
        if _plot_scalar_bars(report, path):
            written.append(str(path))

    return written


def main():
    parser = argparse.ArgumentParser(description="Benchmark trained ear encoders on real external test datasets and plot combined results")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--stage2_ckpt", default=None, help="Optional explicit path to stage-2 identification checkpoint")
    parser.add_argument("--stage7_ckpt", default=None, help="Optional explicit path to stage-7 verification checkpoint")
    parser.add_argument("--output_root", default=None, help="Optional override for cfg.paths.output_root")
    parser.add_argument("--device", default=None, help="Optional benchmark device override, e.g. cpu or cuda")
    parser.add_argument("--embedding_batch_size", type=int, default=None, help="Optional batch size for external embedding extraction")
    parser.add_argument("--datasets", nargs="+", default=None, help="Dataset keys to benchmark, e.g. dataset1 dataset2 dataset3 dataset4")
    parser.add_argument("--protocol_preset", default=None, help="Optional protocol preset: single_shot_strict, single_shot_quality, template_quality, latex_template_quality")
    parser.add_argument("--plot_dir", default=None, help="Directory for JSON report and superimposed plots")
    parser.add_argument("--no_plots", action="store_true", help="Run benchmark only; do not create plots")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.output_root:
        _section_set(cfg.paths, "output_root", args.output_root)

    ext = _section_get(cfg, "external_benchmark", None)
    if ext is None:
        ext = {}
        _section_set(cfg, "external_benchmark", ext)

    if args.device:
        _section_set(ext, "device", args.device)
    if args.embedding_batch_size is not None:
        _section_set(ext, "embedding_batch_size", int(args.embedding_batch_size))
    if args.datasets:
        _section_set(ext, "dataset_keys", list(args.datasets))
    if args.protocol_preset:
        _section_set(ext, "protocol_preset", args.protocol_preset)

    models = dict(_section_get(ext, "models", {}) or {})
    if args.stage2_ckpt:
        models["identification_stage2"] = args.stage2_ckpt
    if args.stage7_ckpt:
        models["verification_stage7"] = args.stage7_ckpt
    if models:
        _section_set(ext, "models", models)

    report = run_external_benchmark(cfg)
    print(json.dumps(report, indent=2))

    if not args.no_plots:
        default_root = _section_get(_section_get(cfg, "paths", None), "output_root", "outputs")
        plot_dir = Path(args.plot_dir) if args.plot_dir else Path(default_root) / "external_benchmark_plots"
        report_path = plot_dir / "external_benchmark_report.json"
        plot_dir.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        written = make_superimposed_plots(report, plot_dir)
        if written:
            print("\nSaved report and comparison plot(s):")
            print(f"- {report_path}")
            for path in written:
                print(f"- {path}")
        else:
            print(f"\nSaved report to {report_path}, but no plottable curve or scalar metrics were found in the report.")


if __name__ == "__main__":
    main()
