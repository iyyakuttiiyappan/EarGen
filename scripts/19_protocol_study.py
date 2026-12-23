#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.external_benchmark import run_external_benchmark
from utils.config import load_config
from utils.paths import resolve_path


DEFAULT_PROTOCOLS = ["single_shot_strict", "template_quality"]
TARGET_MODELS = ["identification_stage2", "verification_stage7", "fusion_stage2_stage7"]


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



def _load_rows(csv_path: Path) -> List[Dict[str, str]]:
    with open(csv_path, "r", newline="") as f:
        return list(csv.DictReader(f))



def _safe_float(value, default=float("nan")):
    try:
        if value in (None, "", "None"):
            return default
        return float(value)
    except Exception:
        return default



def _plot_metric(compare_rows: List[Dict[str, object]], out_path: Path, metric: str, ylabel: str):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    protocols = sorted({str(r["protocol_preset"]) for r in compare_rows})
    datasets = sorted({str(r["dataset"]) for r in compare_rows})
    if not protocols or not datasets:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.8 / max(1, len(protocols))
    x = list(range(len(datasets)))
    for idx, protocol in enumerate(protocols):
        values = []
        for dataset in datasets:
            row = next((r for r in compare_rows if r["protocol_preset"] == protocol and r["dataset"] == dataset), None)
            values.append(float(row.get(metric, float("nan"))) if row else float("nan"))
        ax.bar([v + idx * width for v in x], values, width=width, label=protocol)
    ax.set_xticks([v + width * (len(protocols) - 1) / 2 for v in x])
    ax.set_xticklabels(datasets)
    ax.set_ylabel(ylabel)
    ax.set_title(f"Best-model {ylabel} by protocol")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)



def main():
    parser = argparse.ArgumentParser(description="Run a fixed-protocol external benchmark study")
    parser.add_argument("--config", default="configs/v21_protocol_study.yaml")
    parser.add_argument("--protocols", nargs="+", default=DEFAULT_PROTOCOLS)
    parser.add_argument("--embedding_batch_size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--stage2_ckpt", default=None)
    parser.add_argument("--stage7_ckpt", default=None)
    parser.add_argument("--output_root", default=None)
    args = parser.parse_args()

    reports = []
    protocol_rows: List[Dict[str, object]] = []

    for protocol in args.protocols:
        cfg = load_config(args.config)
        if args.output_root:
            _section_set(cfg.paths, "output_root", args.output_root)
        ext = _section_get(cfg, "external_benchmark", None)
        if ext is None:
            ext = {}
            _section_set(cfg, "external_benchmark", ext)
        if args.embedding_batch_size is not None:
            _section_set(ext, "embedding_batch_size", int(args.embedding_batch_size))
        if args.device:
            _section_set(ext, "device", args.device)
        if args.datasets:
            _section_set(ext, "dataset_keys", list(args.datasets))
        _section_set(ext, "protocol_preset", protocol)
        base_subdir = str(_section_get(ext, "output_subdir", "external_benchmark"))
        _section_set(ext, "output_subdir", f"{base_subdir}_{protocol}")

        models = dict(_section_get(ext, "models", {}) or {})
        if args.stage2_ckpt:
            models["identification_stage2"] = args.stage2_ckpt
        if args.stage7_ckpt:
            models["verification_stage7"] = args.stage7_ckpt
        if models:
            _section_set(ext, "models", models)

        report = run_external_benchmark(cfg)
        reports.append(report)
        for row in _load_rows(Path(report["summary_csv"])):
            row["protocol_preset"] = protocol
            protocol_rows.append(row)

    if not reports:
        raise SystemExit("No protocol runs completed")

    output_root = resolve_path(args.output_root) if args.output_root else resolve_path(load_config(args.config).paths.output_root)
    compare_root = output_root / "protocol_study"
    compare_root.mkdir(parents=True, exist_ok=True)
    results_dir = compare_root / "results"
    plots_dir = compare_root / "plots"
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    protocol_csv = results_dir / "protocol_compare.csv"
    fieldnames = list(protocol_rows[0].keys()) if protocol_rows else []
    with open(protocol_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(protocol_rows)

    best_rows: List[Dict[str, object]] = []
    for protocol in sorted({r["protocol_preset"] for r in protocol_rows}):
        for dataset in sorted({r["dataset"] for r in protocol_rows}):
            candidates = [r for r in protocol_rows if r["protocol_preset"] == protocol and r["dataset"] == dataset]
            if not candidates:
                continue
            best = min(candidates, key=lambda r: _safe_float(r.get("verification_eer"), 1e9))
            best_rows.append({
                "protocol_preset": protocol,
                "dataset": dataset,
                "best_model": best.get("model"),
                "best_verification_eer": _safe_float(best.get("verification_eer")),
                "best_rank1": _safe_float(best.get("rank1")),
            })

    with open(results_dir / "best_model_by_protocol.json", "w") as f:
        json.dump({"reports": reports, "best_rows": best_rows}, f, indent=2)

    _plot_metric(best_rows, plots_dir / "best_model_eer_by_protocol.png", "best_verification_eer", "Verification EER")
    _plot_metric(best_rows, plots_dir / "best_model_rank1_by_protocol.png", "best_rank1", "Identification Rank-1")

    print(json.dumps({
        "status": "ok",
        "protocols": args.protocols,
        "reports": reports,
        "protocol_compare_csv": str(protocol_csv),
        "best_model_json": str(results_dir / "best_model_by_protocol.json"),
        "plots_dir": str(plots_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
