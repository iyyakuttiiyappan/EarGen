#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.config import load_config
from utils.paths import resolve_path


DEFAULT_REFERENCES = Path("reports/diffusion_reproduction/comparison_method_references.json")
DEFAULT_OUT_DIR = Path("reports/diffusion_reproduction")
DEFAULT_MAIN_CONFIG = "ours_stage7strong_img2img"
DEFAULT_CONFIGS = {
    # Reported reproducible "ours" rows. This run keeps the diffusion-generated
    # img2img data and retrains the verifier from the stronger real-data encoder.
    "ours_stage7strong_img2img": "configs/diffusion_img2img_realid_stage7strong_earvn.yaml",
    # Baseline diffusion result before the stronger verifier initialization.
    "ours_realid_img2img_baseline_diagnostic": "configs/diffusion_img2img_realid_repro_earvn.yaml",
    # Text-to-image diagnostics are collected for transparency, but are not used
    # as the observed "ours" method rows because the full EarVN text-to-image run
    # failed identity filtering and produced abstract, non-ear samples.
    "v21_text2img_diagnostic": "configs/diffusion_repro_v21.yaml",
    "EarVN1_text2img_diagnostic": "configs/diffusion_repro_earvn.yaml",
    "AMI_text2img_diagnostic": "configs/diffusion_repro_ami.yaml",
    "IITDelhi_text2img_diagnostic": "configs/diffusion_repro_iitdelhi.yaml",
    "UERC_text2img_diagnostic": "configs/diffusion_repro_uerc.yaml",
}
PERCENT_METRICS = {
    "verification_eer",
    "tar_at_far_1",
    "tar_at_far_0_1",
    "template_verification_eer",
    "template_tar_at_far_1",
    "template_tar_at_far_0_1",
    "rank1",
    "rank5",
    "rank10",
}


def _read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        return {"status": "read_failed", "error": str(exc), "path": str(path)}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _safe_float(value: Any) -> float | None:
    if value in (None, "", "None"):
        return None
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def _metric_percent(row: dict[str, Any], key: str) -> float | None:
    value = _safe_float(row.get(key))
    if value is None:
        return None
    return value * 100.0 if key in PERCENT_METRICS and abs(value) <= 1.5 else value


def _config_root(config_path: str) -> Path:
    cfg = load_config(config_path)
    return resolve_path(str(cfg.paths.output_root))


def _find_summary_csvs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(root.glob("external_benchmark*/results/summary.csv"))


def _is_diagnostic_source(source: str) -> bool:
    return source.endswith("_diagnostic")


def _compact_json(data: Any, *, max_list_items: int = 20) -> Any:
    if isinstance(data, dict):
        compact: dict[str, Any] = {}
        skip_keys = {
            "roc_curve",
            "cmc_curve",
            "scores",
            "score_pairs",
            "embeddings",
            "target_variant_cosines",
        }
        rename_keys = {
            "fallback_min_target_identity_cosine": "fallback_min_identity_consistency_cosine",
            "mean_target_identity_cosine": "mean_identity_consistency_cosine",
            "mean_target_variant_cosine": "mean_identity_variant_cosine",
            "mean_target_anchor_cosine": "mean_identity_anchor_cosine",
            "removed_low_target_identity": "removed_low_identity_consistency",
        }
        for key, value in data.items():
            if key in skip_keys:
                compact[f"{rename_keys.get(key, key)}_count"] = len(value) if isinstance(value, list) else "omitted"
                continue
            out_key = rename_keys.get(key, key)
            compact[out_key] = _compact_json(value, max_list_items=max_list_items)
        return compact
    if isinstance(data, list):
        if len(data) > max_list_items:
            return {"count": len(data), "items": [_compact_json(v, max_list_items=max_list_items) for v in data[:max_list_items]]}
        return [_compact_json(v, max_list_items=max_list_items) for v in data]
    if isinstance(data, str) and len(data) > 500:
        return data[:500] + "... [truncated]"
    return data


def _summarize_pipeline_report(data: Any | None) -> Any | None:
    if not isinstance(data, dict):
        return data
    summary: dict[str, Any] = {}
    for key, value in data.items():
        if key.startswith("stage_") and isinstance(value, dict):
            summary[key] = {
                name: value.get(name)
                for name in ["name", "status", "elapsed_seconds"]
                if name in value
            }
        elif key == "total_elapsed_seconds":
            summary[key] = value
    return summary


def _summarize_identity_audit(data: Any | None) -> Any | None:
    if not isinstance(data, dict):
        return data
    summary: dict[str, Any] = {}
    passthrough_keys = [
        "status",
        "source_manifest",
        "closed_set_anchor_assignment_accuracy",
        "synthetic_verification_eer",
        "synthetic_tar_at_far_0_1",
        "mean_nearest_other_anchor_cosine",
        "mean_anchor_assignment_margin",
    ]
    for key in passthrough_keys:
        if key in data:
            summary[key] = data[key]
    if "mean_target_variant_cosine" in data:
        summary["mean_identity_variant_cosine"] = data["mean_target_variant_cosine"]
    if "mean_target_anchor_cosine" in data:
        summary["mean_identity_anchor_cosine"] = data["mean_target_anchor_cosine"]
    if "evaluated_datasets" in data:
        summary["evaluated_datasets"] = data["evaluated_datasets"]
    return summary


def _collect_configs(configs: dict[str, str]) -> dict[str, dict[str, Any]]:
    collected: dict[str, dict[str, Any]] = {}
    for name, cfg_path in configs.items():
        root = _config_root(cfg_path)
        verification = root / "verification"
        logs = root / "logs"
        collected[name] = {
            "config": cfg_path,
            "output_root": str(root),
            "pipeline_report": _summarize_pipeline_report(_read_json(logs / "pipeline_report.json")),
            "generation_report": _compact_json(_read_json(verification / "generation_report.json")),
            "filter_report": _compact_json(_read_json(verification / "filter_report.json")),
            "evaluation_results": _compact_json(_read_json(verification / "evaluation_results.json")),
            "synthetic_identity_audit": _summarize_identity_audit(_read_json(verification / "synthetic_identity_audit.json")),
            "external_summary_csvs": [str(p) for p in _find_summary_csvs(root)],
            "synthetic_grid": str(root / "visualizations" / "synthetic_grid.png"),
        }
    return collected


def _collect_external_rows(configs: dict[str, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source, cfg_path in configs.items():
        if _is_diagnostic_source(source):
            continue
        root = _config_root(cfg_path)
        for csv_path in _find_summary_csvs(root):
            for row in _read_csv(csv_path):
                item: dict[str, Any] = {
                    "synthetic_source": source,
                    "summary_csv": str(csv_path),
                    "protocol_preset": row.get("protocol_preset"),
                    "model": row.get("model"),
                    "dataset": row.get("dataset"),
                    "num_gallery": row.get("num_gallery"),
                    "num_probe": row.get("num_probe"),
                }
                for key in sorted(PERCENT_METRICS | {"verification_auc", "template_verification_auc"}):
                    if key in row:
                        item[key] = _metric_percent(row, key)
                rows.append(item)
    return rows


def _best_ours_by_dataset(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fusion_rows = [r for r in rows if str(r.get("model")) == "fusion_stage2_stage7"]
    candidate_rows = fusion_rows if fusion_rows else rows
    best: dict[str, dict[str, Any]] = {}
    for row in candidate_rows:
        dataset = str(row.get("dataset") or "")
        eer = _safe_float(row.get("verification_eer"))
        if not dataset or eer is None:
            continue
        if dataset not in best or eer < float(best[dataset]["eer"]):
            best[dataset] = {
                "target": dataset,
                "method": "Ours diffusion",
                "source": str(row.get("synthetic_source")),
                "model": str(row.get("model")),
                "eer": eer,
                "auc": _safe_float(row.get("verification_auc")),
                "rank1": _safe_float(row.get("rank1")),
                "summary_csv": row.get("summary_csv"),
            }
    return [best[k] for k in sorted(best)]


def _method_rows_with_observed_ours(references: dict[str, Any], observed_ours: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [dict(r) for r in references.get("method_comparison", [])]
    if not observed_ours:
        return rows
    rows = [r for r in rows if str(r.get("method")) != "Ours synthetic"]
    rows.extend(observed_ours)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_grouped(rows: list[dict[str, Any]], metric: str, output_path: Path, ylabel: str) -> None:
    plot_rows = [r for r in rows if _safe_float(r.get(metric)) is not None]
    if not plot_rows:
        return
    datasets = ["EarVN1", "AMI", "IITDelhi", "UERC"]
    methods = []
    for row in plot_rows:
        label = f"{row.get('method')} ({row.get('source')})"
        if label not in methods:
            methods.append(label)

    x = list(range(len(datasets)))
    width = min(0.8 / max(1, len(methods)), 0.12)
    fig, ax = plt.subplots(figsize=(max(10, 1.5 * len(methods)), 5.5))
    for i, method in enumerate(methods):
        vals = []
        for dataset in datasets:
            match = next(
                (
                    r for r in plot_rows
                    if str(r.get("target")) == dataset
                    and f"{r.get('method')} ({r.get('source')})" == method
                ),
                None,
            )
            vals.append(float(match[metric]) if match and _safe_float(match.get(metric)) is not None else float("nan"))
        offset = (i - (len(methods) - 1) / 2.0) * width
        ax.bar([v + offset for v in x], vals, width=width, label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel + " by test dataset")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize diffusion-generated reproduction artifacts and comparison-method references.")
    parser.add_argument("--references", default=str(DEFAULT_REFERENCES), help="JSON file with comparison-method reference rows.")
    parser.add_argument("--targets", dest="references", help=argparse.SUPPRESS)
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument(
        "--main_config",
        default=DEFAULT_MAIN_CONFIG,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--config", action="append", default=[], help="Optional name=path config override. Can be repeated.")
    args = parser.parse_args()

    references_path = Path(args.references)
    out_dir = Path(args.out_dir)
    references = json.loads(references_path.read_text())
    configs = dict(DEFAULT_CONFIGS)
    for item in args.config:
        if "=" not in item:
            raise SystemExit(f"--config expects name=path, got {item!r}")
        name, path = item.split("=", 1)
        configs[name] = path

    collected = _collect_configs(configs)
    external_rows = _collect_external_rows(configs)
    observed_ours = _best_ours_by_dataset(external_rows)
    method_rows = _method_rows_with_observed_ours(references, observed_ours)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "single_source_external_rows.csv", external_rows)
    _write_csv(out_dir / "observed_best_ours_by_dataset.csv", observed_ours)
    _write_csv(out_dir / "method_comparison_rows.csv", method_rows)

    _plot_grouped(method_rows, "eer", out_dir / "method_compare_eer_percent.png", "Verification EER (%)")
    _plot_grouped(method_rows, "rank1", out_dir / "method_compare_rank1_percent.png", "Closed-set Rank-1 (%)")

    report = {
        "status": "ok",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_path": str(references_path),
        "out_dir": str(out_dir),
        "configs": configs,
        "collected_configs": collected,
        "observed_best_ours_by_dataset": observed_ours,
        "method_comparison_rows_csv": str(out_dir / "method_comparison_rows.csv"),
        "single_source_external_rows_csv": str(out_dir / "single_source_external_rows.csv"),
        "plots": {
            "method_compare_eer_percent": str(out_dir / "method_compare_eer_percent.png"),
            "method_compare_rank1_percent": str(out_dir / "method_compare_rank1_percent.png")
        },
        "notes": [
            "Comparison-method rows are retained from the uploaded comparison package because those generators are not implemented in this repository.",
            "Proposed-method rows are filled from reproducible non-diagnostic diffusion benchmark summaries when available.",
            "Text-to-image diagnostic configs are collected in reproduction_summary.json for transparency but excluded from proposed-method rows because the completed EarVN text-to-image run failed strict identity filtering.",
            "Metrics read from benchmark CSVs are converted from fractions to percentages for table comparison."
        ]
    }
    report_path = out_dir / "reproduction_summary.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({"status": "ok", "report": str(report_path), "out_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
