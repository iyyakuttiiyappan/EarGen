#!/usr/bin/env python
"""
scripts/run_pipeline.py
End-to-end EarSynth-ID pipeline runner.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config
from utils.logger import get_logger
from utils.paths import ensure_run_dirs

logger = get_logger("pipeline")

STAGES = {
    1: ("Data preparation", "data.prepare", "prepare_dataset"),
    2: ("EarID encoder training", "training.train_encoder", "train_encoder"),
    3: ("Identity anchor sampling", "generation.anchors", "sample_identity_anchors"),
    4: ("EarDiff fine-tuning", "training.train_diffusion", "train_diffusion"),
    5: ("Synthetic generation", "generation.generate", "generate_synthetic_dataset"),
    6: ("Quality + privacy filter", "filtering.filter", "run_filter_pipeline"),
    7: ("Downstream evaluation", "evaluation.evaluate", "run_evaluation"),
    8: ("Plots + visualizations", "scripts.visualize", "generate_visualizations"),
    9: ("Export filtered dataset", "scripts.export_dataset", "export_dataset"),
}


def run_stage(stage_num: int, cfg):
    module = importlib.import_module(STAGES[stage_num][1])
    fn = getattr(module, STAGES[stage_num][2])
    if stage_num == 2:
        return fn(cfg, dp_enabled=bool(cfg.encoder.get("dp_enabled", False)))
    return fn(cfg)


def main():
    parser = argparse.ArgumentParser(description="EarSynth-ID end-to-end pipeline")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--start_stage", type=int, default=1, choices=range(1, 10))
    parser.add_argument("--end_stage", type=int, default=9, choices=range(1, 10))
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = ensure_run_dirs(cfg)

    logger.info("=" * 60)
    logger.info("EarSynth-ID Pipeline")
    logger.info(f"Config : {args.config}")
    logger.info(f"Stages : {args.start_stage} -> {args.end_stage}")
    logger.info("=" * 60)

    pipeline_report = {}
    pipeline_start = time.time()
    for stage_num in range(args.start_stage, args.end_stage + 1):
        stage_name = STAGES[stage_num][0]
        logger.info(f"\n{'-' * 50}")
        logger.info(f"Stage {stage_num}: {stage_name}")
        logger.info(f"{'-' * 50}")

        if args.dry_run:
            logger.info(f"[DRY RUN] Would execute: {STAGES[stage_num][1]}.{STAGES[stage_num][2]}")
            continue

        t0 = time.time()
        try:
            result = run_stage(stage_num, cfg)
            elapsed = time.time() - t0
            pipeline_report[f"stage_{stage_num}"] = {
                "name": stage_name,
                "status": "success",
                "elapsed_seconds": round(elapsed, 1),
                "result": str(result) if result is not None else None,
            }
            logger.info(f"Stage {stage_num} complete ({elapsed:.1f}s)")
        except Exception as exc:
            elapsed = time.time() - t0
            pipeline_report[f"stage_{stage_num}"] = {
                "name": stage_name,
                "status": "failed",
                "elapsed_seconds": round(elapsed, 1),
                "error": str(exc),
            }
            logger.error(f"Stage {stage_num} failed: {exc}")
            import traceback
            traceback.print_exc()
            break

    pipeline_report["total_elapsed_seconds"] = round(time.time() - pipeline_start, 1)
    report_path = dirs.logs / "pipeline_report.json"
    with open(report_path, "w") as f:
        json.dump(pipeline_report, f, indent=2)
    logger.info(f"Pipeline report saved to {report_path}")


if __name__ == "__main__":
    main()
