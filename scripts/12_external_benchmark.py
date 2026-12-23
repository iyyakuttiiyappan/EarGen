#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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



def main():
    parser = argparse.ArgumentParser(description="Benchmark trained ear encoders on real external test datasets")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--stage2_ckpt", default=None, help="Optional explicit path to stage-2 identification checkpoint")
    parser.add_argument("--stage7_ckpt", default=None, help="Optional explicit path to stage-7 verification checkpoint")
    parser.add_argument("--output_root", default=None, help="Optional override for cfg.paths.output_root")
    parser.add_argument("--device", default=None, help="Optional benchmark device override, e.g. cpu or cuda")
    parser.add_argument("--embedding_batch_size", type=int, default=None, help="Optional batch size for external embedding extraction")
    parser.add_argument("--datasets", nargs="+", default=None, help="Optional subset of dataset keys to benchmark")
    parser.add_argument("--protocol_preset", default=None, help="Optional protocol preset: single_shot_strict, single_shot_quality, template_quality, latex_template_quality")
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


if __name__ == "__main__":
    main()
