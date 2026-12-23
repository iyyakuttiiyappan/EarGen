#!/usr/bin/env python
"""Tabulate the EarGen verifier experiments (EER / Rank-1, %).

EarVN1 is the leak-free split (33 identities never used for training any model,
scripts/46); AMI, IITDelhi and UERC use the original external benchmark.
Writes outputs/eargen_v1/verifier_results.json.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = [
    ("paper_base", "Paper base encoder (22,361 real)", "outputs/earsynth_diffusion_img2img_realid_stage7strong", "identification_stage2"),
    ("paper_fusion", "Paper fusion, reported (real + rho=0.08)", "outputs/earsynth_diffusion_img2img_realid_stage7strong", "fusion_stage2_stage7"),
    ("real_131x24", "Real, 131 x 24", "outputs/verifiers/real_131x24", "identification_stage2"),
    ("gen_131x24", "EarGen, 131 x 24", "outputs/verifiers/gen_131x24", "identification_stage2"),
    ("real_131xall", "Real, 131 x all (16,073)", "outputs/verifiers/real_131xall", "identification_stage2"),
    ("gen_131x120", "EarGen, 131 x 120 (15,719)", "outputs/verifiers/gen_131x120", "identification_stage2"),
    ("real_plus_gen", "Real (16,073) + EarGen (15,719)", "outputs/verifiers/real_plus_gen", "identification_stage2"),
    ("newid_500x24", "EarGen new identities (13 x 24)", "outputs/verifiers/newid_500x24", "identification_stage2"),
    ("gen2_131x24", "EarGen v2 (clean enc.), 131 x 24", "outputs/verifiers/gen2_131x24", "identification_stage2"),
    ("gen2_131x120", "EarGen v2 (clean enc.), 131 x ~114", "outputs/verifiers/gen2_131x120", "identification_stage2"),
    ("real_plus_gen2", "Real (16,073) + EarGen v2", "outputs/verifiers/real_plus_gen2", "identification_stage2"),
]
DS = ["EarVN1", "AMI", "IITDelhi", "UERC"]


def load(p: Path, model: str) -> dict:
    return {r["dataset"]: r for r in csv.DictReader(open(p)) if r["model"] == model} if p.exists() else {}


def main() -> None:
    out = []
    for key, label, root, model in RUNS:
        full = load(ROOT / root / "external_benchmark/results/summary.csv", model)
        clean = load(ROOT / root / "external_benchmark_clean/results/summary.csv", model)
        src = {"EarVN1": clean.get("EarVN1"), **{d: full.get(d) for d in DS[1:]}}
        if any(v is None for v in src.values()):
            print("missing", key)
            continue
        rec = {"key": key, "label": label}
        for d in DS:
            rec[f"{d}_eer"] = round(100 * float(src[d]["verification_eer"]), 2)
            rec[f"{d}_teer"] = round(100 * float(src[d]["template_verification_eer"]), 2)
            rec[f"{d}_r1"] = round(100 * float(src[d]["rank1"]), 2)
        for m in ["eer", "teer", "r1"]:
            rec[f"mean_{m}"] = round(sum(rec[f"{d}_{m}"] for d in DS) / 4, 2)
        out.append(rec)
        print(f"{label:42s} EER " + " ".join(f"{rec[d + '_eer']:6.2f}" for d in DS)
              + f" | mean {rec['mean_eer']:6.2f}  R1 mean {rec['mean_r1']:6.2f}")
    json.dump(out, open(ROOT / "outputs/eargen_v1/verifier_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
