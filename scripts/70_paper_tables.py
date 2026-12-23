#!/usr/bin/env python
"""Print the verifier numbers of Tables 3, 4 and 6 of the paper from the run outputs.

Every verifier run (scripts/44 + scripts/46) writes
  outputs/verifiers/<run>/external_benchmark/results/summary.csv        (AMI, IITDelhi, UERC)
  outputs/verifiers/<run>/external_benchmark_clean/results/summary.csv  (leak-free EarVN1.0)
The reported row is model == "verification_stage7"; EER, template EER (T-EER) and
Rank-1 are averaged over the four datasets. "3 seeds" is mean +- sample std over the
runs <run>, <run>_s43, <run>_s44 (verifier seeds 42, 43, 44).

Usage: python scripts/70_paper_tables.py [--json out.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V = ROOT / "outputs/verifiers"
DS = ["EarVN1", "AMI", "IITDelhi", "UERC"]
MODEL = "verification_stage7"

TABLE3 = [  # Ear verifiers trained on real, generated, or combined data
    ("Real, 24/id", "real_131x24"),
    ("EarGen only, 24/id", "gen2_131x24"),
    ("Real, all", "real_131xall"),
    ("EarGen only, all", "gen2_131x120"),
    ("Real + EarGen", "real_plus_gen2"),
    ("Real, 72 epochs", "real_131xall_72ep"),
]
TABLE4 = [  # Controls
    ("Real, 5/id", "real_131x5"),
    ("  + EarGen", "real5_plus_gen2"),
    ("Real, 24/id", "real_131x24"),
    ("  + EarGen", "real24_plus_gen2"),
    ("  + DreamBooth-LoRA", "real24_plus_db"),
    ("Real, all", "real_131xall"),
    ("  + augmented (mild)", "real_plus_augmild"),
    ("  + Vec2Ear", "real_plus_v2e"),
    ("  + DreamBooth-LoRA", "real_plus_db"),
    ("  + EarGen", "real_plus_gen2"),
    ("  + EarGen, unfiltered", "real_plus_nofilt"),
]
TABLE6 = [  # Synthetic-only baselines
    *[(f"{g}, {s}", f"{k}_{r}") for g, k in [("IDiff-style", "idiff"), ("Vec2Ear", "vec2ear"),
                                             ("DreamBooth-LoRA", "dreambooth"), ("EarGen", None)]
      for s, r in [("R18 50x5", "50x5_r18"), ("R50 50x5", "50x5_r50"),
                   ("R50 131x24", "131x24"), ("R50 131x120", "131x120")] if k],
    ("EarGen, R18 50x5", "gen2_50x5_r18"), ("EarGen, R50 50x5", "gen2_50x5_r50"),
    ("EarGen, R50 131x24", "gen2_131x24"), ("EarGen, R50 131x120", "gen2_131x120"),
    ("Real, R50 131x24", "real_131x24"), ("Real, R50 131xall", "real_131xall"),
]


def load(run: str) -> dict | None:
    rows = {}
    for sub, keep in [("external_benchmark", DS[1:]), ("external_benchmark_clean", DS[:1])]:
        p = V / run / sub / "results/summary.csv"
        if not p.exists():
            return None
        for r in csv.DictReader(open(p)):
            if r["model"] == MODEL and r["dataset"] in keep:
                rows[r["dataset"]] = r
    if set(rows) != set(DS):
        return None
    pct = lambda key: {d: 100 * float(rows[d][key]) for d in DS}
    out = {"eer": pct("verification_eer"), "teer": pct("template_verification_eer"), "r1": pct("rank1")}
    for k in list(out):  # as in the paper: mean of the per-dataset values rounded to 2 decimals
        out["mean_" + k] = statistics.mean(round(v, 2) for v in out[k].values())
    return out


def seeds(run: str) -> tuple[float, float, int] | None:
    vals = [r["mean_eer"] for r in (load(run), load(run + "_s43"), load(run + "_s44")) if r]
    if len(vals) < 2:
        return None
    return statistics.mean(vals), statistics.stdev(vals), len(vals)


def show(title: str, table: list, with_seeds: bool = False) -> dict:
    print(f"\n{title}\n" + "-" * len(title))
    head = f"{'Training data':28s}" + "".join(f"{d:>9s}" for d in DS) + f"{'EER':>8s}{'T-EER':>8s}{'R1':>8s}"
    print(head + ("   3 seeds" if with_seeds else ""))
    res = {}
    for label, run in table:
        r = load(run)
        if r is None:
            print(f"{label:28s}  (missing: outputs/verifiers/{run})")
            continue
        line = f"{label:28s}" + "".join(f"{r['eer'][d]:9.2f}" for d in DS)
        line += f"{r['mean_eer']:8.2f}{r['mean_teer']:8.2f}{r['mean_r1']:8.2f}"
        s = seeds(run) if with_seeds else None
        if s:
            line += f"   {s[0]:.2f}+-{s[1]:.2f} (n={s[2]})"
        print(line)
        res[run] = {**r, "seeds": s}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="also write all numbers to this file")
    a = ap.parse_args()
    out = {"table3": show("Table 3: training data", TABLE3, with_seeds=True),
           "table4": show("Table 4: controls", TABLE4, with_seeds=True),
           "table6": show("Table 6: synthetic-only baselines", TABLE6, with_seeds=True)}
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
