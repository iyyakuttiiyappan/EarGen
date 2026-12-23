#!/usr/bin/env python
"""Qualitative comparison of EarGen with the retrained baselines (Table 6).

For identities taken at fixed intervals of the identity list (among those that
every generator has samples for), shows two held-out real images and the first
two accepted samples of each generator, i.e. without selection.

Usage: python scripts/60_qualitative_baselines.py --out outputs/figures/baselines_qualitative.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GENS = [
    ("EarGen", "outputs/eargen_v2/gen_realid_131x120"),
    ("IDiff-style", "outputs/idiff_baseline/gen_realid_131x120"),
    ("Vec2Ear", "outputs/vec2ear_baseline/gen_realid_131x120"),
    ("DreamBooth-LoRA", "outputs/dreambooth_baseline/gen_realid_131x120"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_ids", type=int, default=4)
    ap.add_argument("--per", type=int, default=2)
    args = ap.parse_args()

    data = ROOT / "outputs/eargen_v2/data"
    index = json.load(open(data / "index.json"))
    holdout: dict[str, list[str]] = {}
    for r in index["records"]:
        if r["split"] == "holdout":
            holdout.setdefault(r["identity"], []).append(r["path"])
    mans = {n: json.load(open(ROOT / d / "manifest.json")) for n, d in GENS}
    common = [i for i in index["identities"]
              if all(len(m.get(i, [])) >= args.per for m in mans.values()) and len(holdout.get(i, [])) >= args.per]
    step = len(common) / args.num_ids
    ids = [common[int(k * step)] for k in range(args.num_ids)]

    cols = [("Real (held-out)", [[data / p for p in sorted(holdout[i])[: args.per]] for i in ids])]
    for n, d in GENS:
        cols.append((n, [[ROOT / d / p for p in mans[n][i][: args.per]] for i in ids]))

    nc = len(cols) * args.per
    cell = 0.72
    fig, axes = plt.subplots(len(ids), nc, figsize=(nc * cell, len(ids) * cell + 0.25),
                             gridspec_kw=dict(wspace=0.03, hspace=0.03))
    for c, (name, per_id) in enumerate(cols):
        for r, paths in enumerate(per_id):
            for k, p in enumerate(paths):
                ax = axes[r, c * args.per + k]
                ax.imshow(Image.open(p).convert("RGB").resize((256, 256), Image.BICUBIC))
                ax.set_xticks([])
                ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
        x = (axes[0, c * args.per].get_position().x0 + axes[0, c * args.per + args.per - 1].get_position().x1) / 2
        fig.text(x, axes[0, 0].get_position().y1 + 0.01, name, ha="center", va="bottom", fontsize=8)
    out = ROOT / args.out
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.01)
    print("identities:", ids)
    print("saved", out)


if __name__ == "__main__":
    main()
