#!/usr/bin/env python
"""Figure 1 thumbnails. The figure itself is drawn in TikZ (fig_pipeline.tex in the
LaTeX sources); this exports the images it shows: a training image x and three
images of the subset S of one identity, four accepted EarGen samples of that
identity (from the filtered synthetic training set), and a noise tile.

Usage: python scripts/66_fig1_pipeline.py [--out DIR]   (default: outputs/figures/fig1)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "outputs/eargen_v2"
GEN = V2 / "gen_realid_131x120"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/figures/fig1"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    index = json.load(open(V2 / "data/index.json"))
    rows = json.load(open(V2 / "eval/step040000_g3/rows.json"))
    iid = sorted({r["identity"] for r in rows})[45]
    real = [V2 / "data" / r["path"] for r in index["records"] if r["identity"] == iid and r["split"] == "train"][:4]
    acc = [GEN / p for p in json.load(open(GEN / "manifest.json"))[iid][:4]]

    def save(p: Path, name: str) -> None:
        Image.open(p).convert("RGB").resize((192, 192), Image.Resampling.LANCZOS).save(out / name, quality=92)

    save(real[0], "x.jpg")
    for k in range(1, 4):
        save(real[k], f"s{k}.jpg")
    for k in range(4):
        save(acc[k], f"g{k}.jpg")
    a = (0.5 + 0.22 * np.random.default_rng(0).normal(0, 1, (24, 24, 1))).clip(0, 1).repeat(3, 2)
    Image.fromarray((a * 255).astype("uint8")).resize((192, 192), Image.Resampling.NEAREST).save(out / "noise.png")
    print("identity", iid, "->", out)


if __name__ == "__main__":
    main()
