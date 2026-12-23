#!/usr/bin/env python
"""How much of the full-to-ear-only drop in Table 2 is due to the mask itself?

The ear-only view of scripts/54 keeps a fixed central ellipse (semi-axes 0.30 and
0.42 of the image side). EarVN1.0 images are tight ear crops, so this ellipse cuts
the helix rim and often the lobe, and removes the ear's outline. Here the ellipse
is enlarged step by step (scale 1 = the Table 2 mask) and closed-set Rank-1 is
measured exactly as in scripts/54 (held-out real images with leave-one-out
prototypes, EarGen audit samples), for the clean encoder and the judge. The share
of the image kept by each mask is reported alongside.

Writes outputs/eargen_v2/eval/mask_size_sweep.json.
Usage: python scripts/71_mask_size_sweep.py
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
c = importlib.import_module("54_context_shortcut_test")
from evaluation.evaluate import extract_embeddings  # noqa: E402
from models.encoder import load_encoder  # noqa: E402
from utils.config import load_config  # noqa: E402

SCALES = [1.0, 1.2, 1.4, 1.6]
TMP = c.V2 / "eval/_mask_sweep"


def mask(scale: float) -> Image.Image:
    S = c.SIZE
    m = Image.new("L", (S, S), 0)
    a, b = 0.30 * S * scale, 0.42 * S * scale
    ImageDraw.Draw(m).ellipse([S / 2 - a, S / 2 - b, S / 2 + a, S / 2 + b], fill=255)
    return m


def main() -> None:
    index = json.load(open(c.V2 / "data/index.json"))
    rows = json.load(open(c.EVAL / "rows.json"))
    ids = sorted({r["identity"] for r in rows})
    k = {i: n for n, i in enumerate(ids)}
    real = [(c.V2 / "data" / r["path"], r["identity"]) for r in index["records"]
            if r["split"] == "holdout" and r["identity"] in k]
    gen = [(c.EVAL / r["path"], r["identity"]) for r in rows]
    lab_r = np.array([i for _, i in real])
    cfg = load_config(ROOT / "configs/diffusion_img2img_realid_stage7strong_earvn.yaml")

    paths, area = {}, {}
    for s in SCALES:
        m = mask(s)
        area[s] = float(np.asarray(m).mean() / 255)
        for tag, items in [("real", real), ("gen", gen)]:
            d = TMP / f"s{s:.1f}"
            d.mkdir(parents=True, exist_ok=True)
            out = []
            for j, (p, _) in enumerate(items):
                q = d / f"{tag}_{j:05d}.png"
                if not q.exists():
                    c.view(Image.open(p), "ear", m).save(q)
                out.append(q)
            paths[(s, tag)] = out

    results = {"scales": SCALES, "image_area_kept": area, "chance": 1 / len(ids)}
    for name, ckpt in c.ENCODERS.items():
        enc = load_encoder(str(ROOT / ckpt), cfg, device="cuda", backbone=cfg.encoder.backbone,
                           embedding_dim=int(cfg.encoder.embedding_dim)).eval()
        res = {}
        for s in SCALES:
            er = F.normalize(extract_embeddings(paths[(s, "real")], enc, 224, "cuda"), dim=1)
            eg = F.normalize(extract_embeddings(paths[(s, "gen")], enc, 224, "cuda"), dim=1)
            protos = torch.stack([F.normalize(er[torch.from_numpy(lab_r == i)].mean(0), dim=0) for i in ids])
            ref = []
            for j in range(len(real)):
                mm = torch.from_numpy(lab_r == lab_r[j])
                mm[j] = False
                p = protos.clone()
                p[k[lab_r[j]]] = F.normalize(er[mm].mean(0), dim=0)
                ref.append(int((p @ er[j]).argmax()) == k[lab_r[j]])
            g = [int((protos @ e).argmax()) == k[i] for e, (_, i) in zip(eg, gen)]
            res[f"{s:.1f}"] = {"real_rank1": float(np.mean(ref)), "gen_rank1": float(np.mean(g))}
            print(name, s, f"area={area[s]:.2f}", {a: round(b, 3) for a, b in res[f'{s:.1f}'].items()}, flush=True)
        results[name] = res
        del enc
        torch.cuda.empty_cache()
    json.dump(results, open(c.V2 / "eval/mask_size_sweep.json", "w"), indent=2)


if __name__ == "__main__":
    main()
