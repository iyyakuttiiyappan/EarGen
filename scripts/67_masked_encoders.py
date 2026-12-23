#!/usr/bin/env python
"""Ear-only and context-only encoders (follow-up to scripts/54).

scripts/54 masks the images but uses encoders trained on full images, so the
masked views are out of distribution and only relative comparisons are valid.
Here an encoder is TRAINED on each masked view, with the recipe and training
images of the clean encoder (outputs/verifiers/real_131xall), so each view is
evaluated in distribution:

  build : writes ear-only and context-only copies of the 16,073 real training
          images (same ellipse as scripts/54) and their training manifests;
  eval  : closed-set Rank-1 among the 131 identities, prototypes from held-out
          real images of the same view (leave-one-out for real probes), for
          held-out real images and EarGen audit samples; also the full-image
          clean encoder on full images as the reference.

Usage:
  python scripts/67_masked_encoders.py build
  (train: bash scripts/68_run_masked_encoders.sh)
  python scripts/67_masked_encoders.py eval
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "outputs/masked_encoders"
V2 = ROOT / "outputs/eargen_v2"
EVAL = V2 / "eval/step040000_g3"
VIEWS = ["ear", "context"]


def _ctx():
    import importlib
    return importlib.import_module("54_context_shortcut_test")


def build() -> None:
    c = _ctx()
    mask = c.ellipse_mask()
    real = json.load(open(ROOT / "outputs/verifiers/real_131xall/manifests/train_manifest.json"))
    for v in VIEWS:
        man = {}
        for k, paths in real.items():
            d = OUT / "images" / v / k
            d.mkdir(parents=True, exist_ok=True)
            for j, p in enumerate(paths):
                q = d / f"{j:04d}.png"
                if not q.exists():
                    c.view(Image.open(p), v, mask).save(q)
                man.setdefault(k, []).append(str(q))
        json.dump(man, open(OUT / f"manifest_{v}.json", "w"), indent=1)
        print(v, len(man), "identities", sum(map(len, man.values())), "images")


def evaluate() -> None:
    from evaluation.evaluate import extract_embeddings
    from models.encoder import load_encoder
    from utils.config import load_config

    c = _ctx()
    index = json.load(open(V2 / "data/index.json"))
    rows = json.load(open(EVAL / "rows.json"))
    ids = sorted({r["identity"] for r in rows})
    kix = {i: n for n, i in enumerate(ids)}
    real = [(V2 / "data" / r["path"], r["identity"]) for r in index["records"]
            if r["split"] == "holdout" and r["identity"] in kix]
    gen = [(EVAL / r["path"], r["identity"]) for r in rows]
    lab_r = np.array([i for _, i in real])
    tmp = V2 / "eval/_context_views"  # views written by scripts/54
    cfg = load_config(ROOT / "configs/diffusion_img2img_realid_stage7strong_earvn.yaml")

    def paths(v, tag, items):
        out = []
        for j, (p, _) in enumerate(items):
            q = tmp / v / f"{tag}_{j:05d}.png"
            if not q.exists():
                q.parent.mkdir(parents=True, exist_ok=True)
                c.view(Image.open(p), v, c.ellipse_mask()).save(q)
            out.append(q)
        return out

    runs = {"full": "outputs/verifiers/real_131xall/checkpoints/earid_encoder.pth",
            "ear": "outputs/verifiers/masked_ear/checkpoints/earid_encoder.pth",
            "context": "outputs/verifiers/masked_context/checkpoints/earid_encoder.pth"}
    import os
    for v in ("ear", "context"):  # e.g. MASKED_CONTEXT=masked_context_s43 after a collapsed run
        runs[v] = f"outputs/verifiers/{os.environ.get('MASKED_' + v.upper(), 'masked_' + v)}/checkpoints/earid_encoder.pth"
    results = {"chance": 1 / len(ids), "num_real": len(real), "num_gen": len(gen)}
    for v, ckpt in runs.items():
        enc = load_encoder(str(ROOT / ckpt), cfg, device="cuda", backbone=cfg.encoder.backbone,
                           embedding_dim=int(cfg.encoder.embedding_dim)).eval()
        er = F.normalize(extract_embeddings(paths(v, "real", real), enc, 224, "cuda"), dim=1)
        eg = F.normalize(extract_embeddings(paths(v, "gen", gen), enc, 224, "cuda"), dim=1)
        protos = torch.stack([F.normalize(er[torch.from_numpy(lab_r == i)].mean(0), dim=0) for i in ids])
        ref = []
        for j in range(len(real)):
            m = torch.from_numpy(lab_r == lab_r[j])
            m[j] = False
            p = protos.clone()
            p[kix[lab_r[j]]] = F.normalize(er[m].mean(0), dim=0)
            ref.append(int((p @ er[j]).argmax()) == kix[lab_r[j]])
        g = [int((protos @ e).argmax()) == kix[i] for e, (_, i) in zip(eg, gen)]
        results[v] = {"real_rank1": float(np.mean(ref)), "gen_rank1": float(np.mean(g))}
        print(v, {a: round(b, 4) for a, b in results[v].items()}, flush=True)
        del enc
        torch.cuda.empty_cache()
    results["checkpoints"] = runs
    json.dump(results, open(OUT / "masked_encoders.json", "w"), indent=2)


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()
