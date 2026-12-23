#!/usr/bin/env python
"""Does generated identity live in the ear or in the photo context?

The identity test of scripts/42 (closed-set Rank-1 among 131 identities, with
prototypes from held-out real images) is repeated on four views of every image:

  full     : the image as is
  ear      : only a central ellipse covering the ear (semi-axes 0.30 W x 0.42 H);
             everything outside is set to mid-gray (removes hair, background,
             glasses; jewellery worn on the ear stays)
  context  : the same ellipse set to mid-gray, the rest kept (ear removed)
  gray     : grayscale image (removes hair, skin and background colour)

Probes (held-out real images, or EarGen samples) and prototypes are transformed
in the same way. Real held-out images use leave-one-out prototypes. Reported for
the clean conditioning encoder and for the independent judge.

Writes outputs/eargen_v2/eval/context_shortcut.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import extract_embeddings  # noqa: E402
from models.encoder import load_encoder  # noqa: E402
from utils.config import load_config  # noqa: E402

V2 = ROOT / "outputs/eargen_v2"
EVAL = V2 / "eval/step040000_g3"
TMP = V2 / "eval/_context_views"
ENCODERS = {
    "clean_encoder": "outputs/verifiers/real_131xall/checkpoints/earid_encoder.pth",
    "independent_judge": "outputs/earsynth_diffusion_img2img_realid_stage7strong/checkpoints/earid_encoder.pth",
}
VIEWS = ["full", "ear", "context", "gray"]
SIZE = 256


def ellipse_mask() -> Image.Image:
    m = Image.new("L", (SIZE, SIZE), 0)
    a, b = 0.30 * SIZE, 0.42 * SIZE
    ImageDraw.Draw(m).ellipse([SIZE / 2 - a, SIZE / 2 - b, SIZE / 2 + a, SIZE / 2 + b], fill=255)
    return m


def view(img: Image.Image, kind: str, mask: Image.Image) -> Image.Image:
    img = img.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    if kind == "full":
        return img
    if kind == "gray":
        return img.convert("L").convert("RGB")
    gray = Image.new("RGB", (SIZE, SIZE), (128, 128, 128))
    keep = mask if kind == "ear" else Image.eval(mask, lambda v: 255 - v)
    return Image.composite(img, gray, keep)


def main() -> None:
    index = json.load(open(V2 / "data/index.json"))
    rows = json.load(open(EVAL / "rows.json"))
    ids = sorted({r["identity"] for r in rows})
    k = {i: n for n, i in enumerate(ids)}
    real = [(V2 / "data" / r["path"], r["identity"]) for r in index["records"] if r["split"] == "holdout" and r["identity"] in k]
    gen = [(EVAL / r["path"], r["identity"]) for r in rows]
    mask = ellipse_mask()

    paths = {}
    for v in VIEWS:
        (TMP / v).mkdir(parents=True, exist_ok=True)
        for tag, items in [("real", real), ("gen", gen)]:
            out = []
            for j, (p, _) in enumerate(items):
                q = TMP / v / f"{tag}_{j:05d}.png"
                if not q.exists():
                    view(Image.open(p), v, mask).save(q)
                out.append(q)
            paths[(v, tag)] = out

    cfg = load_config(ROOT / "configs/diffusion_img2img_realid_stage7strong_earvn.yaml")
    lab_r = np.array([i for _, i in real])
    lab_g = np.array([i for _, i in gen])
    results = {"chance": 1 / len(ids), "num_real": len(real), "num_gen": len(gen),
               "ellipse_semi_axes": [0.30, 0.42]}
    for name, ckpt in ENCODERS.items():
        enc = load_encoder(str(ROOT / ckpt), cfg, device="cuda", backbone=cfg.encoder.backbone,
                           embedding_dim=int(cfg.encoder.embedding_dim))
        enc.eval()
        res = {}
        for v in VIEWS:
            er = F.normalize(extract_embeddings(paths[(v, "real")], enc, 224, "cuda"), dim=1)
            eg = F.normalize(extract_embeddings(paths[(v, "gen")], enc, 224, "cuda"), dim=1)
            protos = torch.stack([F.normalize(er[torch.from_numpy(lab_r == i)].mean(0), dim=0) for i in ids])
            ref = []
            for j in range(len(real)):
                m = torch.from_numpy(lab_r == lab_r[j])
                m[j] = False
                p = protos.clone()
                p[k[lab_r[j]]] = F.normalize(er[m].mean(0), dim=0)
                ref.append(int((p @ er[j]).argmax()) == k[lab_r[j]])
            g = [int((protos @ e).argmax()) == k[i] for e, i in zip(eg, lab_g)]
            res[v] = {"real_rank1": float(np.mean(ref)), "gen_rank1": float(np.mean(g))}
            print(name, v, {a: round(b, 3) for a, b in res[v].items()}, flush=True)
        results[name] = res
        del enc
        torch.cuda.empty_cache()
    json.dump(results, open(V2 / "eval/context_shortcut.json", "w"), indent=2)


if __name__ == "__main__":
    main()
