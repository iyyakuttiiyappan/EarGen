#!/usr/bin/env python
"""Generate a filtered training set with EarGen (from pure noise).

Two modes:
  realid : identities = the 131 EarVN training identities; condition = the
           identity prototype (mean of its training embeddings).
  newid  : identities = new synthetic identities; condition = a Dirichlet mix of
           three random real prototypes plus noise, accepted only if it is not
           too close to any real prototype or to previously accepted synthetic
           identities (Vec2Face-style sampling of the identity space).

Every sample passes three filters, all measured with the real-data base encoder:
  identity : (realid) cos(sample, condition) >= tau_id and the condition beats
             every other real identity by >= tau_margin;
             (newid) self-consistency, as in IDiff-Face: the identity anchor is
             the centroid of the identity's first raw batch; a sample needs
             cos(sample, anchor) >= tau_id and must beat every real prototype and
             every earlier synthetic anchor by >= tau_margin; an identity whose
             anchor is closer than tau_real to a real prototype is dropped;
  novelty  : (realid) SSIM to the closest training image of that identity < 0.8;
             (newid) cos to every real prototype < tau_real;
  dedup    : pHash distance >= 4 to every accepted sample of the same identity.

Output: <out>/images/<identity>/*.jpg, manifest.json (identity -> relative paths
from <out>), conditions.npy, report.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import imagehash
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import extract_embeddings  # noqa: E402
from models.encoder import load_encoder  # noqa: E402
from utils.config import load_config  # noqa: E402

_spec = importlib.util.spec_from_file_location("eargen_eval", ROOT / "scripts/42_eval_eargen.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

RUN = ROOT / "outputs/earsynth_diffusion_img2img_realid_stage7strong"
# Baseline generators retrained under EarGen's conditions: --generator name -> (script, sampler class).
BASELINES = {
    "idiff": ("55_idiff_baseline.py", "IDiffGen"),
    "dreambooth": ("57_dreambooth_lora.py", "DreamBoothGen"),
    "vec2ear": ("58_vec2ear.py", "Vec2EarGen"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--generator", choices=["eargen", *BASELINES], default="eargen",
                    help="a baseline generator; see BASELINES")
    ap.add_argument("--mode", choices=["realid", "newid"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_ids", type=int, default=131)
    ap.add_argument("--per_id", type=int, default=24, help="accepted images wanted per identity")
    ap.add_argument("--max_tries", type=int, default=6, help="generation rounds per identity")
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--tau_id", type=float, default=0.25, help="10th pct of real held-out cos to own prototype")
    ap.add_argument("--tau_margin", type=float, default=0.0, help="81%% of real held-out images pass")
    ap.add_argument("--tau_real", type=float, default=0.57, help="newid: 90th pct of real proto-to-nearest-proto cos")
    ap.add_argument("--tau_syn", type=float, default=0.57, help="newid: same bound between synthetic identities")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="outputs/eargen_v1/data")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--encoder", default="outputs/earsynth_diffusion_img2img_realid_stage7strong/checkpoints/earid_encoder.pth",
                    help="identity encoder for filtering/auditing; use the one the generator was conditioned on")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = ROOT / args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    data = ROOT / args.data
    index = json.load(open(data / "index.json"))
    recs = index["records"]
    embs = torch.from_numpy(np.load(data / "embeddings.npy"))
    real_ids = index["identities"]
    tr = {i: [k for k, r in enumerate(recs) if r["identity"] == i and r["split"] == "train"] for i in real_ids}
    real_protos = torch.stack([F.normalize(embs[tr[i]].mean(0), dim=0) for i in real_ids])

    # Identity conditions.
    if args.mode == "realid":
        ids = real_ids[: args.num_ids]
        conds = real_protos[: args.num_ids]
    else:
        conds_l: list[torch.Tensor] = []
        tries = 0
        while len(conds_l) < args.num_ids and tries < 200000:
            tries += 1
            pick = rng.choice(len(real_ids), 3, replace=False)
            w = torch.from_numpy(rng.dirichlet([1.0, 1.0, 1.0])).float()
            c = F.normalize((w[:, None] * real_protos[pick]).sum(0) + 0.05 * torch.randn(512), dim=0)
            if float((real_protos @ c).max()) >= args.tau_real:
                continue
            if conds_l and float((torch.stack(conds_l) @ c).max()) >= args.tau_syn:
                continue
            conds_l.append(c)
        ids = [f"SYN{n:04d}" for n in range(len(conds_l))]
        conds = torch.stack(conds_l)
        print(f"sampled {len(ids)} new identities in {tries} tries")
    np.save(out / "conditions.npy", conds.numpy())

    if args.generator in BASELINES:
        script, cls = BASELINES[args.generator]
        _bspec = importlib.util.spec_from_file_location(f"{args.generator}_baseline", ROOT / "scripts" / script)
        B = importlib.util.module_from_spec(_bspec)
        _bspec.loader.exec_module(B)
        gen = getattr(B, cls)(ROOT / args.ckpt, args.device)
    else:
        gen = E.EarGen(ROOT / args.ckpt, args.device)
    cfg = load_config(ROOT / "configs/diffusion_img2img_realid_stage7strong_earvn.yaml")
    enc = load_encoder(str(ROOT / args.encoder), cfg, device=args.device,
                       backbone=cfg.encoder.backbone, embedding_dim=int(cfg.encoder.embedding_dim))
    enc.eval()
    gray = {}

    def closest_train_ssim(iid: str, img: Image.Image) -> float:
        q = np.asarray(img.convert("L").resize((64, 64)), dtype=np.float32).ravel()
        for k in tr[iid]:
            if k not in gray:
                gray[k] = np.asarray(Image.open(data / recs[k]["path"]).convert("L").resize((64, 64)),
                                     dtype=np.float32).ravel()
        best = min(tr[iid], key=lambda k: float(((gray[k] - q) ** 2).sum()))
        a = np.asarray(img.convert("RGB").resize((256, 256)))
        b = np.asarray(Image.open(data / recs[best]["path"]).convert("RGB").resize((256, 256)))
        return float(structural_similarity(a, b, channel_axis=2, data_range=255))

    manifest: dict[str, list[str]] = {}
    stats = {"raw": 0, "fail_identity": 0, "fail_margin": 0, "fail_novelty": 0, "fail_dup": 0, "accepted": 0}
    def embed(images):
        paths = []
        for j, im in enumerate(images):
            p = out / f"_tmp{j}.jpg"
            im.save(p, quality=95)
            paths.append(p)
        e = F.normalize(extract_embeddings(paths, enc, 224, args.device), dim=1)
        for p in paths:
            p.unlink()
        return e

    syn_anchors: list[torch.Tensor] = []
    stats["dropped_ids_close_to_real"] = 0
    for n, (iid, c) in enumerate(zip(ids, conds)):
        kept, hashes = [], []
        anchor = None
        for t in range(args.max_tries):
            if len(kept) >= args.per_id:
                break
            need = args.per_id - len(kept)
            raw_n = max(8, min(args.per_id, int(need * 1.5) + 4))
            imgs = []
            if hasattr(gen, "set_identity"):  # text-conditioned generators (DreamBooth)
                gen.set_identity(iid)
            for c0 in range(0, raw_n, 24):
                imgs += gen.sample(c.unsqueeze(0).repeat(min(24, raw_n - c0), 1), args.guidance, args.steps,
                                   seed=args.seed * 1000000 + n * 1000 + t * 50 + c0)
            embs_b = embed(imgs)
            if args.mode == "realid":
                own = real_ids.index(iid)
                bank = real_protos
                anchor = real_protos[own]
            else:
                if anchor is None:
                    anchor = F.normalize(embs_b.mean(0), dim=0)
                    if float((real_protos @ anchor).max()) >= args.tau_real:
                        stats["dropped_ids_close_to_real"] += 1
                        break
                bank = torch.cat([anchor[None], real_protos] + ([torch.stack(syn_anchors)] if syn_anchors else []))
                own = 0
            for im, e in zip(imgs, embs_b):
                stats["raw"] += 1
                if len(kept) >= args.per_id:
                    break
                s = bank @ e
                if float(s[own]) < args.tau_id:
                    stats["fail_identity"] += 1
                    continue
                others = torch.cat([s[:own], s[own + 1:]])
                if float(s[own] - others.max()) < args.tau_margin:
                    stats["fail_margin"] += 1
                    continue
                if args.mode == "realid" and closest_train_ssim(iid, im) >= 0.8:
                    stats["fail_novelty"] += 1
                    continue
                h = imagehash.phash(im)
                if any(h - x < 4 for x in hashes):
                    stats["fail_dup"] += 1
                    continue
                hashes.append(h)
                rel = f"images/{iid}/{len(kept):03d}.jpg"
                (out / "images" / iid).mkdir(exist_ok=True)
                im.save(out / rel, quality=95)
                kept.append(rel)
                stats["accepted"] += 1
        if kept:
            manifest[iid] = kept
            if args.mode == "newid":
                syn_anchors.append(anchor)
        if n % 10 == 0:
            print(f"{n + 1}/{len(ids)} {stats}", flush=True)
    json.dump(manifest, open(out / "manifest.json", "w"), indent=1)
    report = {"args": vars(args), "stats": stats, "num_ids": len(manifest),
              "num_images": sum(len(v) for v in manifest.values())}
    json.dump(report, open(out / "report.json", "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
