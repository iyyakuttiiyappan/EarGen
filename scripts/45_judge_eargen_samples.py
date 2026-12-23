#!/usr/bin/env python
"""Re-score EarGen evaluation samples with an independent identity judge.

The generator is conditioned on embeddings of the base encoder, so measuring
identity with the same encoder could reward encoder-specific shortcuts. This
script repeats the identity test of scripts/42_eval_eargen.py with a different
encoder (default: the verifier trained only on real images in
outputs/verifiers/real_131x24, which never saw the generator or its outputs).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import extract_embeddings  # noqa: E402
from models.encoder import load_encoder  # noqa: E402
from utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True, help="outputs/eargen_v1/eval/<tag>")
    ap.add_argument("--judge", default="outputs/verifiers/real_131x24/checkpoints/earid_encoder.pth")
    ap.add_argument("--data", default="outputs/eargen_v1/data")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ev = ROOT / args.eval_dir
    data = ROOT / args.data
    index = json.load(open(data / "index.json"))
    recs = index["records"]
    rows = json.load(open(ev / "rows.json"))
    ids = sorted({r["identity"] for r in rows})
    ho = {i: [data / r["path"] for r in recs if r["identity"] == i and r["split"] == "holdout"] for i in ids}

    cfg = load_config(ROOT / "configs/diffusion_img2img_realid_stage7strong_earvn.yaml")
    enc = load_encoder(str(ROOT / args.judge), cfg, device=args.device, backbone=cfg.encoder.backbone,
                       embedding_dim=int(cfg.encoder.embedding_dim))
    enc.eval()
    flat = [p for i in ids for p in ho[i]]
    lab = [i for i in ids for _ in ho[i]]
    he = F.normalize(extract_embeddings(flat, enc, 224, args.device), dim=1)
    lab = np.array(lab)
    protos = torch.stack([F.normalize(he[torch.from_numpy(lab == i)].mean(0), dim=0) for i in ids])
    k = {i: n for n, i in enumerate(ids)}

    ref = []
    for j in range(len(flat)):
        m = torch.from_numpy(lab == lab[j])
        m[j] = False
        p = protos.clone()
        p[k[lab[j]]] = F.normalize(he[m].mean(0), dim=0)
        ref.append(int((p @ he[j]).argmax()) == k[lab[j]])
    ge = F.normalize(extract_embeddings([ev / r["path"] for r in rows], enc, 224, args.device), dim=1)
    gen = [int((protos @ e).argmax()) == k[r["identity"]] for r, e in zip(rows, ge)]
    gen_cos = [float((he[torch.from_numpy(lab == r["identity"])] @ e).mean()) for r, e in zip(rows, ge)]
    ref_cos = []
    for j in range(len(flat)):
        m = torch.from_numpy(lab == lab[j])
        m[j] = False
        ref_cos.append(float((he[m] @ he[j]).mean()))
    out = {"judge": args.judge, "gen_rank1_vs_holdout": float(np.mean(gen)), "ref_real_holdout_rank1": float(np.mean(ref)),
           "gen_cos_holdout_same_id": float(np.mean(gen_cos)), "ref_real_cos_holdout_same_id": float(np.mean(ref_cos)),
           "chance_rank1": 1 / len(ids)}
    json.dump(out, open(ev / "judge_summary.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
