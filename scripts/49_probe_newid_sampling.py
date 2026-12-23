#!/usr/bin/env python
"""Compare ways of sampling new-identity conditions for EarGen.

For each scheme, 30 conditions x 12 samples are generated; reported: fraction of
identities whose sample centroid lies within tau_real (0.57) of a real prototype
(collapse onto a real person), within-identity vs. between-identity cosine, and
the synthetic verification EER among the kept identities.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("e", ROOT / "scripts/42_eval_eargen.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
from evaluation.evaluate import compute_eer, extract_embeddings  # noqa: E402
from models.encoder import load_encoder  # noqa: E402
from utils.config import load_config  # noqa: E402

CKPT = sys.argv[1] if len(sys.argv) > 1 else "outputs/eargen_v1/model/step040000"
N_IDS, PER, TAU = 30, 12, 0.57
d = ROOT / "outputs/eargen_v1/data"
idx = json.load(open(d / "index.json"))
Em = torch.from_numpy(np.load(d / "embeddings.npy"))
R, ids = idx["records"], idx["identities"]
P = torch.stack([F.normalize(Em[[k for k, r in enumerate(R) if r["identity"] == i and r["split"] == "train"]].mean(0), dim=0) for i in ids])
rng = np.random.default_rng(7)
mu = P.mean(0)


def scheme(name: str) -> torch.Tensor:
    if name == "dirichlet3":
        p = rng.choice(len(ids), 3, replace=False); w = torch.from_numpy(rng.dirichlet([1, 1, 1])).float()
        return F.normalize((w[:, None] * P[p]).sum(0) + 0.05 * torch.randn(512), dim=0)
    if name == "equal5":
        p = rng.choice(len(ids), 5, replace=False)
        return F.normalize(P[p].mean(0) + 0.05 * torch.randn(512), dim=0)
    if name == "gaussian_fit":  # Gaussian fitted to the real prototypes
        c = mu + torch.from_numpy(rng.multivariate_normal(np.zeros(512), np.cov((P - mu).numpy().T) + 1e-6 * np.eye(512))).float()
        return F.normalize(c, dim=0)
    if name == "extrapolate":  # move away from a prototype's nearest neighbour
        a, b = rng.choice(len(ids), 2, replace=False)
        return F.normalize(P[a] + 0.6 * (P[a] - P[b]) + 0.05 * torch.randn(512), dim=0)
    raise ValueError(name)


gen = E.EarGen(ROOT / CKPT)
cfg = load_config(ROOT / "configs/diffusion_img2img_realid_stage7strong_earvn.yaml")
enc = load_encoder(str(ROOT / "outputs/earsynth_diffusion_img2img_realid_stage7strong/checkpoints/earid_encoder.pth"), cfg,
                   device="cuda", backbone=cfg.encoder.backbone, embedding_dim=int(cfg.encoder.embedding_dim))
enc.eval()
tmp = ROOT / "outputs/eargen_v1/_probe"
tmp.mkdir(exist_ok=True)
res = {}
for name in ["dirichlet3", "equal5", "gaussian_fit", "extrapolate"]:
    conds = [scheme(name) for _ in range(N_IDS)]
    paths, lab = [], []
    for n, c in enumerate(conds):
        for s, im in enumerate(gen.sample(c[None].repeat(PER, 1), 3.0, 30, seed=n)):
            p = tmp / f"{name}_{n}_{s}.jpg"; im.save(p); paths.append(p); lab.append(n)
    e = F.normalize(extract_embeddings(paths, enc, 224, "cuda"), dim=1); L = np.array(lab)
    cents = torch.stack([F.normalize(e[L == n].mean(0), dim=0) for n in range(N_IDS)])
    near = (cents @ P.T).max(1).values
    keep = (near < TAU).numpy()
    S = (e @ e.T).numpy(); iu = np.triu_indices(len(L), 1); same = L[iu[0]] == L[iu[1]]
    ok = keep[L[iu[0]]] & keep[L[iu[1]]]
    eer = float(compute_eer(same[ok].astype(int), S[iu][ok])[0]) if ok.any() and same[ok].any() else float("nan")
    res[name] = {"collapse_rate": float(1 - keep.mean()), "centroid_max_cos_real": float(near.mean()),
                 "cond_max_cos_real": float(np.mean([float((P @ c).max()) for c in conds])),
                 "intra_cos": float(S[iu][same].mean()), "inter_cos": float(S[iu][~same].mean()),
                 "synthetic_eer_kept": eer}
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open(ROOT / "outputs/eargen_v1/newid_sampling_probe.json", "w"), indent=2)
