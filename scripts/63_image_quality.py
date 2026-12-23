#!/usr/bin/env python
"""Image quality, identity, and diversity of every generator's accepted samples.

For EarGen, the retrained baselines, and (if present) EarGen without the identity
filter, and for held-out real images as a reference:
  * FID and KID (torch-fidelity, Inception-v3) against the 16,073 real training
    images, each on a fixed random subset of N images (default 1,500, below the
    1,572 held-out real images and the 2,757 IDiff-style samples) so that the
    sample-size bias of FID is the same for all rows;
  * identity Rank-1 among the 131 identities under the independent judge
    (prototypes from held-out real images, as in Table 2), on the first four
    accepted samples per identity; real reference: leave-one-out held-out images;
  * diversity: mean pairwise cosine similarity of judge embeddings between images
    of the same identity (lower = more varied), on the same images.

Usage: python scripts/63_image_quality.py --out outputs/extra_controls/image_quality.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import extract_embeddings  # noqa: E402
from models.encoder import load_encoder  # noqa: E402
from utils.config import load_config  # noqa: E402

GENS = {
    "EarGen": "outputs/eargen_v2/gen_realid_131x120",
    "EarGen, no identity filter": "outputs/eargen_nofilter/gen_realid_131x120",
    "IDiff-style": "outputs/idiff_baseline/gen_realid_131x120",
    "Vec2Ear": "outputs/vec2ear_baseline/gen_realid_131x120",
    "DreamBooth-LoRA": "outputs/dreambooth_baseline/gen_realid_131x120",
}
JUDGE = "outputs/earsynth_diffusion_img2img_realid_stage7strong/checkpoints/earid_encoder.pth"


class Images(torch.utils.data.Dataset):
    def __init__(self, paths: list[Path]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        a = np.asarray(Image.open(self.paths[i]).convert("RGB").resize((256, 256), Image.BICUBIC))
        return torch.from_numpy(a).permute(2, 0, 1).contiguous()


def main() -> None:
    import torch_fidelity

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    rng = random.Random(0)

    data = ROOT / "outputs/eargen_v2/data"
    index = json.load(open(data / "index.json"))
    ids = index["identities"]
    train = [data / r["path"] for r in index["records"] if r["split"] == "train"]
    ho = {i: [] for i in ids}
    for r in index["records"]:
        if r["split"] == "holdout":
            ho[r["identity"]].append(data / r["path"])

    sets: dict[str, dict[str, list[Path]]] = {"Real (held-out)": ho}
    for name, d in GENS.items():
        if (ROOT / d / "manifest.json").exists():
            m = json.load(open(ROOT / d / "manifest.json"))
            sets[name] = {k: [ROOT / d / p for p in v] for k, v in m.items()}

    cfg = load_config(ROOT / "configs/diffusion_img2img_realid_stage7strong_earvn.yaml")
    enc = load_encoder(str(ROOT / JUDGE), cfg, device=args.device, backbone=cfg.encoder.backbone,
                       embedding_dim=int(cfg.encoder.embedding_dim)).eval()
    flat = [p for i in ids for p in ho[i]]
    lab = np.array([i for i in ids for _ in ho[i]])
    he = F.normalize(extract_embeddings(flat, enc, 224, args.device), dim=1)
    protos = torch.stack([F.normalize(he[torch.from_numpy(lab == i)].mean(0), dim=0) for i in ids])
    kix = {i: n for n, i in enumerate(ids)}

    ref = rng.sample(train, 5000)  # one fixed reference subset for every row
    results = {}
    for name, s in sets.items():
        res: dict = {"num_ids": len(s), "num_images": sum(map(len, s.values()))}
        # Identity and diversity under the judge, four images per identity.
        sel = {k: v[:4] for k, v in s.items() if v}
        if name == "Real (held-out)":
            hits, sims = [], []
            for j in range(len(flat)):
                m = torch.from_numpy(lab == lab[j])
                m[j] = False
                p = protos.clone()
                p[kix[lab[j]]] = F.normalize(he[m].mean(0), dim=0)
                hits.append(int((p @ he[j]).argmax()) == kix[lab[j]])
            for k in ids:
                e = he[torch.from_numpy(lab == k)][:4]
                sims.append(float((e @ e.T)[~torch.eye(len(e), dtype=bool)].mean()))
        else:
            ps = [p for k in sel for p in sel[k]]
            ge = F.normalize(extract_embeddings(ps, enc, 224, args.device), dim=1)
            lk = [k for k in sel for _ in sel[k]]
            hits = [int((protos @ e).argmax()) == kix[k] for k, e in zip(lk, ge)]
            sims, o = [], 0
            for k in sel:
                e = ge[o:o + len(sel[k])]
                o += len(sel[k])
                if len(e) > 1:
                    sims.append(float((e @ e.T)[~torch.eye(len(e), dtype=bool)].mean()))
        res["judge_rank1"] = float(np.mean(hits))
        res["intra_id_cos"] = float(np.mean(sims))
        # FID / KID on a fixed-size random subset.
        allp = [p for v in s.values() for p in v]
        sub = rng.sample(allp, min(args.n, len(allp)))
        m =torch_fidelity.calculate_metrics(input1=Images(sub), input2=Images(ref), cuda=args.device == "cuda",
                                             fid=True, kid=True, kid_subset_size=1000, verbose=False,
                                             save_cpu_ram=True)
        res["fid"] = float(m["frechet_inception_distance"])
        res["kid_x1000"] = 1000 * float(m["kernel_inception_distance_mean"])
        res["kid_std_x1000"] = 1000 * float(m["kernel_inception_distance_std"])
        res["fid_n"] = len(sub)
        results[name] = res
        print(name, res, flush=True)
    json.dump(results, open(ROOT / args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
