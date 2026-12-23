#!/usr/bin/env python
"""Build the training set for the identity-conditioned ear generator (EarGen).

Uses all EarVN1.0 images of the 131 training identities of the reported run,
minus (a) every image in the EarVN1 external-benchmark selection pool (the
benchmark draws from the same files, see revision notes) and (b) a per-identity
hold-out reserved for evaluating generated identity. Images are preprocessed
exactly like the pipeline (aspect-preserving resize + replicate padding) at the
generator resolution, and embedded with the real-data base encoder.

Output: outputs/eargen_v1/data/{images/<identity>/*.jpg, index.json, embeddings.npy}
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))

from data.prepare import _resize_with_padding  # noqa: E402
from evaluation.evaluate import extract_embeddings  # noqa: E402
from models.encoder import load_encoder  # noqa: E402
from utils.config import load_config  # noqa: E402

RUN = ROOT / "outputs/earsynth_diffusion_img2img_realid_stage7strong"
RAW = ROOT / "data/train_data/EarVN1"
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/diffusion_img2img_realid_stage7strong_earvn.yaml")
    ap.add_argument("--out", default="outputs/eargen_v1/data")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--holdout_per_id", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--encoder", default=str((RUN / "checkpoints/earid_encoder.pth").relative_to(ROOT)),
                    help="conditioning encoder checkpoint (relative to the repo root)")
    args = ap.parse_args()

    out = ROOT / args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    identities = sorted(json.load(open(RUN / "manifests/train_manifest.json")))
    meta = json.load(open(RUN / "external_benchmark/manifests/EarVN1_metadata.json"))
    # train_data and test_data hold identical files, so match on (identity folder, file name).
    excluded = {(Path(m["source_path"]).parent.name, Path(m["source_path"]).name) for m in meta.values()}

    records = []
    n_excluded = 0
    for iid in tqdm(identities, desc="Preprocessing"):
        folder = RAW / iid.split("__", 1)[1]
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)
        kept = []
        for p in files:
            if (p.parent.name, p.name) in excluded:
                n_excluded += 1
            else:
                kept.append(p)
        rng.shuffle(kept)
        holdout = set(kept[: args.holdout_per_id])
        (out / "images" / iid).mkdir(exist_ok=True)
        for p in kept:
            img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = _resize_with_padding(img, args.size)
            rel = Path("images") / iid / (p.stem + ".jpg")
            cv2.imwrite(str(out / rel), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            records.append({"path": str(rel), "identity": iid, "split": "holdout" if p in holdout else "train",
                            "source": str(p.relative_to(ROOT))})

    cfg = load_config(ROOT / args.config)
    encoder = load_encoder(str(ROOT / args.encoder), cfg, device=args.device,
                           backbone=cfg.encoder.backbone, embedding_dim=int(cfg.encoder.embedding_dim))
    encoder.eval()
    embs = F.normalize(extract_embeddings([out / r["path"] for r in records], encoder,
                                          int(cfg.data.image_size), args.device), dim=1).numpy().astype(np.float32)
    np.save(out / "embeddings.npy", embs)
    json.dump({"identities": identities, "records": records, "size": args.size,
               "excluded_benchmark_images": n_excluded,
               "encoder": args.encoder},
              open(out / "index.json", "w"))
    n_train = sum(r["split"] == "train" for r in records)
    print(f"identities={len(identities)} train={n_train} holdout={len(records) - n_train} excluded_benchmark={n_excluded}")


if __name__ == "__main__":
    main()
