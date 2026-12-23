#!/usr/bin/env python
"""Inputs of the EarGen experiments that are not produced by another script.

  clean_testset : data/test_data_clean/ (symlinks). EarVN1 restricted to the 33
                  hold-out identities that no model is trained on (the original
                  EarVN1 benchmark overlaps the base encoder's training images);
                  AMI, IITDelhi and UERC are linked unchanged. Used by scripts/46.
  real_manifests: outputs/eargen_v1/manifests/real_131xall.json (all 16,073 real
                  training images of the 131 identities, from scripts/40) and
                  real_131x24.json (24 per identity, seed 0).
  pilot_manifest: outputs/eargen_v2/manifests/gen2_50x5.json (50 identities x 5
                  EarGen images, seed 0; run after scripts/51). Used by scripts/53, 56, 59.

Usage: python scripts/39_prepare_eargen_inputs.py {clean_testset,real_manifests,pilot_manifest}
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)


def clean_testset() -> None:
    ho = json.load(open("outputs/earsynth_diffusion_img2img_realid_earvn/manifests/holdout_manifest.json"))
    ids = sorted(k.split("__", 1)[1] for k in ho)
    trained = {k.split("__", 1)[1] for k in json.load(open("outputs/earsynth_earvn/manifests/train_manifest.json"))}
    assert not set(ids) & trained, "hold-out identities overlap the base encoder's training identities"
    root, src = Path("data/test_data_clean"), Path("data/test_data").resolve()
    (root / "EarVN1").mkdir(parents=True, exist_ok=True)
    for i in ids:
        if not (root / "EarVN1" / i).exists():
            os.symlink(src / "EarVN1" / i, root / "EarVN1" / i)
    for d in ["AMI", "IITDelhi", "UERC"]:
        if not (root / d).exists():
            os.symlink(src / d, root / d)
    print("clean EarVN1 identities:", len(ids))


def real_manifests() -> None:
    R = Path("outputs/eargen_v1/data").resolve()
    by: dict[str, list[str]] = {}
    for r in json.load(open(R / "index.json"))["records"]:
        if r["split"] == "train":
            by.setdefault(r["identity"], []).append(str(R / r["path"]))
    M = Path("outputs/eargen_v1/manifests")
    M.mkdir(parents=True, exist_ok=True)
    json.dump(by, open(M / "real_131xall.json", "w"), indent=1)
    rng = random.Random(0)
    json.dump({i: sorted(rng.sample(v, 24)) for i, v in sorted(by.items())}, open(M / "real_131x24.json", "w"), indent=1)
    print("real_131xall:", len(by), "identities,", sum(map(len, by.values())), "images")


def pilot_manifest() -> None:
    g = json.load(open("outputs/eargen_v2/manifests/gen2_131x120.json"))
    rng = random.Random(0)
    ids = sorted(rng.sample(sorted(g), 50))
    json.dump({i: sorted(rng.sample(g[i], 5)) for i in ids}, open("outputs/eargen_v2/manifests/gen2_50x5.json", "w"), indent=1)
    print("gen2_50x5: 50 identities x 5")


if __name__ == "__main__":
    {"clean_testset": clean_testset, "real_manifests": real_manifests, "pilot_manifest": pilot_manifest}[sys.argv[1]]()
