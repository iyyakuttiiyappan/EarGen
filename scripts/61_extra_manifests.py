#!/usr/bin/env python
"""Training manifests for the additional controls of the revision.

  real_plus_db / real_plus_v2e : all real training images + all accepted
      DreamBooth-LoRA / Vec2Ear samples (cf. real_plus_gen2 for EarGen).
  real_plus_aug : all real images + strongly augmented copies of real images,
      as many per identity as EarGen contributes to real_plus_gen2, so the
      image count matches Real + EarGen exactly (classical-augmentation control).
  real_131x5, real5_plus_gen2, real24_plus_gen2, real24_plus_db : low-data
      regime, few real images per identity plus all accepted generated images.
  real_plus_augmild (--mild) : as real_plus_aug with mild augmentation.
  real_plus_nofilt (--nofilter) : all real images + unfiltered EarGen samples.
  nofilt_131x120 / nofilt_131x24 : EarGen samples without the identity filter
      (written after scripts/43 has produced outputs/eargen_nofilter); run with
      --nofilter only.

Usage: python scripts/61_extra_manifests.py [--nofilter]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/extra_controls"
M = OUT / "manifests"


def load_gen(d: str) -> dict[str, list[str]]:
    root = (ROOT / d).resolve()
    return {k: [str(root / p) for p in v] for k, v in json.load(open(root / "manifest.json")).items()}


def merge(*ms: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for m in ms:
        for k, v in m.items():
            out.setdefault(k, []).extend(v)
    return out


def strong_aug(img: Image.Image, rng: random.Random) -> Image.Image:
    """Classical augmentation stronger than the verifier's own online augmentation:
    random resized crop, rotation, colour jitter, grayscale, blur, and mirroring."""
    from torchvision.transforms import functional as TF

    img = img.convert("RGB")
    w, h = img.size
    s = rng.uniform(0.6, 1.0)
    cw, ch = int(w * s ** 0.5 * rng.uniform(0.9, 1.1)), int(h * s ** 0.5 * rng.uniform(0.9, 1.1))
    cw, ch = min(cw, w), min(ch, h)
    x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
    img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((256, 256), Image.BICUBIC)
    img = img.rotate(rng.uniform(-15, 15), resample=Image.BILINEAR, fillcolor=(128, 128, 128))
    img = TF.adjust_brightness(img, rng.uniform(0.6, 1.4))
    img = TF.adjust_contrast(img, rng.uniform(0.6, 1.4))
    img = TF.adjust_saturation(img, rng.uniform(0.6, 1.4))
    img = TF.adjust_hue(img, rng.uniform(-0.05, 0.05))
    if rng.random() < 0.2:
        img = img.convert("L").convert("RGB")
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 2.0)))
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return img


def mild_aug(img: Image.Image, rng: random.Random) -> Image.Image:
    """Milder classical augmentation: small crop and rotation, mild colour jitter,
    no mirroring, grayscale, or blur."""
    from torchvision.transforms import functional as TF

    img = img.convert("RGB")
    w, h = img.size
    s = rng.uniform(0.85, 1.0)
    cw, ch = int(w * s), int(h * s)
    x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
    img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((256, 256), Image.BICUBIC)
    img = img.rotate(rng.uniform(-8, 8), resample=Image.BILINEAR, fillcolor=(128, 128, 128))
    img = TF.adjust_brightness(img, rng.uniform(0.85, 1.15))
    img = TF.adjust_contrast(img, rng.uniform(0.85, 1.15))
    img = TF.adjust_saturation(img, rng.uniform(0.85, 1.15))
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nofilter", action="store_true")
    ap.add_argument("--mild", action="store_true", help="mild-augmentation control")
    args = ap.parse_args()
    M.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    real = json.load(open(ROOT / "outputs/verifiers/real_131xall/manifests/train_manifest.json"))
    real24 = json.load(open(ROOT / "outputs/verifiers/real_131x24/manifests/train_manifest.json"))

    def save(name: str, m: dict) -> None:
        json.dump(m, open(M / f"{name}.json", "w"), indent=1)
        print(f"{name}: {len(m)} identities, {sum(map(len, m.values()))} images")

    if args.nofilter:
        g = load_gen("outputs/eargen_nofilter/gen_realid_131x120")
        save("nofilt_131x120", g)
        save("nofilt_131x24", {k: sorted(rng.sample(v, min(24, len(v)))) for k, v in g.items()})
        save("real_plus_nofilt", merge(real, g))
        return
    if args.mild:
        gen2 = load_gen("outputs/eargen_v2/gen_realid_131x120")
        aug: dict[str, list[str]] = {}
        for k, v in gen2.items():
            d = OUT / "aug_mild_images" / k
            d.mkdir(parents=True, exist_ok=True)
            for j in range(len(v)):
                p = d / f"{j:03d}.jpg"
                if not p.exists():
                    mild_aug(Image.open(rng.choice(real[k])), rng).save(p, quality=95)
                aug.setdefault(k, []).append(str(p))
        save("real_plus_augmild", merge(real, aug))
        return

    gen2 = load_gen("outputs/eargen_v2/gen_realid_131x120")
    db = load_gen("outputs/dreambooth_baseline/gen_realid_131x120")
    v2e = load_gen("outputs/vec2ear_baseline/gen_realid_131x120")
    save("real_plus_db", merge(real, db))
    save("real_plus_v2e", merge(real, v2e))

    aug: dict[str, list[str]] = {}
    for k, v in gen2.items():
        d = OUT / "aug_images" / k
        d.mkdir(parents=True, exist_ok=True)
        for j in range(len(v)):
            p = d / f"{j:03d}.jpg"
            if not p.exists():
                strong_aug(Image.open(rng.choice(real[k])), rng).save(p, quality=95)
            aug.setdefault(k, []).append(str(p))
    save("real_plus_aug", merge(real, aug))

    real5 = {k: sorted(rng.sample(v, 5)) for k, v in real.items()}
    save("real_131x5", real5)
    save("real5_plus_gen2", merge(real5, gen2))
    save("real24_plus_gen2", merge(real24, gen2))
    save("real24_plus_db", merge(real24, db))


if __name__ == "__main__":
    main()
