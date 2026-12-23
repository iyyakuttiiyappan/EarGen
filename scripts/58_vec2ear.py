#!/usr/bin/env python
"""Vec2Ear: Vec2Face fine-tuned on ears under exactly EarGen's data and budget.

Answers the reviewer comment on Table 6 for the Vec2Ear row: the pilot model was
trained and evaluated under an undocumented setup. Here the released Vec2Face
generator (HaiyuWu/vec2face, weights BooBooWu/Vec2Face, trained on WebFace4M) is
fine-tuned on the same 16,073 EarVN1.0 images of the 131 training identities as
EarGen, conditioned on the same frozen clean ear encoder, for the same 40,000
steps at batch 32, then generated, filtered, and evaluated exactly like EarGen
(scripts/43 --generator vec2ear, 44, 46).

Kept from Vec2Face (vec2face.py, engine_vec2face.py, discriminator_loss.py):
  * the ViT-B masked feature-to-image generator at 112x112, conditioned on the
    feature of the training image itself, with the training mask schedule;
  * the loss: pixel MSE + 0.1 LPIPS + 0.1 (1 - SSIM) + token loss + identity
    loss (1 - cosine to the condition) + MSE-GAN loss after 80% of training;
  * AdamW (0.9, 0.99), base lr 4e-5 scaled by batch/112, warmup and cosine decay,
    gradient clipping 2.0;
  * sampling: the identity vector plus Gaussian perturbations with
    sigma in {0.3, 0.5, 0.7} (40/40/20%), renormalized, with the inference mask schedule.
Changed for ears:
  * ArcFace is replaced by the clean ear encoder, both as the condition and in
    the identity loss; unit-norm ear embeddings are scaled by sqrt(512) to the
    norm of ArcFace features;
  * the discriminator starts from scratch (only the generator is released);
  * the face-specific attribute optimization at sampling (MagFace quality,
    6DRepNet pose) is not used.

Usage:
  python scripts/58_vec2ear.py train --data outputs/eargen_v2/data --out outputs/vec2ear_baseline/model
The sampler class Vec2EarGen is loaded by scripts/43 with --generator vec2ear.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
V2F = ROOT.parent / "baselines" / "vec2face"
SIZE, DIM = 112, 512
FEAT_NORM = math.sqrt(DIM)

# earsynth has its own `models` package; import it first, then make Vec2Face's
# `pixel_generator` importable without shadowing it. sixdrepnet is only used by
# the pose-guided sampler, which is not used here.
sys.path.insert(0, str(ROOT))
from models.encoder import load_encoder  # noqa: E402
from utils.config import load_config  # noqa: E402

sys.path.append(str(V2F))
_six = types.ModuleType("sixdrepnet")
_six.model = types.ModuleType("sixdrepnet.model")
_six.model.utils = None
sys.modules.update({"sixdrepnet": _six, "sixdrepnet.model": _six.model})


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build(device: str, train: bool):
    import pixel_generator.vec2face.model_vec2face as M

    if train:  # vec2face.py defaults with the README training flags
        mask = dict(mask_ratio_mu=0.75, mask_ratio_std=0.25, mask_ratio_min=0.5, mask_ratio_max=1.0)
    else:  # image_generation.py defaults
        mask = dict(mask_ratio_mu=0.15, mask_ratio_std=0.25, mask_ratio_min=0.1, mask_ratio_max=1.0)
    cwd = os.getcwd()
    os.chdir(V2F)  # the model reads configs/vec2face/vqgan.yaml relative to the repository
    try:
        model = M.vec2face_vit_base_patch16(use_rep=True, rep_dim=DIM, rep_drop_prob=0.1 if train else 0.0,
                                            use_class_label=False, **mask)
    finally:
        os.chdir(cwd)
    return model.to(device)


class EarIdentity(torch.nn.Module):
    """The frozen clean ear encoder on generator outputs in [-1, 1]."""

    def __init__(self, encoder_path: Path, device: str):
        super().__init__()
        cfg = load_config(ROOT / "configs/diffusion_img2img_realid_stage7strong_earvn.yaml")
        self.enc = load_encoder(str(encoder_path), cfg, device=device, backbone=cfg.encoder.backbone,
                                embedding_dim=int(cfg.encoder.embedding_dim)).eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate((x.float() + 1) / 2, size=224, mode="bilinear", align_corners=False)
        return self.enc((x - self.mean) / self.std)


def train(args: argparse.Namespace) -> None:
    from pytorch_msssim import SSIM

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    dev = args.device
    data = ROOT / args.data
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "train_args.json", "w"), indent=2)
    index = json.load(open(data / "index.json"))
    embs = torch.from_numpy(np.load(data / "embeddings.npy")).float()
    keep = [k for k, r in enumerate(index["records"]) if r["split"] == "train"]
    imgs = torch.empty(len(keep), 3, SIZE, SIZE, dtype=torch.uint8)
    for j, k in enumerate(keep):
        im = Image.open(data / index["records"][k]["path"]).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
        imgs[j] = torch.from_numpy(np.asarray(im)).permute(2, 0, 1)
    cond = F.normalize(embs[keep], dim=1) * FEAT_NORM
    print(f"{len(keep)} training images of {len(index['identities'])} identities", flush=True)

    model = build(dev, train=True)
    sd = torch.load(V2F / "weights/vec2face_generator.pth", map_location="cpu")["model_vec2face"]
    print("face weights:", model.load_state_dict(sd), flush=True)
    disc = _load("v2f_disc", V2F / "pixel_generator/vec2face/taming/modules/discriminator/model.py") \
        .Discriminator(dims=(64, 128, 256, 512)).to(dev)
    L = _load("v2f_lpips", V2F / "lpips/lpips.py")
    L.LPIPS.load_from_pretrained.__defaults__ = (str(V2F / "lpips/vgg.pth"),)
    lpips = L.LPIPS().eval().to(dev)
    ssim = SSIM(data_range=1, size_average=True, channel=3)
    ear = EarIdentity(ROOT / args.encoder, dev)

    lr = args.blr * args.batch / 112  # vec2face.py: absolute lr = blr * effective batch / 112
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99))
    dopt = torch.optim.AdamW(disc.parameters(), lr=lr, betas=(0.9, 0.99))
    warm = int(args.steps * args.warmup_frac)
    disc_start = int(args.steps * args.disc_start_frac)
    log = open(out / "train_log.jsonl", "a")
    t0 = time.time()
    model.train()
    disc.train()
    for step in range(1, args.steps + 1):
        cur = lr * step / warm if step < warm else \
            0.5 * lr * (1 + math.cos(math.pi * (step - warm) / (args.steps - warm)))
        for o in (opt, dopt):
            for g in o.param_groups:
                g["lr"] = cur
        idx = torch.randint(0, len(keep), (args.batch,))
        gt = imgs[idx].to(dev).float() / 127.5 - 1.0
        c = cond[idx].to(dev)
        use_disc = step > disc_start
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gt_indices, logits, image, *_ = model(c)
            rec = ((image.float() - gt) ** 2).mean()
            p_loss = lpips(image, gt).mean() * 2
            feature_loss = (1 - F.cosine_similarity(c, ear(image))).mean()
            token_loss = ((logits[:, 1:, :].float() - gt_indices[:, 1:, :].float()) ** 2).mean()
        ssim_loss = 1 - ssim((image.float() + 1) / 2, (gt + 1) / 2)
        nll = rec + 0.1 * p_loss + 0.1 * ssim_loss + token_loss + feature_loss
        if use_disc:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g_loss = -disc(image).float().mean()
            ae = nll + g_loss
        else:
            ae = nll
        opt.zero_grad(set_to_none=True)
        ae.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        opt.step()
        if use_disc:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lr_real, lr_fake = disc(gt).float(), disc(image.detach()).float()
            d_loss = 0.5 * (((lr_real - 1) ** 2).mean() + (lr_fake ** 2).mean())
            dopt.zero_grad(set_to_none=True)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), args.clip_grad)
            dopt.step()
        if step % 100 == 0:
            r = {"step": step, "rec": float(rec.detach()), "lpips": float(p_loss.detach()),
                 "ssim": float(ssim_loss.detach()), "token": float(token_loss.detach()),
                 "id": float(feature_loss.detach()), "disc": use_disc, "lr": cur,
                 "min": round((time.time() - t0) / 60, 1)}
            log.write(json.dumps(r) + "\n")
            log.flush()
            if step % 1000 == 0 or args.benchmark:
                print(r, flush=True)
        if args.benchmark and step >= args.benchmark:
            print("it/s", step / (time.time() - t0), "mem_gb", torch.cuda.max_memory_allocated() / 1e9)
            return
        if step % 10000 == 0 or step == args.steps:
            torch.save({"step": step, "model_vec2face": model.state_dict()}, out / f"step{step:06d}.pt")


class Vec2EarGen:
    """Same sampling interface as scripts/42_eval_eargen.EarGen; guidance and steps are unused."""

    def __init__(self, ckpt: Path, device: str = "cuda"):
        self.model = build(device, train=False)
        self.model.load_state_dict(torch.load(ckpt, map_location=device)["model_vec2face"])
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, guidance: float = 3.0, steps: int = 30, seed: int = 0,
               size: int = 256) -> list[Image.Image]:
        # image_generation.sample_nearby_vectors: sigma 0.3/0.5/0.7 for 40/40/20% of samples.
        g = torch.Generator().manual_seed(seed)
        base = F.normalize(cond.float(), dim=1) * FEAT_NORM
        sig = torch.tensor([0.3, 0.5, 0.7])[torch.multinomial(torch.tensor([0.4, 0.4, 0.2]), len(base), True, generator=g)]
        v = base + torch.randn(base.shape, generator=g) * sig[:, None]
        v = F.normalize(v, dim=1) * FEAT_NORM
        torch.manual_seed(seed)  # the generator's token masks are random
        _, _, x, *_ = self.model(v.to(self.device))
        x = ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(a).resize((size, size), Image.BICUBIC) for a in x]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--data", default="outputs/eargen_v2/data")
    ap.add_argument("--out", default="outputs/vec2ear_baseline/model")
    ap.add_argument("--encoder", default="outputs/verifiers/real_131xall/checkpoints/earid_encoder.pth")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--blr", type=float, default=4e-5)
    ap.add_argument("--warmup_frac", type=float, default=0.05, help="5 of 100 epochs in the Vec2Face recipe")
    ap.add_argument("--disc_start_frac", type=float, default=0.8, help="epoch 80 of 100 in the Vec2Face recipe")
    ap.add_argument("--clip_grad", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--benchmark", type=int, default=0, help="run N steps, report speed/memory, exit")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
