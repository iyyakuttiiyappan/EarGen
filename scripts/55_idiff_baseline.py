#!/usr/bin/env python
"""IDiff-Face-style baseline trained under exactly EarGen's data and budget.

Answers the reviewer comment on Table 6 (baselines evaluated under a different
protocol, and on EarVN1.0 identities that overlap the training identities): the
baseline is retrained here on the same 16,073 EarVN1.0 images of the 131
training identities as EarGen, conditioned on the same frozen clean encoder,
for the same 40,000 steps at batch 32, then generated, filtered, and evaluated
exactly like EarGen (scripts/43, 44, 46).

What makes it IDiff-Face-style rather than EarGen:
  * pixel-space DDPM UNet trained from scratch (ear_synthetic_pipeline IDiff-Ear
    UNet), no Stable Diffusion prior, 128x128;
  * condition = the embedding of the training image itself (not a subset mean),
    split into 8 tokens of 64 dims; contextual partial dropout (CPD) drops each
    token with p=0.25, and the whole context with p=0.1 for CFG;
  * DDIM sampling with identity CFG, started at t=980 (see IDiffGen.sample).

Usage:
  python scripts/55_idiff_baseline.py train --data outputs/eargen_v2/data --out outputs/idiff_baseline/model
The sampler class IDiffGen is loaded by scripts/43 with --generator idiff.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PIPE = ROOT.parent / "ear_synthetic_pipeline"


def _load(name: str):
    # Load by path: earsynth has its own `models` package, which shadows the pipeline's when
    # this file is imported from scripts/43.
    spec = importlib.util.spec_from_file_location(f"idiff_ear_{name}", PIPE / f"models/idiff_ear/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


U = _load("unet")
_D = _load("diffusion")
EMA, GaussianDiffusion = _D.EMA, _D.GaussianDiffusion

TOKENS, TOKEN_DIM, SIZE = 8, 64, 128


def _cross_attn_forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    """Multi-token cross-attention (the pipeline version attends to one token only)."""
    b, c, h, w = x.shape
    q = self.to_q(rearrange(self.norm(x), "b c h w -> b (h w) c"))
    k, v = self.to_k(context), self.to_v(context)
    q, k, v = (rearrange(t, "b n (heads d) -> b heads n d", heads=self.num_heads) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v)
    out = self.to_out(rearrange(out, "b heads n d -> b n (heads d)"))
    return x + rearrange(out, "b (h w) c -> b c h w", h=h, w=w)


U.CrossAttention.forward = _cross_attn_forward


def build(device: str) -> GaussianDiffusion:
    unet = U.IdentityConditionedUNet(image_size=SIZE, model_channels=128, num_res_blocks=2,
                                     attention_resolutions=[16], channel_mult=(1, 2, 4, 8),
                                     dropout=0.1, context_dim=TOKEN_DIM, num_heads=8)
    return GaussianDiffusion(unet, num_timesteps=1000, noise_schedule="cosine").to(device)


def to_tokens(e: torch.Tensor) -> torch.Tensor:
    return F.normalize(e, dim=-1).view(-1, TOKENS, TOKEN_DIM) * math.sqrt(TOKENS)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(0)
    random.seed(0)
    data = ROOT / args.data
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    index = json.load(open(data / "index.json"))
    embs = torch.from_numpy(np.load(data / "embeddings.npy")).float()
    keep = [k for k, r in enumerate(index["records"]) if r["split"] == "train"]
    print(f"{len(keep)} training images of {len(index['identities'])} identities", flush=True)

    # Pre-load all images once at 128x128 in [-1, 1] (16k x 3 x 128 x 128 uint8 = 0.8 GB).
    imgs = torch.empty(len(keep), 3, SIZE, SIZE, dtype=torch.uint8)
    for j, k in enumerate(keep):
        im = Image.open(data / index["records"][k]["path"]).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
        imgs[j] = torch.from_numpy(np.asarray(im)).permute(2, 0, 1)
    cond = embs[keep]

    dev = args.device
    model = build(dev)
    ema = EMA(model.unet, decay=0.9995)
    opt = torch.optim.AdamW(model.unet.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500))
    log = open(out / "train_log.jsonl", "a")
    t0 = time.time()
    micro = args.batch // args.accum
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            idx = torch.randint(0, len(keep), (micro,))
            x = imgs[idx].to(dev).float() / 127.5 - 1.0
            ctx = to_tokens(cond[idx].to(dev))
            ctx = ctx * (torch.rand(micro, TOKENS, 1, device=dev) >= args.cpd).float()  # CPD
            ctx = ctx * (torch.rand(micro, 1, 1, device=dev) >= 0.1).float()  # CFG dropout
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.p_losses(x, ctx)
            (loss / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.unet.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model.unet)
        if step % 100 == 0:
            rec = {"step": step, "loss": float(loss.detach()), "min": round((time.time() - t0) / 60, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 1000 == 0:
                print(rec, flush=True)
        if step % 10000 == 0 or step == args.steps:
            torch.save({"step": step, "unet_ema": ema.state_dict()}, out / f"step{step:06d}.pt")
    json.dump(vars(args), open(out / "train_args.json", "w"), indent=2)


class IDiffGen:
    """Same sampling interface as scripts/42_eval_eargen.EarGen."""

    def __init__(self, ckpt: Path, device: str = "cuda"):
        self.model = build(device)
        self.model.unet.load_state_dict(torch.load(ckpt, map_location=device)["unet_ema"])
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, guidance: float = 3.0, steps: int = 50, seed: int = 0,
               size: int = 256, t_max: int = 980) -> list[Image.Image]:
        # Deterministic DDIM with CFG. Starts at t_max rather than T-1: the cosine schedule has
        # alpha_bar[999] = 2.4e-10, so the pipeline's ddim_sample divides by ~0 at its first step and the
        # clamped x0 gives saturated colour casts (mean HSV saturation 179 vs 96 for real images; 86 here).
        torch.manual_seed(seed)
        ctx = to_tokens(cond.to(self.device).float())
        unc = torch.zeros_like(ctx)
        ac = self.model.alphas_cumprod
        x = torch.randn(ctx.shape[0], 3, SIZE, SIZE, device=self.device)
        ts = torch.linspace(t_max, 0, steps).long().tolist()
        for i, t in enumerate(ts):
            tt = torch.full((2 * len(x),), t, device=self.device, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                eu, ec = self.model.unet(torch.cat([x, x]), tt, torch.cat([unc, ctx])).float().chunk(2)
            eps = eu + guidance * (ec - eu)
            a = ac[t]
            a_prev = ac[ts[i + 1]] if i + 1 < len(ts) else torch.ones_like(a)
            x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
            eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        x = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(a).resize((size, size), Image.BICUBIC) for a in x]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--data", default="outputs/eargen_v2/data")
    ap.add_argument("--out", default="outputs/idiff_baseline/model")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation; micro-batch = batch / accum")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--cpd", type=float, default=0.25)
    ap.add_argument("--device", default="cuda")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
