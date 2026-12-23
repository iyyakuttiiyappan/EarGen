#!/usr/bin/env python
"""Train EarGen: an identity-conditioned Stable Diffusion 2.1-base ear generator.

Design (Arc2Face / IDiff-Face style):
* SD 2.1-base UNet (epsilon prediction), fully fine-tuned at 256 px (latent
  32x32); sd-vae-ft-mse VAE (same latent space, sharper decoder).
* Context = CLIP embedding of a fixed ear prompt + 4 identity tokens projected
  from a 512-d ear-encoder embedding (IdTokens MLP).
* The identity condition of a training image is the normalized mean embedding
  of a random subset (1..8) of *other* training images of the same identity,
  plus small Gaussian noise. The condition therefore describes the identity,
  not the target image, which discourages copying a specific training photo.
* Identity tokens are dropped (zeroed) with probability p_uncond for
  classifier-free guidance on identity.
* Latents are pre-encoded once; min-SNR-gamma loss weighting; EMA weights.

Usage: python scripts/41_train_eargen.py --steps 40000
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SD = "sd2-community/stable-diffusion-2-1-base"
VAE = "stabilityai/sd-vae-ft-mse"
PROMPT = "a close-up photo of a human ear"


class IdTokens(nn.Module):
    def __init__(self, id_dim: int = 512, num_tokens: int = 4, dim: int = 1024):
        super().__init__()
        self.num_tokens, self.dim = num_tokens, dim
        self.net = nn.Sequential(nn.Linear(id_dim, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(),
                                 nn.Linear(1024, num_tokens * dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.norm(self.net(emb).view(-1, self.num_tokens, self.dim))


def load_components(device):
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    tok = CLIPTokenizer.from_pretrained(SD, subfolder="tokenizer", local_files_only=True)
    te = CLIPTextModel.from_pretrained(SD, subfolder="text_encoder", local_files_only=True).to(device)
    vae = AutoencoderKL.from_pretrained(VAE, local_files_only=True).to(device)
    unet = UNet2DConditionModel.from_pretrained(SD, subfolder="unet", local_files_only=True).to(device)
    sched = DDPMScheduler.from_pretrained(SD, subfolder="scheduler", local_files_only=True)
    return tok, te, vae, unet, sched


@torch.no_grad()
def encode_prompt(tok, te, device, prompt: str = PROMPT) -> torch.Tensor:
    ids = tok([prompt], padding="max_length", max_length=tok.model_max_length, truncation=True,
              return_tensors="pt").input_ids.to(device)
    return te(ids)[0]


@torch.no_grad()
def cache_latents(vae, data_dir: Path, records, device, bs: int = 64) -> torch.Tensor:
    cache = data_dir / "latents_mean_std.pt"
    if cache.exists():
        return torch.load(cache)
    out = []
    for i in range(0, len(records), bs):
        batch = []
        for r in records[i:i + bs]:
            a = np.asarray(Image.open(data_dir / r["path"]).convert("RGB"), dtype=np.float32) / 127.5 - 1.0
            batch.append(torch.from_numpy(a).permute(2, 0, 1))
        x = torch.stack(batch).to(device)
        dist = vae.encode(x).latent_dist
        out.append(torch.cat([dist.mean, dist.std], dim=1).half().cpu())
        print(f"cache {i + len(batch)}/{len(records)}", flush=True)
    lat = torch.cat(out)
    torch.save(lat, cache)
    return lat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="outputs/eargen_v1/data")
    ap.add_argument("--out", default="outputs/eargen_v1/model")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--id_lr", type=float, default=1e-4)
    ap.add_argument("--p_uncond", type=float, default=0.1)
    ap.add_argument("--max_subset", type=int, default=8)
    ap.add_argument("--cond_mode", choices=["subset", "self"], default="subset",
                    help="subset: mean of 1..max_subset other images of the identity (EarGen); "
                         "self: the training image's own embedding (ablation)")
    ap.add_argument("--cond_noise", type=float, default=0.02)
    ap.add_argument("--snr_gamma", type=float, default=5.0)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--benchmark", type=int, default=0, help="run N steps, report speed/memory, exit")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda"
    data_dir = ROOT / args.data
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "train_args.json", "w"), indent=2)

    index = json.load(open(data_dir / "index.json"))
    embs_all = torch.from_numpy(np.load(data_dir / "embeddings.npy"))
    train_idx = [i for i, r in enumerate(index["records"]) if r["split"] == "train"]
    records = [index["records"][i] for i in train_idx]
    embs = embs_all[train_idx]
    by_id: dict[str, list[int]] = {}
    for j, r in enumerate(records):
        by_id.setdefault(r["identity"], []).append(j)

    tok, te, vae, unet, sched = load_components(device)
    text_ctx = encode_prompt(tok, te, device)  # (1, 77, 1024)
    latents = cache_latents(vae, data_dir, records, device)
    del te, vae
    torch.cuda.empty_cache()
    scale = 0.18215

    unet.enable_gradient_checkpointing()
    unet.train()
    idtok = IdTokens().to(device)
    import bitsandbytes as bnb

    opt = bnb.optim.AdamW8bit([{"params": unet.parameters(), "lr": args.lr},
                               {"params": idtok.parameters(), "lr": args.id_lr}], weight_decay=1e-2)
    ema_unet = {k: v.detach().float().clone() for k, v in unet.state_dict().items()}
    ema_id = {k: v.detach().float().clone() for k, v in idtok.state_dict().items()}
    alphas = sched.alphas_cumprod.to(device)
    snr = alphas / (1 - alphas)

    def condition(j: int) -> torch.Tensor:
        if args.cond_mode == "self":  # ablation: the image's own embedding
            return F.normalize(embs[j] + args.cond_noise * torch.randn_like(embs[j]), dim=0)
        others = [k for k in by_id[records[j]["identity"]] if k != j]
        m = random.randint(1, min(args.max_subset, len(others)))
        c = embs[random.sample(others, m)].mean(0)
        c = F.normalize(c + args.cond_noise * torch.randn_like(c), dim=0)
        return c

    log = open(out / "train_log.jsonl", "a")
    t0 = time.time()
    total = args.benchmark or args.steps
    for step in range(1, total + 1):
        lr_scale = min(1.0, step / 500)
        for g, base in zip(opt.param_groups, [args.lr, args.id_lr]):
            g["lr"] = base * lr_scale
        js = random.sample(range(len(records)), args.batch)
        ms = latents[js].to(device).float()
        x0 = (ms[:, :4] + ms[:, 4:] * torch.randn_like(ms[:, :4])) * scale
        cond = torch.stack([condition(j) for j in js]).to(device)
        noise = torch.randn_like(x0)
        t = torch.randint(0, sched.config.num_train_timesteps, (args.batch,), device=device)
        xt = sched.add_noise(x0, noise, t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            id_tokens = idtok(cond)
            drop = (torch.rand(args.batch, device=device) < args.p_uncond).view(-1, 1, 1)
            id_tokens = id_tokens * (~drop)
            ctx = torch.cat([text_ctx.expand(args.batch, -1, -1), id_tokens], dim=1)
            pred = unet(xt, t, encoder_hidden_states=ctx).sample
        mse = F.mse_loss(pred.float(), noise, reduction="none").mean(dim=(1, 2, 3))
        w = torch.clamp(snr[t], max=args.snr_gamma) / snr[t]
        loss = (mse * w).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(unet.parameters()) + list(idtok.parameters()), 1.0)
        opt.step()
        with torch.no_grad():
            for k, v in unet.state_dict().items():
                if v.dtype.is_floating_point:
                    ema_unet[k].mul_(args.ema).add_(v.float(), alpha=1 - args.ema)
            for k, v in idtok.state_dict().items():
                ema_id[k].mul_(args.ema).add_(v.float(), alpha=1 - args.ema)
        if step % 50 == 0 or step == total:
            el = time.time() - t0
            rec = {"step": step, "loss": float(loss), "it_s": step / el, "eta_h": (total - step) / (step / el) / 3600,
                   "mem_gb": torch.cuda.max_memory_allocated() / 1e9}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if not args.benchmark and (step % args.save_every == 0 or step == total):
            save(out / f"step{step:06d}", ema_unet, ema_id, unet)
    if args.benchmark:
        print("benchmark done")


def save(path: Path, ema_unet: dict, ema_id: dict, unet) -> None:
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    save_file({k: v.half().contiguous() for k, v in ema_unet.items()}, str(path / "unet_ema.safetensors"))
    save_file({k: v.contiguous() for k, v in ema_id.items()}, str(path / "idtokens_ema.safetensors"))
    unet.config.to_json_file(str(path / "unet_config.json")) if hasattr(unet.config, "to_json_file") else None
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
