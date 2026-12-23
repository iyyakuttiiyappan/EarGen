#!/usr/bin/env python
"""DreamBooth-LoRA ear baseline trained under exactly EarGen's data and budget.

Answers the reviewer comment on Table 6 for the DreamBooth-LoRA row: the pilot
model was trained and evaluated under an undocumented setup. Here it is
retrained on the same 16,073 EarVN1.0 images of the 131 training identities as
EarGen (the same cached sd-vae-ft-mse latents at 256 px), for the same 40,000
steps at batch 32, then generated, filtered, and evaluated exactly like EarGen
(scripts/43 --generator dreambooth, 44, 46).

What makes it DreamBooth-LoRA rather than EarGen:
  * base model Stable Diffusion 1.5 (as in the pilot), frozen, with LoRA on the
    UNet attention (rank 32) and on the CLIP text encoder (rank 16);
  * identity is given by text only: each identity gets its own rare-token
    identifier, "a close-up photo of <V_i> human ear" (multi-subject DreamBooth),
    with no identity embedding;
  * no prior-preservation loss: every training image already belongs to the
    class "human ear";
  * sampling with DPM-Solver++ and classifier-free guidance against the empty
    prompt.

Usage:
  python scripts/57_dreambooth_lora.py train --data outputs/eargen_v2/data --out outputs/dreambooth_baseline/model
The sampler class DreamBoothGen is loaded by scripts/43 with --generator dreambooth.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SD15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"
VAE = "stabilityai/sd-vae-ft-mse"
UNET_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]
TE_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]


def rare_tokens(tok, n: int) -> list[str]:
    """Rare single-token identifiers, chosen as in DreamBooth: short words from a
    rarely used range of the vocabulary, in a fixed order."""
    out = []
    for i in range(5000, 15000):
        w = tok.convert_ids_to_tokens(i)
        if w.endswith("</w>") and w[:-4].isalpha() and len(w[:-4]) <= 3:
            out.append(w[:-4])
    random.Random(0).shuffle(out)
    assert len(out) >= n
    return out[:n]


def prompt(token: str) -> str:
    return f"a close-up photo of {token} human ear"


def load_components(device: str, ckpt: Path | None = None):
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from peft import LoraConfig
    from transformers import CLIPTextModel, CLIPTokenizer

    tok = CLIPTokenizer.from_pretrained(SD15, subfolder="tokenizer", local_files_only=True)
    te = CLIPTextModel.from_pretrained(SD15, subfolder="text_encoder", local_files_only=True).to(device)
    unet = UNet2DConditionModel.from_pretrained(SD15, subfolder="unet", local_files_only=True).to(device)
    vae = AutoencoderKL.from_pretrained(VAE, local_files_only=True).to(device)
    for m in (te, unet, vae):
        m.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=32, lora_alpha=32, init_lora_weights="gaussian", target_modules=UNET_TARGETS))
    te.add_adapter(LoraConfig(r=16, lora_alpha=16, init_lora_weights="gaussian", target_modules=TE_TARGETS))
    if ckpt is not None:
        from safetensors.torch import load_file

        for name, m in (("unet", unet), ("text_encoder", te)):
            sd = load_file(str(ckpt / f"{name}_lora.safetensors"))
            missing, unexpected = m.load_state_dict(sd, strict=False)
            assert not unexpected and not [k for k in missing if "lora" in k], (name, unexpected)
    return tok, te, unet, vae


def lora_state(m) -> dict:
    return {k: v.detach().float().contiguous() for k, v in m.state_dict().items() if "lora" in k}


def encode(tok, te, prompts: list[str], device: str) -> torch.Tensor:
    ids = tok(prompts, padding="max_length", max_length=tok.model_max_length, truncation=True,
              return_tensors="pt").input_ids.to(device)
    return te(ids)[0]


def train(args: argparse.Namespace) -> None:
    from diffusers import DDPMScheduler
    from safetensors.torch import save_file

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda"
    data = ROOT / args.data
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "train_args.json", "w"), indent=2)

    index = json.load(open(data / "index.json"))
    records = [r for r in index["records"] if r["split"] == "train"]
    latents = torch.load(data / "latents_mean_std.pt")  # same cache as scripts/41, train records only
    assert len(latents) == len(records), (len(latents), len(records))
    tok, te, unet, vae = load_components(device)
    del vae
    tokens = dict(zip(index["identities"], rare_tokens(tok, len(index["identities"]))))
    json.dump(tokens, open(out / "identity_tokens.json", "w"), indent=1)
    prompts = [prompt(tokens[r["identity"]]) for r in records]
    print(f"{len(records)} training images of {len(tokens)} identities; e.g. {prompts[0]!r}", flush=True)

    sched = DDPMScheduler.from_pretrained(SD15, subfolder="scheduler", local_files_only=True)
    unet.enable_gradient_checkpointing()
    unet.train()
    te.train()
    params = [p for p in list(unet.parameters()) + list(te.parameters()) if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    scale = 0.18215
    log = open(out / "train_log.jsonl", "a")
    t0 = time.time()
    total = args.benchmark or args.steps
    for step in range(1, total + 1):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, step / 500)
        js = random.sample(range(len(records)), args.batch)
        ms = latents[js].to(device).float()
        x0 = (ms[:, :4] + ms[:, 4:] * torch.randn_like(ms[:, :4])) * scale
        noise = torch.randn_like(x0)
        t = torch.randint(0, sched.config.num_train_timesteps, (args.batch,), device=device)
        xt = sched.add_noise(x0, noise, t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx = encode(tok, te, [prompts[j] for j in js], device)
            pred = unet(xt, t, encoder_hidden_states=ctx).sample
        loss = F.mse_loss(pred.float(), noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 100 == 0 or step == total:
            el = time.time() - t0
            rec = {"step": step, "loss": float(loss), "it_s": step / el, "eta_h": (total - step) / (step / el) / 3600,
                   "mem_gb": torch.cuda.max_memory_allocated() / 1e9}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 1000 == 0 or args.benchmark:
                print(rec, flush=True)
        if not args.benchmark and (step % 10000 == 0 or step == total):
            d = out / f"step{step:06d}"
            d.mkdir(exist_ok=True)
            save_file(lora_state(unet), str(d / "unet_lora.safetensors"))
            save_file(lora_state(te), str(d / "text_encoder_lora.safetensors"))
            print("saved", d, flush=True)


class DreamBoothGen:
    """Same sampling interface as scripts/42_eval_eargen.EarGen; the identity is
    set by name with set_identity() because DreamBooth is conditioned by text."""

    def __init__(self, ckpt: Path, device: str = "cuda"):
        from diffusers import DPMSolverMultistepScheduler

        tok, te, unet, vae = load_components(device, ckpt)
        self.tokens = json.load(open(ckpt.parent / "identity_tokens.json"))
        self.tok, self.te = tok, te.eval()
        self.unet = unet.to(dtype=torch.float16).eval()
        self.vae = vae.to(dtype=torch.float16).eval()
        self.sched = DPMSolverMultistepScheduler.from_pretrained(SD15, subfolder="scheduler", local_files_only=True)
        with torch.no_grad():
            self.uncond = encode(tok, te, [""], device).half()
        self.device = device
        self.ctx = None

    @torch.no_grad()
    def set_identity(self, iid: str) -> None:
        self.ctx = encode(self.tok, self.te, [prompt(self.tokens[iid])], self.device).half()

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, guidance: float = 3.0, steps: int = 30, seed: int = 0,
               size: int = 256) -> list[Image.Image]:
        assert self.ctx is not None, "call set_identity() first"
        b = cond.shape[0]
        g = torch.Generator(device=self.device).manual_seed(seed)
        x = torch.randn(b, 4, size // 8, size // 8, generator=g, device=self.device)
        self.sched.set_timesteps(steps)
        x = x * self.sched.init_noise_sigma
        ctx = torch.cat([self.uncond.expand(b, -1, -1), self.ctx.expand(b, -1, -1)])
        for t in self.sched.timesteps:
            xin = self.sched.scale_model_input(torch.cat([x, x]), t).half()
            eu, ec = self.unet(xin, t, encoder_hidden_states=ctx).sample.float().chunk(2)
            x = self.sched.step(eu + guidance * (ec - eu), t, x).prev_sample
        img = self.vae.decode((x / 0.18215).half()).sample.float().clamp(-1, 1)
        arr = ((img + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(a) for a in arr]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--data", default="outputs/eargen_v2/data")
    ap.add_argument("--out", default="outputs/dreambooth_baseline/model")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--benchmark", type=int, default=0, help="run N steps, report speed/memory, exit")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
