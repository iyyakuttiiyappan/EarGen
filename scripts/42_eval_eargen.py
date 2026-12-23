#!/usr/bin/env python
"""Sample from an EarGen checkpoint (from pure noise) and audit the samples.

For each of the 131 training identities, n images are generated with identity
classifier-free guidance, conditioned on the identity prototype (normalized mean
embedding of its *training* images). Audit, all with the real-data base encoder:

identity  : closed-set Rank-1 of each sample against prototypes built from the
            held-out real images (never seen by the generator); reference = each
            held-out real image against leave-one-out held-out prototypes.
            Also mean genuine cosine to held-out images of the same identity.
novelty   : (a) is the nearest of all training images (embedding) of the same
            identity, and its cosine; (b) pixel SSIM to the closest training image
            of the same identity (closest by 64x64 grayscale L2); reference = the
            same quantities for held-out real images.
visual    : a grid of held-out real images vs. samples.

Writes outputs/eargen_v1/eval/<tag>/{samples/, summary.json, rows.json, grid.png}.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import extract_embeddings  # noqa: E402
from models.encoder import load_encoder  # noqa: E402
from utils.config import load_config  # noqa: E402

_spec = importlib.util.spec_from_file_location("eargen_train", ROOT / "scripts/41_train_eargen.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

RUN = ROOT / "outputs/earsynth_diffusion_img2img_realid_stage7strong"


class EarGen:
    """Loads an EarGen checkpoint and samples with identity CFG."""

    def __init__(self, ckpt: Path, device: str = "cuda"):
        from diffusers import AutoencoderKL, DPMSolverMultistepScheduler
        from safetensors.torch import load_file

        tok, te, _, unet, _ = T.load_components(device)
        self.text_ctx = T.encode_prompt(tok, te, device)
        del te
        unet.load_state_dict({k: v.float() for k, v in load_file(str(ckpt / "unet_ema.safetensors")).items()})
        self.unet = unet.to(device, dtype=torch.float16).eval()
        self.idtok = T.IdTokens().to(device)
        self.idtok.load_state_dict(load_file(str(ckpt / "idtokens_ema.safetensors")))
        self.idtok.eval()
        self.vae = AutoencoderKL.from_pretrained(T.VAE, local_files_only=True).to(device, dtype=torch.float16)
        self.sched = DPMSolverMultistepScheduler.from_pretrained(T.SD, subfolder="scheduler", local_files_only=True)
        self.device = device

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, guidance: float = 3.0, steps: int = 30, seed: int = 0,
               size: int = 256) -> list[Image.Image]:
        b = cond.shape[0]
        g = torch.Generator(device=self.device).manual_seed(seed)
        x = torch.randn(b, 4, size // 8, size // 8, generator=g, device=self.device)
        self.sched.set_timesteps(steps)
        x = x * self.sched.init_noise_sigma
        idt = self.idtok(cond.to(self.device).float()).half()
        ctx_c = torch.cat([self.text_ctx.half().expand(b, -1, -1), idt], 1)
        ctx_u = torch.cat([self.text_ctx.half().expand(b, -1, -1), torch.zeros_like(idt)], 1)
        ctx = torch.cat([ctx_u, ctx_c])
        for t in self.sched.timesteps:
            xin = self.sched.scale_model_input(torch.cat([x, x]), t).half()
            eu, ec = self.unet(xin, t, encoder_hidden_states=ctx).sample.float().chunk(2)
            x = self.sched.step(eu + guidance * (ec - eu), t, x).prev_sample
        img = self.vae.decode((x / 0.18215).half()).sample.float().clamp(-1, 1)
        arr = ((img + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(a) for a in arr]


def small_gray(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("L").resize((64, 64)), dtype=np.float32).ravel()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--data", default="outputs/eargen_v1/data")
    ap.add_argument("--per_id", type=int, default=4)
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--max_ids", type=int, default=131)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--encoder", default="outputs/earsynth_diffusion_img2img_realid_stage7strong/checkpoints/earid_encoder.pth",
                    help="identity encoder for filtering/auditing; use the one the generator was conditioned on")
    args = ap.parse_args()

    ckpt = ROOT / args.ckpt
    tag = args.tag or f"{ckpt.name}_g{args.guidance:g}"
    out = ckpt.parent.parent / "eval" / tag  # outputs/eargen_vX/eval/<tag>
    (out / "samples").mkdir(parents=True, exist_ok=True)
    data = ROOT / args.data
    index = json.load(open(data / "index.json"))
    embs = torch.from_numpy(np.load(data / "embeddings.npy"))
    recs = index["records"]
    ids = index["identities"][: args.max_ids]
    tr = {i: [k for k, r in enumerate(recs) if r["identity"] == i and r["split"] == "train"] for i in ids}
    ho = {i: [k for k, r in enumerate(recs) if r["identity"] == i and r["split"] == "holdout"] for i in ids}

    gen = EarGen(ckpt, args.device)
    rows = []
    for n, iid in enumerate(ids):
        proto = F.normalize(embs[tr[iid]].mean(0), dim=0)
        imgs = gen.sample(proto.unsqueeze(0).repeat(args.per_id, 1), args.guidance, args.steps, seed=1000 + n)
        for s, im in enumerate(imgs):
            rel = f"samples/{iid}/{s:02d}.jpg"
            (out / "samples" / iid).mkdir(exist_ok=True)
            im.save(out / rel, quality=95)
            rows.append({"identity": iid, "path": rel})
    del gen
    torch.cuda.empty_cache()

    cfg = load_config(ROOT / "configs/diffusion_img2img_realid_stage7strong_earvn.yaml")
    enc = load_encoder(str(ROOT / args.encoder), cfg, device=args.device,
                       backbone=cfg.encoder.backbone, embedding_dim=int(cfg.encoder.embedding_dim))
    enc.eval()
    g_emb = F.normalize(extract_embeddings([out / r["path"] for r in rows], enc, 224, args.device), dim=1)
    id_index = {i: k for k, i in enumerate(ids)}
    ho_protos = torch.stack([F.normalize(embs[ho[i]].mean(0), dim=0) for i in ids])

    # Reference: held-out real images against leave-one-out held-out prototypes.
    ref_r1, ref_gen_cos, ref_nn_cos, ref_ssim = [], [], [], []
    for i in ids:
        for k in ho[i]:
            others = [j for j in ho[i] if j != k]
            protos = ho_protos.clone()
            protos[id_index[i]] = F.normalize(embs[others].mean(0), dim=0)
            ref_r1.append(int((protos @ embs[k]).argmax()) == id_index[i])
            ref_gen_cos.append(float((embs[others] @ embs[k]).mean()))
            ref_nn_cos.append(float((embs[tr[i]] @ embs[k]).max()))

    gray_cache: dict[int, np.ndarray] = {}

    def nearest_train_ssim(iid: str, img_path: Path) -> float:
        q = small_gray(img_path)
        cands = tr[iid]
        for k in cands:
            if k not in gray_cache:
                gray_cache[k] = small_gray(data / recs[k]["path"])
        best = min(cands, key=lambda k: float(((gray_cache[k] - q) ** 2).sum()))
        a = np.asarray(Image.open(img_path).convert("RGB").resize((256, 256)))
        b = np.asarray(Image.open(data / recs[best]["path"]).convert("RGB").resize((256, 256)))
        return float(structural_similarity(a, b, channel_axis=2, data_range=255))

    for i in ids:
        for k in ho[i][:4]:
            ref_ssim.append(nearest_train_ssim(i, data / recs[k]["path"]))

    all_tr = [k for i in ids for k in tr[i]]
    tr_ids = np.array([recs[k]["identity"] for k in all_tr])
    tr_emb = embs[all_tr]
    for r, e in zip(rows, g_emb):
        iid = r["identity"]
        s = ho_protos @ e
        r["rank1_correct"] = int(s.argmax()) == id_index[iid]
        r["cos_holdout_same_id"] = float((embs[ho[iid]] @ e).mean())
        sims = tr_emb @ e
        r["nn_train_cos"] = float(sims.max())
        r["nn_train_same_id"] = bool(tr_ids[int(sims.argmax())] == iid)
        r["nn_train_ssim_same_id"] = nearest_train_ssim(iid, out / r["path"])

    def m(key, src=rows):
        return float(np.mean([x[key] for x in src]))

    summary = {
        "ckpt": str(ckpt.relative_to(ROOT)), "guidance": args.guidance, "steps": args.steps,
        "num_samples": len(rows), "num_ids": len(ids), "chance_rank1": 1 / len(ids),
        "gen_rank1_vs_holdout": m("rank1_correct"),
        "ref_real_holdout_rank1": float(np.mean(ref_r1)),
        "gen_cos_holdout_same_id": m("cos_holdout_same_id"),
        "ref_real_cos_holdout_same_id": float(np.mean(ref_gen_cos)),
        "gen_nn_train_cos": m("nn_train_cos"),
        "ref_real_nn_train_cos_same_id": float(np.mean(ref_nn_cos)),
        "gen_nn_train_same_id_rate": m("nn_train_same_id"),
        "gen_nn_train_ssim_same_id": m("nn_train_ssim_same_id"),
        "gen_copy_rate_ssim_gt_0.8": float(np.mean([x["nn_train_ssim_same_id"] > 0.8 for x in rows])),
        "ref_real_nn_train_ssim_same_id": float(np.mean(ref_ssim)),
        "ref_real_copy_rate_ssim_gt_0.8": float(np.mean([x > 0.8 for x in ref_ssim])),
    }
    json.dump(rows, open(out / "rows.json", "w"), indent=1)
    json.dump(summary, open(out / "summary.json", "w"), indent=2)

    # Grid: 8 identities; 3 held-out real | per_id generated.
    sel = ids[:: max(1, len(ids) // 8)][:8]
    cols = 3 + args.per_id
    grid = Image.new("RGB", (cols * 128 + 6, len(sel) * 128), "white")
    for y, iid in enumerate(sel):
        tiles = [data / recs[k]["path"] for k in ho[iid][:3]] + [out / r["path"] for r in rows if r["identity"] == iid]
        for x, p in enumerate(tiles[:cols]):
            grid.paste(Image.open(p).convert("RGB").resize((128, 128)), (x * 128 + (6 if x >= 3 else 0), y * 128))
    grid.save(out / "grid.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
