"""
models/diffusion.py
Identity-conditioned latent diffusion wrapper.

Key fix in this revision:
The previous "triplet identity loss" was computed only on frozen real-image
embeddings and therefore had zero gradient with respect to the diffusion model.
It looked like an identity loss in the logs, but it did not actually train the
model to preserve identity.

This version adds a differentiable identity-consistency loss by decoding the
predicted x0 estimate and passing it through the frozen ear encoder. Gradients
flow back into the UNet and identity projector through the generated image.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.model_resolver import load_diffusion_components


class IdentityProjector(nn.Module):
    def __init__(self, id_dim: int = 512, num_tokens: int = 4, output_dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.num_tokens = num_tokens
        self.dropout = nn.Dropout(p=dropout)
        self.proj = nn.Sequential(
            nn.Linear(id_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, num_tokens * output_dim),
        )
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, identity_emb: torch.Tensor, dropout_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        emb = self.dropout(identity_emb)
        tokens = self.proj(emb)
        tokens = tokens.reshape(-1, self.num_tokens, tokens.shape[-1] // self.num_tokens)
        tokens = self.norm(tokens)
        if dropout_mask is not None:
            tokens = tokens * (~dropout_mask).float().view(-1, 1, 1)
        return tokens


class IdentityCrossAttention(nn.Module):
    def __init__(self, query_dim: int, id_token_dim: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        head_dim = query_dim // num_heads
        self.scale = head_dim ** -0.5
        self.to_q = nn.Linear(query_dim, query_dim, bias=False)
        self.to_k = nn.Linear(id_token_dim, query_dim, bias=False)
        self.to_v = nn.Linear(id_token_dim, query_dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(query_dim, query_dim), nn.Dropout(0.0))
        self.scale_factor = nn.Parameter(torch.zeros(1))

    def forward(self, hidden_states: torch.Tensor, id_tokens: torch.Tensor) -> torch.Tensor:
        B, S, D = hidden_states.shape
        H = self.num_heads
        q = self.to_q(hidden_states).reshape(B, S, H, D // H).transpose(1, 2)
        k = self.to_k(id_tokens).reshape(B, -1, H, D // H).transpose(1, 2)
        v = self.to_v(id_tokens).reshape(B, -1, H, D // H).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        out = torch.matmul(attn.softmax(dim=-1), v).transpose(1, 2).reshape(B, S, D)
        return self.to_out(out) * self.scale_factor.tanh()


class TripletIdentityLoss(nn.Module):
    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin

    def forward(self, anchor_emb: torch.Tensor, positive_emb: torch.Tensor, negative_emb: torch.Tensor) -> torch.Tensor:
        d_pos = 1.0 - F.cosine_similarity(anchor_emb, positive_emb, dim=1)
        d_neg = 1.0 - F.cosine_similarity(anchor_emb, negative_emb, dim=1)
        return F.relu(d_pos - d_neg + self.margin).mean()


class EarDiffModel(nn.Module):
    def __init__(
        self,
        base_model: str = "sd2-community/stable-diffusion-2-1-base",
        id_dim: int = 512,
        id_num_tokens: int = 4,
        id_dropout_prob: float = 0.10,
        local_files_only: bool = False,
        cfg=None,
    ):
        super().__init__()
        self.id_dropout_prob = id_dropout_prob

        try:
            from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
            from transformers import CLIPTextModel, CLIPTokenizer
        except Exception as exc:  # pragma: no cover - depends on optional packages
            raise ImportError(
                "Diffusion components require diffusers and transformers. "
                "Install requirements.txt before running stages 4-5."
            ) from exc

        effective_cfg = cfg
        if effective_cfg is None:
            class _CfgNode(dict):
                def __getattr__(self, key):
                    try:
                        return self[key]
                    except KeyError as inner_exc:
                        raise AttributeError(key) from inner_exc

            effective_cfg = _CfgNode(
                diffusion=_CfgNode(
                    base_model=base_model,
                    base_model_fallbacks=[],
                    base_model_local_dir=None,
                    base_model_local_dir_fallbacks=[],
                    local_files_only=local_files_only,
                    cache_dir=None,
                    huggingface_token_env="HF_TOKEN",
                    identity_margin=0.10,
                ),
                data=_CfgNode(image_size=128),
            )

        resolved = load_diffusion_components(
            effective_cfg,
            CLIPTokenizer,
            CLIPTextModel,
            AutoencoderKL,
            UNet2DConditionModel,
            DDPMScheduler,
            local_files_only=local_files_only,
        )
        self.pretrained_source = resolved["source"]
        self.pretrained_source_is_local = bool(resolved["is_local"])
        self.pretrained_local_files_only = bool(resolved["local_files_only"])

        self.tokenizer = resolved["tokenizer"]
        self.text_encoder = resolved["text_encoder"]
        self.vae = resolved["vae"]
        self.unet = resolved["unet"]
        self.noise_scheduler = resolved["scheduler"]
        self.vae_scale_factor = int(2 ** (len(getattr(self.vae.config, "block_out_channels", [1, 1, 1, 1])) - 1))
        self.identity_margin = float(effective_cfg.diffusion.get("identity_margin", 0.10))

        default_image_size = None
        if hasattr(effective_cfg, "diffusion"):
            default_image_size = effective_cfg.diffusion.get("generation_image_size")
        if default_image_size is None and hasattr(effective_cfg, "data"):
            default_image_size = effective_cfg.data.get("image_size")
        if default_image_size is None:
            default_image_size = int(getattr(self.unet.config, "sample_size", 64) * self.vae_scale_factor)
        self.default_generation_image_size = int(default_image_size)

        for p in self.vae.parameters():
            p.requires_grad_(False)
        for p in self.text_encoder.parameters():
            p.requires_grad_(False)

        text_embed_dim = self.text_encoder.config.hidden_size
        self.id_projector = IdentityProjector(
            id_dim=id_dim,
            num_tokens=id_num_tokens,
            output_dim=text_embed_dim,
            dropout=float(id_dropout_prob),
        )

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            latents = self.vae.encode(images).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor
        return latents

    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        latents = latents / self.vae.config.scaling_factor
        return self.vae.decode(latents).sample

    def encode_text(self, prompts: list[str], device) -> torch.Tensor:
        tokens = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        with torch.no_grad():
            return self.text_encoder(tokens).last_hidden_state

    def prepare_encoder_images(self, images_01: torch.Tensor, image_size: int) -> torch.Tensor:
        images_01 = F.interpolate(images_01, size=(int(image_size), int(image_size)), mode="bilinear", align_corners=False)
        mean = torch.tensor([0.485, 0.456, 0.406], device=images_01.device, dtype=images_01.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=images_01.device, dtype=images_01.dtype).view(1, 3, 1, 1)
        return (images_01 - mean) / std

    def predict_x0_from_noise(self, noisy_latents: torch.Tensor, noise_pred: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(device=noisy_latents.device, dtype=noisy_latents.dtype)
        alpha_bar = alphas_cumprod[timesteps.long()].view(-1, 1, 1, 1)
        sqrt_alpha_bar = alpha_bar.sqrt().clamp(min=1e-6)
        sqrt_one_minus_alpha_bar = (1.0 - alpha_bar).clamp(min=1e-6).sqrt()
        pred_x0 = (noisy_latents - sqrt_one_minus_alpha_bar * noise_pred) / sqrt_alpha_bar
        return pred_x0

    def compute_identity_consistency(
        self,
        noisy_latents: torch.Tensor,
        noise_pred: torch.Tensor,
        timesteps: torch.Tensor,
        target_id_emb: torch.Tensor,
        negative_id_emb: torch.Tensor,
        dropout_mask: torch.Tensor,
        id_encoder,
        encoder_image_size: int,
        max_identity_loss_batch: Optional[int] = None,
    ) -> dict[str, torch.Tensor]:
        zero = noise_pred.sum() * 0.0
        valid_indices = (~dropout_mask).nonzero(as_tuple=True)[0]
        if valid_indices.numel() == 0 or id_encoder is None:
            return {
                "id_consistency_loss": zero,
                "id_margin_loss": zero,
                "mean_target_cosine": zero,
                "mean_negative_cosine": zero,
            }

        if max_identity_loss_batch is not None and int(max_identity_loss_batch) > 0:
            valid_indices = valid_indices[: int(max_identity_loss_batch)]

        pred_x0 = self.predict_x0_from_noise(noisy_latents[valid_indices], noise_pred[valid_indices], timesteps[valid_indices])
        decoded = self.decode_latents(pred_x0)
        decoded_01 = (decoded.clamp(-1, 1) + 1.0) / 2.0
        encoder_input = self.prepare_encoder_images(decoded_01, image_size=int(encoder_image_size))
        gen_emb = id_encoder(encoder_input)

        target = F.normalize(target_id_emb[valid_indices], p=2, dim=1)
        negative = F.normalize(negative_id_emb[valid_indices], p=2, dim=1)

        target_cos = F.cosine_similarity(gen_emb, target, dim=1)
        negative_cos = F.cosine_similarity(gen_emb, negative, dim=1)

        id_consistency_loss = (1.0 - target_cos).mean()
        id_margin_loss = F.relu(negative_cos - target_cos + float(self.identity_margin)).mean()
        return {
            "id_consistency_loss": id_consistency_loss,
            "id_margin_loss": id_margin_loss,
            "mean_target_cosine": target_cos.mean(),
            "mean_negative_cosine": negative_cos.mean(),
        }

    def forward(
        self,
        anchor_images: torch.Tensor,
        positive_images: torch.Tensor,
        negative_images: torch.Tensor,
        anchor_id_emb: torch.Tensor,
        positive_id_emb: torch.Tensor,
        negative_id_emb: torch.Tensor,
        prompts: list[str],
        device: torch.device,
        id_encoder=None,
        encoder_image_size: Optional[int] = None,
        max_identity_loss_batch: Optional[int] = None,
    ) -> dict[str, torch.Tensor]:
        B = anchor_images.shape[0]
        dropout_mask = torch.rand(B, device=device) < self.id_dropout_prob
        target_id_emb = F.normalize(anchor_id_emb + positive_id_emb, p=2, dim=1)
        negative_id_emb = F.normalize(negative_id_emb, p=2, dim=1)

        latents = self.encode_image(anchor_images)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (B,), device=device)
        noise = torch.randn_like(latents)
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        text_emb = self.encode_text(prompts, device)
        id_tokens = self.id_projector(target_id_emb, dropout_mask)
        combined_emb = torch.cat([text_emb, id_tokens], dim=1)
        noise_pred = self.unet(noisy_latents, timesteps, encoder_hidden_states=combined_emb).sample
        recon_loss = F.mse_loss(noise_pred, noise)

        identity_metrics = self.compute_identity_consistency(
            noisy_latents=noisy_latents,
            noise_pred=noise_pred,
            timesteps=timesteps,
            target_id_emb=target_id_emb,
            negative_id_emb=negative_id_emb,
            dropout_mask=dropout_mask,
            id_encoder=id_encoder,
            encoder_image_size=int(encoder_image_size or self.default_generation_image_size),
            max_identity_loss_batch=max_identity_loss_batch,
        )

        return {
            "recon_loss": recon_loss,
            **identity_metrics,
        }

    def _resolve_generation_size(self, image_size: Optional[int]) -> int:
        resolved = int(image_size or self.default_generation_image_size)
        resolved = max(self.vae_scale_factor * 2, resolved)
        latent_side = max(8, int(round(resolved / float(self.vae_scale_factor))))
        return int(latent_side * self.vae_scale_factor)

    @torch.no_grad()
    def generate(
        self,
        identity_emb: torch.Tensor,
        prompt: str | list[str],
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        negative_prompt: Optional[str | list[str]] = None,
        image_size: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        device: str = "cuda",
    ) -> torch.Tensor:
        self.eval()
        if isinstance(prompt, str):
            prompt = [prompt] * identity_emb.shape[0]
        B = identity_emb.shape[0]
        if negative_prompt is None:
            negative_prompt = [""] * B
        elif isinstance(negative_prompt, str):
            negative_prompt = [negative_prompt] * B

        identity_emb = F.normalize(identity_emb.to(device), p=2, dim=1)
        text_emb = self.encode_text(prompt, device)
        uncond_emb = self.encode_text(negative_prompt, device)
        id_tokens = self.id_projector(identity_emb)
        cond_emb = torch.cat([text_emb, id_tokens], dim=1)
        uncond_combined = torch.cat([uncond_emb, torch.zeros_like(id_tokens)], dim=1)

        target_image_size = self._resolve_generation_size(image_size)
        latent_h = target_image_size // self.vae_scale_factor
        latents = torch.randn((B, self.unet.config.in_channels, latent_h, latent_h), generator=generator, device=device)
        self.noise_scheduler.set_timesteps(num_inference_steps)
        for t in self.noise_scheduler.timesteps:
            latent_input = torch.cat([latents] * 2)
            if isinstance(t, torch.Tensor) and t.ndim > 0:
                t_input = t.repeat(2 * B).to(device)
            else:
                t_input = torch.tensor([int(t)] * (2 * B), device=device)
            combined = torch.cat([uncond_combined, cond_emb], dim=0)
            noise_pred = self.unet(latent_input, t_input, encoder_hidden_states=combined).sample
            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
            guided = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
            latents = self.noise_scheduler.step(guided, t, latents).prev_sample
        images = self.decode_latents(latents)
        return (images.clamp(-1, 1) + 1) / 2

    @torch.no_grad()
    def generate_img2img(
        self,
        identity_emb: torch.Tensor,
        init_images: torch.Tensor,
        prompt: str | list[str],
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        strength: float = 0.45,
        negative_prompt: Optional[str | list[str]] = None,
        generator: Optional[torch.Generator] = None,
        device: str = "cuda",
    ) -> torch.Tensor:
        self.eval()
        if isinstance(prompt, str):
            prompt = [prompt] * identity_emb.shape[0]
        B = identity_emb.shape[0]
        if negative_prompt is None:
            negative_prompt = [""] * B
        elif isinstance(negative_prompt, str):
            negative_prompt = [negative_prompt] * B

        identity_emb = F.normalize(identity_emb.to(device), p=2, dim=1)
        init_images = init_images.to(device=device, dtype=next(self.unet.parameters()).dtype)
        text_emb = self.encode_text(prompt, device)
        uncond_emb = self.encode_text(negative_prompt, device)
        id_tokens = self.id_projector(identity_emb)
        cond_emb = torch.cat([text_emb, id_tokens], dim=1)
        uncond_combined = torch.cat([uncond_emb, torch.zeros_like(id_tokens)], dim=1)

        init_latents = self.encode_image(init_images)
        self.noise_scheduler.set_timesteps(num_inference_steps)
        timesteps_all = self.noise_scheduler.timesteps
        strength = float(max(0.0, min(1.0, strength)))
        denoise_steps = max(1, min(int(num_inference_steps), int(round(num_inference_steps * strength))))
        t_start = max(int(num_inference_steps) - denoise_steps, 0)
        timesteps = timesteps_all[t_start:]
        latent_timestep = timesteps[:1].to(device).repeat(B)
        noise = torch.randn(init_latents.shape, generator=generator, device=device, dtype=init_latents.dtype)
        latents = self.noise_scheduler.add_noise(init_latents, noise, latent_timestep)

        for t in timesteps:
            latent_input = torch.cat([latents] * 2)
            if isinstance(t, torch.Tensor) and t.ndim > 0:
                t_input = t.repeat(2 * B).to(device)
            else:
                t_input = torch.tensor([int(t)] * (2 * B), device=device)
            combined = torch.cat([uncond_combined, cond_emb], dim=0)
            noise_pred = self.unet(latent_input, t_input, encoder_hidden_states=combined).sample
            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
            guided = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
            latents = self.noise_scheduler.step(guided, t, latents).prev_sample

        images = self.decode_latents(latents)
        return (images.clamp(-1, 1) + 1) / 2
