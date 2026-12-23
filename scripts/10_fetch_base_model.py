#!/usr/bin/env python
"""
Download a diffusers-format Stable Diffusion base model for EarSynth.

This is optional, but very useful on clusters/HPC systems where the training
job itself should not depend on internet access.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.model_resolver import get_hf_token
from utils.paths import repo_root, resolve_path


ALLOW_PATTERNS = [
    "model_index.json",
    "scheduler/*",
    "text_encoder/*",
    "tokenizer/*",
    "unet/*",
    "vae/*",
    "*.json",
    "*.txt",
    "*.model",
    "*.safetensors",
    "*.bin",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the diffusion base model used by EarSynth")
    parser.add_argument("--repo", default="sd2-community/stable-diffusion-2-1-base")
    parser.add_argument("--dest", default="./weights/sd2-community/stable-diffusion-2-1-base")
    parser.add_argument("--token", default=None)
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        raise ImportError(
            "huggingface_hub is required for this helper script. Install requirements.txt first."
        ) from exc

    dest = resolve_path(args.dest, base=repo_root())
    dest.mkdir(parents=True, exist_ok=True)

    token = args.token or get_hf_token(None)
    print(f"Downloading {args.repo} to {dest}")
    snapshot_download(
        repo_id=args.repo,
        local_dir=str(dest),
        local_dir_use_symlinks=False,
        token=token,
        allow_patterns=ALLOW_PATTERNS,
        resume_download=True,
    )
    print("\nDone.")
    print(f"Set diffusion.base_model_local_dir: {dest}")
    print("or export EARSYNTH_SD_MODEL to the same folder before running stage 4.")


if __name__ == "__main__":
    main()
