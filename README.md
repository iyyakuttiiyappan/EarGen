# EarGen: diffusion-generated synthetic ear images for cross-dataset recognition

Code for the paper *Diffusion-Generated Synthetic Ear Images for Cross-Dataset Recognition* (IJCB 2026).

EarGen is an identity-conditioned latent diffusion model for ear images:

- **Base model:** Stable Diffusion 2.1-base, fully fine-tuned at 256 px.
- **Identity conditioning:** four identity tokens are computed from an ear-encoder embedding.
- **Against memorization:** each training image is conditioned on the mean embedding of *other* images of the same identity (subset-mean conditioning).
- **Generation:** samples are generated from pure noise with classifier-free guidance on identity.
- **Filtering:** samples are kept only if they pass an identity filter, a near-copy filter and a duplicate filter.

The generated images are used to train ResNet-50 ear verifiers. Those verifiers are evaluated across datasets on EarVN1.0, AMI, IITDelhi and UERC.

This repository contains code only: no datasets, model weights or generated images. To rerun every experiment in the paper, follow **[REPRODUCE.md](REPRODUCE.md)**.

## Layout

| Path | Contents |
|---|---|
| `scripts/41_train_eargen.py` | EarGen model and training |
| `scripts/42_eval_eargen.py`, `scripts/45_judge_eargen_samples.py` | sampling, identity and novelty audit (Table 1) |
| `scripts/43_generate_eargen_dataset.py` | generation with the identity, near-copy and duplicate filters |
| `scripts/44_train_verifier_on_manifest.sh` | trains a verifier on any manifest (identity → image paths), then benchmarks it |
| `scripts/46_clean_earvn_benchmark.sh` | leak-free EarVN1.0 benchmark (33 identities no model is trained on) |
| `scripts/54_context_shortcut_test.py`, `scripts/67_masked_encoders.py`, `scripts/71_mask_size_sweep.py` | ear vs. context (Table 2, Sec. 5.1) |
| `scripts/55_*`, `scripts/57_*`, `scripts/58_*` | IDiff-style, DreamBooth-LoRA and Vec2Ear baselines, retrained under EarGen's data and budget (Table 6) |
| `scripts/61_*`, `scripts/62_*`, `scripts/63_*` | controls (Table 4) and image quality (Table 5) |
| `scripts/70_paper_tables.py` | prints Tables 3, 4 and 6 from the run outputs |
| `scripts/reproduce_all.sh` | runs everything, in order |
| `scripts/run_pipeline.py` + `data/`, `models/`, `training/`, `evaluation/`, `filtering/`, `generation/`, `utils/` | base pipeline: data preparation, encoder training (ArcFace + triplet), external benchmark |
| `configs/` | configuration chain of the base run; per-verifier configs are written by `scripts/44` and `scripts/46` |
| `tests/` | unit tests (`python -m pytest tests`) |

## Setup

```bash
conda create -n eargen python=3.13 && conda activate eargen
pip install -r requirements.txt
python -m pytest -q tests        # 60 tests, CPU only, a few seconds
```

Tested on one NVIDIA RTX 4090 (24 GB) with CUDA 13. The datasets and pretrained weights to download are listed in [REPRODUCE.md](REPRODUCE.md#1-data-and-weights).

## Use of generated images

EarGen generates new images of its 131 *training* identities, not new identities. Its samples are therefore not anonymized: treat them as biometric data of the real subjects, under the licenses of the source datasets.

## Citation

```bibtex
@inproceedings{eargen2026,
  title     = {Diffusion-Generated Synthetic Ear Images for Cross-Dataset Recognition},
  booktitle = {IEEE International Joint Conference on Biometrics (IJCB)},
  year      = {2026}
}
```
