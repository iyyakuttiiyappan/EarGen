# Reproducing the paper

All commands run from the repository root.

```bash
bash scripts/reproduce_all.sh          # steps A to H, in order
FROM=D bash scripts/reproduce_all.sh   # resume at a step
```

The steps run one after another, so GPU jobs never overlap. Every output goes under `outputs/`.

## 1. Data and weights

**Datasets.** Obtain the four datasets from their providers. Each one goes under its own identity folders:

```
data/train_data/EarVN1/<identity>/*.jpg     164 identities, 28,412 images (EarVN1.0)
data/train_data/AMI/<identity>/*            100 identities
data/train_data/IITDelhi/<identity>/*       125 identities
data/train_data/UERC/<identity>/*           1,310 identities
data/test_data/...                          the same four folders (a copy or symlinks)
```

Each split is defined by a manifest, so `train_data` and `test_data` hold the same files:

- Training uses only EarVN1.0 identities.
- AMI, IITDelhi and UERC are used only for testing.
- EarVN1.0 is tested on 33 held-out identities that no model is trained on (`data/test_data_clean`, written in step A).

**Pretrained weights.** The training scripts load these from the Hugging Face cache with `local_files_only=True`, so download them first:

```bash
huggingface-cli download sd2-community/stable-diffusion-2-1-base          # EarGen
huggingface-cli download stabilityai/sd-vae-ft-mse                         # EarGen, DreamBooth-LoRA
huggingface-cli download stable-diffusion-v1-5/stable-diffusion-v1-5       # DreamBooth-LoRA
```

**Vec2Face** (Vec2Ear baseline only). Clone https://github.com/HaiyuWu/vec2face next to this repository, so that it sits at `../baselines/vec2face`. Then run its `download_vec2face_weights.py`. You should end up with `weights/vec2face_generator.pth` and `lpips/vgg.pth`.

The ImageNet weights of the ResNet-50 backbone (timm) and of the FID Inception network (torch-fidelity) download automatically.

## 2. Steps

| Step | What runs | Main outputs | Paper |
|---|---|---|---|
| **A** | base pipeline (`run_pipeline.py`, `configs/earvn_source.yaml`, stages 1–2): data preparation, side classifier, **base encoder** trained on 22,361 EarVN1.0 images. `23`/`25`: base run with the 131 training identities and the external benchmark. `39 clean_testset`: leak-free EarVN1.0 test set | `outputs/earsynth_earvn`, `outputs/earsynth_diffusion_img2img_realid_stage7strong`, `data/test_data_clean` | base encoder = independent *judge* |
| **B** | `40`: EarGen training set (16,073 training and 1,572 held-out images of 131 identities). `39 real_manifests`. `44`+`46` on all real images: the **clean conditioning encoder** `real_131xall`, and `real_131x24` | `outputs/eargen_v1/data`, `outputs/verifiers/real_131x*` | Table 3, real rows |
| **C** | `50`: EarGen data and training (40k steps). `51`: audit, judge, 131 × 120 generation with filters, verifiers. `52`: 72-epoch control and seeds 43/44. `53`: 50 × 5 pilot scale. `65`: seeds for the remaining rows | `outputs/eargen_v2/{model,eval,gen_realid_131x120}`, `outputs/verifiers/gen2_*`, `real_plus_gen2*` | Table 1, Table 3, Table 6 (EarGen rows), Fig. 2 |
| **D** | retrained baselines with EarGen's data, encoder, budget and filters: IDiff-style (`55`/`56`), DreamBooth-LoRA (`57` + `59`), Vec2Ear (`58` + `59`) | `outputs/{idiff,dreambooth,vec2ear}_baseline`, `outputs/verifiers/{idiff,dreambooth,vec2ear}_*` | Table 6 |
| **E** | `61`/`62`: real plus DreamBooth-LoRA, Vec2Ear, augmentation and low-data mixes; EarGen without the identity filter; `63` image quality. `64`: own-embedding (self) conditioning ablation. `65 dreambooth` / `65 baselines` / `65 nofilter`: seeds 43/44 for the DreamBooth-LoRA rows (incl. 50 × 5), the IDiff-style and Vec2Ear rows (3-seed column of Table 6), and the identity-filter ablation | `outputs/extra_controls`, `outputs/eargen_nofilter`, `outputs/eargen_selfcond` | Table 4, Table 5, Sec. 5.4 |
| **F** | `54`: masked views under the full-image encoders. `67`/`68`: encoders trained on ear-only and context-only images. `69`: rerun with seed 43 (see *Known issues*). `71`: ear-only Rank-1 for larger ellipses | `outputs/eargen_v2/eval/context_shortcut.json`, `outputs/masked_encoders/masked_encoders.json` | Table 2 |
| **G** | EarGen v1 (conditioned on the base encoder): `49` new-identity sampling probe, `47` new-identity verifier | `outputs/eargen_v1/{newid_sampling_probe.json,gen_newid_500x24}` | Sec. 5.4, *New identities* |
| **H** | figures and tables | `outputs/figures/*.png`, `outputs/paper_tables.json` | Figs. 1–4, Tables 3, 4, 6 |

Script numbers refer to `scripts/NN_*.py` or `scripts/NN_*.sh`.

Measured on one RTX 4090:

- **EarGen training** (40k steps): about 4 h.
- **Generating 131 × 120 filtered images:** about 1.3 h.
- **One verifier** (36 epochs plus both benchmarks): 10–25 min, depending on the training-set size.

The paper trains about 50 verifiers, so the full reproduction takes several days.

## 3. Where each number comes from

**Tables 3, 4 and 6** come from `python scripts/70_paper_tables.py`. That script reads the following for every verifier run:

- `outputs/verifiers/<run>/external_benchmark/results/summary.csv` for AMI, IITDelhi and UERC;
- `outputs/verifiers/<run>/external_benchmark_clean/results/summary.csv` for the leak-free EarVN1.0.

It uses the row `model == verification_stage7`; EER, template EER and Rank-1 are averaged over the four datasets. "Mean EER, 3 seeds" is the mean ± sample standard deviation over the runs `<run>`, `<run>_s43` and `<run>_s44`, i.e. verifier seeds 42, 43 and 44.

**Other tables and claims:**

- **Table 1:** `outputs/eargen_v2/eval/step040000_g3/summary.json` (from `42`) and `judge_summary.json` (from `45`).
- **Table 2:** `outputs/eargen_v2/eval/context_shortcut.json` (clean-encoder and judge columns) and `outputs/masked_encoders/masked_encoders.json` (trained-on-view columns). The ellipse-size numbers in Sec. 5.1 come from `outputs/eargen_v2/eval/mask_size_sweep.json`.
- **Table 5:** `outputs/extra_controls/image_quality.json`.
- **Filter acceptance** (14,923 accepted images, 131 identities): `outputs/eargen_v2/gen_realid_131x120/report.json`.

**Run names in Table 3:**

| Row | Run |
|---|---|
| Real, 24 per identity | `real_131x24` |
| EarGen only, 24 per identity | `gen2_131x24` |
| Real, all | `real_131xall` |
| EarGen only, all | `gen2_131x120` |
| Real + EarGen | `real_plus_gen2` |
| Real, 72 epochs | `real_131xall_72ep` |

The run names of Tables 4 and 6 are listed at the top of `scripts/70_paper_tables.py`. The three-seed means in Sec. 5.4 are the runs `dreambooth_131x120`, `dreambooth_131x24`, `real_plus_db`, `{gen2,dreambooth}_50x5_r50`, `nofilt_131x120`, `nofilt_131x24` and `real_plus_nofilt` with their `_s43`/`_s44` runs (`70_paper_tables.py` prints them).

## 4. Known issues

- **Training collapse.** A verifier run occasionally collapses to a constant embedding. You can recognize it in the training log: on the last line, `grep "INFO: Epoch 36:"` shows `val_gap` ≈ 0, and the ArcFace loss stays near 12.6. A healthy run has `val_gap` ≥ 0.03. This happened in two of our runs:
  - The **context-only encoder with seed 42.** The paper reports the seed-43 rerun (`masked_context_s43`, selected via `MASKED_CONTEXT=masked_context_s43`).
  - **Real + strongly augmented copies** (`real_plus_aug`), with seeds 42 and 43. The cause was not isolated (strong augmentation adds mirroring, grayscale and blur at once). The paper's augmentation control uses mild augmentation without these (`real_plus_augmild`).

  Check every run for this before using its numbers.
- **Nondeterminism.** cuDNN and the diffusion sampling are not bitwise deterministic. Expect verifier EERs within about the seed spread of Table 3 (up to about 0.9 points in mean EER), not identical digits.
- **Absolute paths.** Manifests store absolute image paths. Rebuild them with the scripts (`39`, `51`, `56`, `59`, `61`) rather than copying them between machines.
