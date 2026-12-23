#!/usr/bin/env bash
# Run every experiment of the paper in order (see REPRODUCE.md for what each step
# produces and roughly how long it takes on one 24 GB GPU). Steps are sequential so
# GPU jobs never overlap. Re-running skips most finished steps.
#
#   bash scripts/reproduce_all.sh            # everything
#   FROM=C bash scripts/reproduce_all.sh     # start at step C (A ... H)
set -euo pipefail
cd "$(dirname "$0")/.."
FROM="${FROM:-A}"
step() { [[ "$1" > "$FROM" || "$1" == "$FROM" ]]; }
say() { echo "$(date +%T) == $*"; }
ENC=outputs/verifiers/real_131xall/checkpoints/earid_encoder.pth

if step A; then
  say "A. base encoder (judge) and base run"
  python scripts/run_pipeline.py --config configs/earvn_source.yaml --start_stage 1 --end_stage 2
  RUN_EXTERNAL=0 RUN_PROTOCOLS=0 bash scripts/23_run_diffusion_reproduction.sh
  bash scripts/25_stage7strong_from_diffusion_run.sh
  python scripts/39_prepare_eargen_inputs.py clean_testset
fi

if step B; then
  say "B. real-image manifests and clean conditioning encoder"
  python scripts/40_build_eargen_dataset.py --out outputs/eargen_v1/data
  python scripts/39_prepare_eargen_inputs.py real_manifests
  for n in real_131xall real_131x24; do
    bash scripts/44_train_verifier_on_manifest.sh "$n" "outputs/eargen_v1/manifests/$n.json"
    R=outputs/verifiers/$n
    bash scripts/46_clean_earvn_benchmark.sh "$R" "configs/verifier_$n.yaml" "$R/checkpoints/earid_encoder.pth"
  done
fi

if step C; then
  say "C. EarGen: data, training, audit (Table 1), generation, verifiers (Table 3)"
  bash scripts/50_run_eargen_v2.sh
  bash scripts/51_run_eargen_v2_experiments.sh
  python scripts/39_prepare_eargen_inputs.py pilot_manifest
  bash scripts/52_run_gain_controls.sh
  bash scripts/53_run_pilot_scale.sh
  bash scripts/65_seed_repeats.sh
fi

if step D; then
  say "D. retrained baselines (Table 6)"
  bash scripts/56_run_idiff_baseline.sh
  python scripts/57_dreambooth_lora.py train --data outputs/eargen_v2/data --out outputs/dreambooth_baseline/model
  bash scripts/59_eval_baseline.sh dreambooth dreambooth outputs/dreambooth_baseline/model/step040000
  python scripts/58_vec2ear.py train --data outputs/eargen_v2/data --out outputs/vec2ear_baseline/model --encoder "$ENC"
  bash scripts/59_eval_baseline.sh vec2ear vec2ear outputs/vec2ear_baseline/model/step040000.pt
fi

if step E; then
  say "E. controls (Table 4) and image quality (Table 5)"
  python scripts/61_extra_manifests.py
  bash scripts/62_run_extra_controls.sh
  bash scripts/64_selfcond_ablation.sh   # Sec. 5.4, subset-mean vs. own-embedding conditioning
  bash scripts/65_seed_repeats.sh dreambooth   # seeds 43/44 for the DreamBooth-LoRA comparison
  bash scripts/65_seed_repeats.sh baselines    # seeds 43/44 for the IDiff-style and Vec2Ear rows of Table 6
  bash scripts/65_seed_repeats.sh nofilter     # seeds 43/44 for the identity-filter ablation
fi

if step F; then
  say "F. ear vs. context (Table 2)"
  python scripts/54_context_shortcut_test.py
  bash scripts/68_run_masked_encoders.sh
  # The paper's context-only encoder is the seed-43 rerun (seed 42 collapsed, see REPRODUCE.md).
  bash scripts/69_rerun_collapsed.sh
  python scripts/71_mask_size_sweep.py      # ear-only Rank-1 vs. ellipse size (Sec. 5.1)
fi

if step G; then
  say "G. new identities (Sec. 5.4): EarGen v1, conditioned on the base encoder"
  python scripts/41_train_eargen.py --data outputs/eargen_v1/data --out outputs/eargen_v1/model --steps 40000
  python scripts/43_generate_eargen_dataset.py --ckpt outputs/eargen_v1/model/step040000 --mode realid --per_id 120 \
    --out outputs/eargen_v1/gen_realid_131x120
  python scripts/49_probe_newid_sampling.py outputs/eargen_v1/model/step040000
  bash scripts/47_run_eargen_experiments.sh
fi

if step H; then
  say "H. figures and tables"
  python scripts/48_summarize_eargen_verifiers.py
  python scripts/30_revision_figures.py eargen_samples eargen_training   # Figs. 2 and 3
  python scripts/66_fig1_pipeline.py                                     # Fig. 1 thumbnails (figure: TikZ)
  python scripts/60_qualitative_baselines.py --out outputs/figures/baselines_qualitative.png  # Fig. 4
  python scripts/70_paper_tables.py --json outputs/paper_tables.json     # Tables 3, 4, 6
fi
say "all done"
