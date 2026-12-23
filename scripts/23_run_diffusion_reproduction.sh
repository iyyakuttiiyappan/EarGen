#!/usr/bin/env bash
set -euo pipefail

BATCH="${BATCH:-4}"
DEVICE="${DEVICE:-cuda}"
START_STAGE="${START_STAGE:-1}"
END_STAGE="${END_STAGE:-9}"
RUN_MAIN="${RUN_MAIN:-1}"
RUN_SOURCES="${RUN_SOURCES:-0}"
RUN_EXTERNAL="${RUN_EXTERNAL:-1}"
RUN_PROTOCOLS="${RUN_PROTOCOLS:-1}"
RUN_REAL_TRANSFER="${RUN_REAL_TRANSFER:-0}"
DRY_RUN="${DRY_RUN:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MAIN_CFG="${MAIN_CFG:-configs/diffusion_img2img_realid_repro_earvn.yaml}"
SOURCE_CONFIGS=(
  # Diagnostic text-to-image configs. They are useful for ablations, but the
  # completed EarVN text-to-image run failed strict identity filtering.
  "configs/diffusion_repro_earvn.yaml"
  "configs/diffusion_repro_ami.yaml"
  "configs/diffusion_repro_iitdelhi.yaml"
  "configs/diffusion_repro_uerc.yaml"
)

run_cmd() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [[ "$DRY_RUN" != "1" ]]; then
    "$@"
  fi
}

if [[ "$RUN_MAIN" == "1" ]]; then
  run_cmd python scripts/run_pipeline.py --config "$MAIN_CFG" --start_stage "$START_STAGE" --end_stage "$END_STAGE"
fi

if [[ "$RUN_SOURCES" == "1" ]]; then
  for cfg in "${SOURCE_CONFIGS[@]}"; do
    run_cmd python scripts/run_pipeline.py --config "$cfg" --start_stage "$START_STAGE" --end_stage "$END_STAGE"
  done
fi

if [[ "$RUN_EXTERNAL" == "1" ]]; then
  run_cmd python scripts/12_external_benchmark_with_plots.py --config "$MAIN_CFG" --embedding_batch_size "$BATCH" --device "$DEVICE" --protocol_preset latex_template_quality
  if [[ "$RUN_SOURCES" == "1" ]]; then
    for cfg in "${SOURCE_CONFIGS[@]}"; do
      run_cmd python scripts/12_external_benchmark_with_plots.py --config "$cfg" --embedding_batch_size "$BATCH" --device "$DEVICE" --protocol_preset latex_template_quality
    done
  fi
fi

if [[ "$RUN_PROTOCOLS" == "1" ]]; then
  run_cmd python scripts/19_protocol_study.py --config "$MAIN_CFG" --protocols single_shot_strict latex_template_quality --embedding_batch_size "$BATCH" --device "$DEVICE"
fi

if [[ "$RUN_REAL_TRANSFER" == "1" ]]; then
  run_cmd python scripts/21_cross_dataset_transfer.py --config "$MAIN_CFG" --synthetic_baseline_config "$MAIN_CFG" --protocol_preset latex_template_quality --embedding_batch_size "$BATCH" --device "$DEVICE" --reuse_existing
fi

run_cmd python scripts/23_summarize_diffusion_reproduction.py
