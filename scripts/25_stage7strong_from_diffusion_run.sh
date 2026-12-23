#!/usr/bin/env bash
set -euo pipefail

BATCH="${BATCH:-4}"
DEVICE="${DEVICE:-cuda}"
DRY_RUN="${DRY_RUN:-0}"
CFG="${CFG:-configs/diffusion_img2img_realid_stage7strong_earvn.yaml}"
SRC="${SOURCE_ROOT:-outputs/earsynth_diffusion_img2img_realid_earvn}"
STRONG="${STRONG_ROOT:-outputs/earsynth_earvn}"
DST="${DEST_ROOT:-outputs/earsynth_diffusion_img2img_realid_stage7strong}"

run_cmd() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [[ "$DRY_RUN" != "1" ]]; then
    "$@"
  fi
}

if [[ ! -f "$SRC/manifests/filtered_manifest.json" ]]; then
  echo "Missing diffusion source manifest: $SRC/manifests/filtered_manifest.json" >&2
  exit 1
fi
if [[ ! -f "$STRONG/checkpoints/earid_encoder.pth" ]]; then
  echo "Missing strong Stage-2 checkpoint: $STRONG/checkpoints/earid_encoder.pth" >&2
  exit 1
fi

run_cmd mkdir -p "$DST" "$DST/checkpoints"
run_cmd rsync -a "$SRC/manifests/" "$DST/manifests/"
run_cmd rsync -a "$SRC/processed/" "$DST/processed/"
run_cmd rsync -a "$SRC/generated/" "$DST/generated/"
run_cmd rsync -a "$SRC/anchors/" "$DST/anchors/"
run_cmd rsync -a "$SRC/verification/" "$DST/verification/"
run_cmd rsync -a "$SRC/logs/" "$DST/logs/"
run_cmd cp "$STRONG/checkpoints/earid_encoder.pth" "$DST/checkpoints/earid_encoder.pth"
if [[ -f "$STRONG/checkpoints/side_classifier.pth" ]]; then
  run_cmd cp "$STRONG/checkpoints/side_classifier.pth" "$DST/checkpoints/side_classifier.pth"
fi

run_cmd python scripts/run_pipeline.py --config "$CFG" --start_stage 7 --end_stage 9
run_cmd python scripts/12_external_benchmark_with_plots.py --config "$CFG" --embedding_batch_size "$BATCH" --device "$DEVICE" --protocol_preset latex_template_quality
run_cmd python scripts/23_summarize_diffusion_reproduction.py --main_config ours_stage7strong_img2img
