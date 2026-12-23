#!/usr/bin/env bash
set -euo pipefail

# Train a verifier with the paper's Stage-2 encoder recipe on an arbitrary
# training manifest (real, generated, or mixed; identity -> absolute paths) and
# evaluate it with the same external template-quality benchmark as every other
# row in the paper. The side classifier is the same for every run (copied from
# the real-data base run), so laterality handling is identical across runs.
#
# The trained checkpoint is passed as both --stage2_ckpt and --stage7_ckpt so
# the benchmark cannot fall back to checkpoints of other runs; every row of the
# report is then this model alone.
#
# Usage: bash scripts/44_train_verifier_on_manifest.sh <name> <manifest.json> [extra yaml lines]

NAME="$1"
MANIFEST="$(realpath "$2")"
EXTRA="${3:-}"
BATCH="${BATCH:-4}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-42}"
STRONG_ROOT="${STRONG_ROOT:-outputs/earsynth_earvn}"
ROOT_DIR="outputs/verifiers/${NAME}"
CFG="configs/verifier_${NAME}.yaml"

mkdir -p "$ROOT_DIR/manifests" "$ROOT_DIR/checkpoints"
cp "$MANIFEST" "$ROOT_DIR/manifests/train_manifest.json"
cat > "$CFG" <<EOF
inherit_from: "diffusion_img2img_realid_stage7strong_earvn.yaml"

# Verifier trained on ${MANIFEST}; see scripts/44_train_verifier_on_manifest.sh.
paths:
  output_root: "./${ROOT_DIR}"

data:
  seed: ${SEED}

encoder:
  train_manifest_path: "./${ROOT_DIR}/manifests/train_manifest.json"
${EXTRA}
EOF

python scripts/run_pipeline.py --config "$CFG" --start_stage 2 --end_stage 2
cp "$STRONG_ROOT/checkpoints/side_classifier.pth" "$ROOT_DIR/checkpoints/side_classifier.pth"
CKPT="$ROOT_DIR/checkpoints/earid_encoder.pth"
python scripts/12_external_benchmark_with_plots.py --config "$CFG" \
  --embedding_batch_size "$BATCH" --device "$DEVICE" --protocol_preset latex_template_quality \
  --stage2_ckpt "$CKPT" --stage7_ckpt "$CKPT"
