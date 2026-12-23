#!/usr/bin/env bash
set -uo pipefail
# Ear-only / context-only encoders: build masked training images, train each with
# the clean-encoder recipe (scripts/44, seed 42) and evaluate (scripts/67).
cd "$(dirname "$0")/.."
LOG=outputs/masked_encoders/logs
mkdir -p "$LOG"
python scripts/67_masked_encoders.py build > "$LOG/build.log" 2>&1 || { echo "build failed"; exit 1; }
echo "$(date +%T) masked images built"
for v in ear context; do
  if [ -f "outputs/verifiers/masked_$v/checkpoints/earid_encoder.pth" ]; then echo "skip $v"; continue; fi
  bash scripts/44_train_verifier_on_manifest.sh "masked_$v" "outputs/masked_encoders/manifest_$v.json" "" \
    > "$LOG/train_$v.log" 2>&1 || echo "training $v exited non-zero (benchmark on full images may fail; checkpoint is what matters)"
  echo "$(date +%T) trained $v"
done
python scripts/67_masked_encoders.py eval > "$LOG/eval.log" 2>&1 || { echo "eval failed"; exit 1; }
cat "$LOG/eval.log" | tail -4
echo "$(date +%T) all done"
