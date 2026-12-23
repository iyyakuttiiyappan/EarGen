#!/usr/bin/env bash
set -uo pipefail
# Pilot-scale synthetic-only verifiers (50 identities x 5 EarGen v2 images), matching
# the size of the IDiff-style / Vec2Ear / DreamBooth-LoRA pilot, with the paper's
# ResNet-50 recipe and with a ResNet-18 backbone as in the pilot. Waits for the
# gain controls (scripts/52) so GPU jobs do not overlap.
cd "$(dirname "$0")/.."
# (wait loop removed: run after scripts/52 has finished)
LOG=outputs/eargen_v2/logs
M=outputs/eargen_v2/manifests/gen2_50x5.json
for v in r50 r18; do
  extra=""; [ "$v" = r18 ] && extra="  backbone: resnet18"
  bash scripts/44_train_verifier_on_manifest.sh "gen2_50x5_$v" "$M" "$extra" > "$LOG/verifier_gen2_50x5_$v.log" 2>&1
  R=outputs/verifiers/gen2_50x5_$v
  bash scripts/46_clean_earvn_benchmark.sh "$R" "configs/verifier_gen2_50x5_$v.yaml" "$R/checkpoints/earid_encoder.pth" > "$LOG/clean_gen2_50x5_$v.log" 2>&1
  echo "$(date +%T) done gen2_50x5_$v"
done
