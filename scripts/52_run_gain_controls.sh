#!/usr/bin/env bash
set -uo pipefail
# Controls for the real + EarGen v2 gain (scripts/44 + 46 per run):
#   real_131xall_72ep : real data only, 72 epochs = the same number of optimizer
#                       steps as real_plus_gen2 at 36 epochs (twice the images)
#   seed repeats (43, 44) of real_131xall and real_plus_gen2
cd "$(dirname "$0")/.."
LOG=outputs/eargen_v2/logs
M1=outputs/eargen_v1/manifests/real_131xall.json
M2=outputs/eargen_v2/manifests/real_plus_gen2.json
run() {  # name manifest seed extra-yaml
  SEED="$3" bash scripts/44_train_verifier_on_manifest.sh "$1" "$2" "$4" > "$LOG/verifier_$1.log" 2>&1
  R=outputs/verifiers/$1
  bash scripts/46_clean_earvn_benchmark.sh "$R" "configs/verifier_$1.yaml" "$R/checkpoints/earid_encoder.pth" > "$LOG/clean_$1.log" 2>&1
  echo "$(date +%T) done $1"
}
run real_131xall_72ep "$M1" 42 "  epochs: 72"
for s in 43 44; do
  run "real_131xall_s$s" "$M1" "$s" ""
  run "real_plus_gen2_s$s" "$M2" "$s" ""
done
echo "$(date +%T) all done"
