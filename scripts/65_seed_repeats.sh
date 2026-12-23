#!/usr/bin/env bash
set -uo pipefail
# Seed repeats (43, 44; seed 42 is the main run) for every row of the training
# table, so that each row reports mean +- std over three verifier seeds.
# real_131xall and real_plus_gen2 already have _s43/_s44 runs.
# Usage: bash scripts/65_seed_repeats.sh [dreambooth|nofilter|baselines]
cd "$(dirname "$0")/.."
LOG=outputs/extra_controls/logs
mkdir -p "$LOG"
run() {  # base-name manifest extra-yaml
  for s in 43 44; do
    n="$1_s$s"
    if [ -f "outputs/verifiers/$n/external_benchmark_clean/results/summary.csv" ]; then echo "skip $n"; continue; fi
    SEED=$s bash scripts/44_train_verifier_on_manifest.sh "$n" "$2" "$3" > "$LOG/verifier_$n.log" 2>&1 || echo "verifier $n failed"
    R=outputs/verifiers/$n
    bash scripts/46_clean_earvn_benchmark.sh "$R" "configs/verifier_$n.yaml" "$R/checkpoints/earid_encoder.pth" \
      > "$LOG/clean_$n.log" 2>&1 || echo "clean benchmark $n failed"
    echo "$(date +%T) done $n"
  done
}
R18=$'  backbone: resnet18\n\nevaluation:\n  backbone: resnet18'
if [ "${1:-}" = nofilter ]; then
  # EarGen without the identity filter (Sec. 5.4 ablation); needs scripts/62 first.
  run nofilt_131x120 outputs/verifiers/nofilt_131x120/manifests/train_manifest.json ""
  run nofilt_131x24 outputs/verifiers/nofilt_131x24/manifests/train_manifest.json ""
  run real_plus_nofilt outputs/verifiers/real_plus_nofilt/manifests/train_manifest.json ""
elif [ "${1:-}" = baselines ]; then
  # IDiff-style and Vec2Ear rows of Table 6 over three seeds; needs scripts/56 and 59 first.
  for g in idiff vec2ear; do
    run ${g}_50x5_r18 outputs/verifiers/${g}_50x5_r18/manifests/train_manifest.json "$R18"
    run ${g}_50x5_r50 outputs/verifiers/${g}_50x5_r50/manifests/train_manifest.json ""
    run ${g}_131x24 outputs/verifiers/${g}_131x24/manifests/train_manifest.json ""
    run ${g}_131x120 outputs/verifiers/${g}_131x120/manifests/train_manifest.json ""
  done
elif [ "${1:-}" = dreambooth ]; then
  # DreamBooth-LoRA rows compared with EarGen over three seeds (Sec. 5.4); needs scripts/59 and 62 first.
  run dreambooth_131x120 outputs/verifiers/dreambooth_131x120/manifests/train_manifest.json ""
  run dreambooth_131x24 outputs/verifiers/dreambooth_131x24/manifests/train_manifest.json ""
  run real_plus_db outputs/verifiers/real_plus_db/manifests/train_manifest.json ""
  for g in gen2 dreambooth; do
    run ${g}_50x5_r18 outputs/verifiers/${g}_50x5_r18/manifests/train_manifest.json "$R18"
    run ${g}_50x5_r50 outputs/verifiers/${g}_50x5_r50/manifests/train_manifest.json ""
  done
else
  run real_131x24 outputs/verifiers/real_131x24/manifests/train_manifest.json ""
  run gen2_131x24 outputs/verifiers/gen2_131x24/manifests/train_manifest.json ""
  run gen2_131x120 outputs/verifiers/gen2_131x120/manifests/train_manifest.json ""
  run real_131xall_72ep outputs/verifiers/real_131xall_72ep/manifests/train_manifest.json "  epochs: 72"
fi
echo "$(date +%T) all done"
