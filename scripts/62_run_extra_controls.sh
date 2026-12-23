#!/usr/bin/env bash
set -uo pipefail
# Additional controls for the revision (manifests from scripts/61_extra_manifests.py):
#   real + DreamBooth-LoRA / Vec2Ear / classical augmentation (vs. real + EarGen),
#   low-data mixes (5 or 24 real images per identity + generated images),
#   EarGen without the identity filter (filter ablation).
# Every verifier uses the recipe and leak-free benchmark of all other rows
# (scripts/44 and scripts/46).
cd "$(dirname "$0")/.."
M=outputs/extra_controls/manifests
LOG=outputs/extra_controls/logs
ENC=outputs/verifiers/real_131xall/checkpoints/earid_encoder.pth
mkdir -p "$LOG"

run() {  # run-name manifest
  if [ -f "outputs/verifiers/$1/external_benchmark_clean/results/summary.csv" ]; then echo "skip $1"; return; fi
  bash scripts/44_train_verifier_on_manifest.sh "$1" "$2" "" > "$LOG/verifier_$1.log" 2>&1 || echo "verifier $1 failed"
  R=outputs/verifiers/$1
  bash scripts/46_clean_earvn_benchmark.sh "$R" "configs/verifier_$1.yaml" "$R/checkpoints/earid_encoder.pth" \
    > "$LOG/clean_$1.log" 2>&1 || echo "clean benchmark $1 failed"
  echo "$(date +%T) done $1"
}

for n in real_plus_db real_plus_aug real24_plus_gen2 real_131x5 real5_plus_gen2 real24_plus_db real_plus_v2e; do
  run "$n" "$M/$n.json"
done

# Filter ablation: the same EarGen checkpoint and sampling, identity filter disabled
# (near-copy and duplicate tests kept).
G=outputs/eargen_nofilter/gen_realid_131x120
if [ ! -f "$G/report.json" ]; then
  python scripts/43_generate_eargen_dataset.py --ckpt outputs/eargen_v2/model/step040000 --mode realid \
    --per_id 120 --data outputs/eargen_v2/data --encoder "$ENC" --out "$G" \
    --tau_id -1 --tau_margin -10 > "$LOG/gen_nofilter.log" 2>&1 || { echo "nofilter generation failed"; exit 1; }
fi
echo "$(date +%T) nofilter generation done"
python scripts/61_extra_manifests.py --nofilter
run nofilt_131x24 "$M/nofilt_131x24.json"
run nofilt_131x120 "$M/nofilt_131x120.json"
run real_plus_nofilt "$M/real_plus_nofilt.json"
# Milder augmentation control (manifest from scripts/61 --mild).
[ -f "$M/real_plus_augmild.json" ] || python scripts/61_extra_manifests.py --mild
run real_plus_augmild "$M/real_plus_augmild.json"
python scripts/63_image_quality.py --out outputs/extra_controls/image_quality.json > "$LOG/image_quality.log" 2>&1 || echo "image quality failed"
echo "$(date +%T) all done"
