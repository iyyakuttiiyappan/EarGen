#!/usr/bin/env bash
set -uo pipefail
# Generate, filter, and evaluate a retrained baseline generator exactly like EarGen
# and the IDiff-style baseline (scripts/56): generation with the same filters
# (scripts/43), then verifiers at the same sizes as the EarGen rows of Table 6
# (scripts/44) on the leak-free benchmark (scripts/46).
#
# Usage: bash scripts/59_eval_baseline.sh <name> <generator> <ckpt> [extra args for scripts/43]
#   bash scripts/59_eval_baseline.sh dreambooth dreambooth outputs/dreambooth_baseline/model/step040000
#   bash scripts/59_eval_baseline.sh vec2ear vec2ear outputs/vec2ear_baseline/model/step040000.pt
cd "$(dirname "$0")/.."
NAME="$1"; GEN="$2"; CKPT="$3"; shift 3
OUT=outputs/${NAME}_baseline
LOG=$OUT/logs
ENC=outputs/verifiers/real_131xall/checkpoints/earid_encoder.pth
mkdir -p "$LOG" "$OUT/manifests"

if [ ! -f "$OUT/gen_realid_131x120/report.json" ]; then
  python scripts/43_generate_eargen_dataset.py --generator "$GEN" --ckpt "$CKPT" --mode realid \
    --per_id 120 --data outputs/eargen_v2/data --encoder "$ENC" --out "$OUT/gen_realid_131x120" "$@" \
    > "$LOG/gen_realid.log" 2>&1 || { echo "generation failed"; exit 1; }
fi
echo "$(date +%T) generation done"

NAME="$NAME" python - <<'EOF'
import json, os, random
from pathlib import Path
name = os.environ["NAME"]
M = Path(f"outputs/{name}_baseline/manifests")
root = Path(f"outputs/{name}_baseline/gen_realid_131x120").resolve()
g = {k: [str(root / p) for p in v] for k, v in json.load(open(root / "manifest.json")).items()}
rng = random.Random(0)
json.dump(g, open(M / f"{name}_131x120.json", "w"), indent=1)
json.dump({k: sorted(rng.sample(v, min(24, len(v)))) for k, v in g.items()}, open(M / f"{name}_131x24.json", "w"), indent=1)
# Same 50 identities as the EarGen 50x5 row.
ids = list(json.load(open("outputs/eargen_v2/manifests/gen2_50x5.json")))
json.dump({k: sorted(rng.sample(g[k], min(5, len(g[k])))) for k in ids if k in g}, open(M / f"{name}_50x5.json", "w"), indent=1)
EOF

run() {  # run-name manifest extra-yaml
  bash scripts/44_train_verifier_on_manifest.sh "$1" "$2" "$3" > "$LOG/verifier_$1.log" 2>&1 || echo "verifier $1 failed"
  R=outputs/verifiers/$1
  bash scripts/46_clean_earvn_benchmark.sh "$R" "configs/verifier_$1.yaml" "$R/checkpoints/earid_encoder.pth" \
    > "$LOG/clean_$1.log" 2>&1 || echo "clean benchmark $1 failed"
  echo "$(date +%T) done $1"
}
# The benchmark builds its model from evaluation.backbone, so ResNet-18 must be set there too.
run "${NAME}_50x5_r18" "$OUT/manifests/${NAME}_50x5.json" $'  backbone: resnet18\n\nevaluation:\n  backbone: resnet18'
run "${NAME}_50x5_r50" "$OUT/manifests/${NAME}_50x5.json" ""
run "${NAME}_131x24" "$OUT/manifests/${NAME}_131x24.json" ""
run "${NAME}_131x120" "$OUT/manifests/${NAME}_131x120.json" ""
echo "$(date +%T) all done"
