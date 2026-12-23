#!/usr/bin/env bash
set -uo pipefail
# IDiff-Face-style baseline under EarGen's data, budget, filters, and protocol
# (reviewer comment on Table 6). Train (scripts/55), generate and filter with the
# same filters as EarGen (scripts/43 --generator idiff), then train verifiers at
# the same sizes as the EarGen rows and evaluate them on the leak-free benchmark.
cd "$(dirname "$0")/.."
OUT=outputs/idiff_baseline
LOG=$OUT/logs
ENC=outputs/verifiers/real_131xall/checkpoints/earid_encoder.pth
mkdir -p "$LOG" "$OUT/manifests"

if [ ! -f "$OUT/model/step040000.pt" ]; then
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python scripts/55_idiff_baseline.py train --data outputs/eargen_v2/data --out "$OUT/model" > "$LOG/train.log" 2>&1 || exit 1
fi
echo "$(date +%T) training done"

if [ ! -f "$OUT/gen_realid_131x120/report.json" ]; then
  python scripts/43_generate_eargen_dataset.py --generator idiff --ckpt "$OUT/model/step040000.pt" --mode realid \
    --per_id 120 --steps 25 --data outputs/eargen_v2/data --encoder "$ENC" --out "$OUT/gen_realid_131x120" \
    > "$LOG/gen_realid.log" 2>&1 || exit 1
fi
echo "$(date +%T) generation done"

python - <<'EOF'
import json, random
from pathlib import Path
M = Path("outputs/idiff_baseline/manifests")
root = Path("outputs/idiff_baseline/gen_realid_131x120").resolve()
g = {k: [str(root / p) for p in v] for k, v in json.load(open(root / "manifest.json")).items()}
rng = random.Random(0)
json.dump(g, open(M / "idiff_131x120.json", "w"), indent=1)
json.dump({k: sorted(rng.sample(v, min(24, len(v)))) for k, v in g.items()}, open(M / "idiff_131x24.json", "w"), indent=1)
# Same 50 identities as the EarGen 50x5 row.
ids = list(json.load(open("outputs/eargen_v2/manifests/gen2_50x5.json")))
json.dump({k: sorted(rng.sample(g[k], min(5, len(g[k])))) for k in ids if k in g}, open(M / "idiff_50x5.json", "w"), indent=1)
EOF

run() {  # name manifest extra-yaml
  bash scripts/44_train_verifier_on_manifest.sh "$1" "$2" "$3" > "$LOG/verifier_$1.log" 2>&1
  R=outputs/verifiers/$1
  bash scripts/46_clean_earvn_benchmark.sh "$R" "configs/verifier_$1.yaml" "$R/checkpoints/earid_encoder.pth" > "$LOG/clean_$1.log" 2>&1
  echo "$(date +%T) done $1"
}
# The benchmark builds its model from evaluation.backbone, so ResNet-18 must be set there too.
run idiff_50x5_r18 "$OUT/manifests/idiff_50x5.json" $'  backbone: resnet18\n\nevaluation:\n  backbone: resnet18'
run idiff_50x5_r50 "$OUT/manifests/idiff_50x5.json" ""
run idiff_131x24 "$OUT/manifests/idiff_131x24.json" ""
run idiff_131x120 "$OUT/manifests/idiff_131x120.json" ""
echo "$(date +%T) all done"
