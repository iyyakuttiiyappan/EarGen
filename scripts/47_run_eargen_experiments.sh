#!/usr/bin/env bash
set -uo pipefail

# Day-3 experiment chain for the EarGen generator (runs sequentially so that
# GPU jobs do not compete for memory). Each step logs to outputs/eargen_v1/logs/.
#
#   1. wait for the real-identity set (scripts/43, --mode realid, 131 x 120)
#   2. new-identity set (scripts/43, --mode newid, 500 x 24)
#   3. verifiers (paper's Stage-2 recipe, scripts/44) trained on
#        gen_131x24      generated, real identities, 24/id   (vs real_131x24)
#        gen_131x120     generated, real identities, 120/id  (vs real_131xall)
#        newid_500x24    generated, 500 new identities, no real identities
#        real_plus_gen   real_131xall + gen_131x120 (same identities)
#   4. leak-free EarVN1 benchmark (scripts/46) for every verifier.

cd "$(dirname "$0")/.."
LOG=outputs/eargen_v1/logs
mkdir -p "$LOG" outputs/eargen_v1/manifests
CKPT=outputs/eargen_v1/model/step040000

while pgrep -f "43_generate_eargen_dataset.py.*--mode realid" >/dev/null; do sleep 60; done
echo "$(date +%T) realid set done"

python scripts/43_generate_eargen_dataset.py --ckpt "$CKPT" --mode newid --num_ids 500 --per_id 24 \
  --out outputs/eargen_v1/gen_newid_500x24 > "$LOG/gen_newid.log" 2>&1
echo "$(date +%T) newid set done: $(python -c "import json;d=json.load(open('outputs/eargen_v1/gen_newid_500x24/report.json'));print(d['num_ids'],d['num_images'])")"

python - <<'EOF'
import json, random
from pathlib import Path
M = Path("outputs/eargen_v1/manifests")
def absman(root):
    root = Path(root).resolve()
    return {k: [str(root / p) for p in v] for k, v in json.load(open(root / "manifest.json")).items()}
rng = random.Random(0)
g = absman("outputs/eargen_v1/gen_realid_131x120")
json.dump(g, open(M / "gen_131x120.json", "w"), indent=1)
json.dump({k: sorted(rng.sample(v, min(24, len(v)))) for k, v in g.items()}, open(M / "gen_131x24.json", "w"), indent=1)
json.dump(absman("outputs/eargen_v1/gen_newid_500x24"), open(M / "newid_500x24.json", "w"), indent=1)
real = json.load(open(M / "real_131xall.json"))
mix = {k: real.get(k, []) + g.get(k, []) for k in sorted(set(real) | set(g))}
json.dump(mix, open(M / "real_plus_gen.json", "w"), indent=1)
for n in ["gen_131x24", "gen_131x120", "newid_500x24", "real_plus_gen"]:
    m = json.load(open(M / f"{n}.json")); print(n, len(m), sum(len(v) for v in m.values()))
EOF

while pgrep -f "verifier_real_131xall" >/dev/null; do sleep 60; done
for n in gen_131x24 gen_131x120 newid_500x24 real_plus_gen; do
  echo "$(date +%T) verifier $n"
  bash scripts/44_train_verifier_on_manifest.sh "$n" "outputs/eargen_v1/manifests/$n.json" > "$LOG/verifier_$n.log" 2>&1
done

for n in real_131x24 real_131xall gen_131x24 gen_131x120 newid_500x24 real_plus_gen; do
  echo "$(date +%T) clean EarVN $n"
  R=outputs/verifiers/$n
  bash scripts/46_clean_earvn_benchmark.sh "$R" "configs/verifier_$n.yaml" "$R/checkpoints/earid_encoder.pth" \
    > "$LOG/clean_$n.log" 2>&1
done
R=outputs/earsynth_earvn
bash scripts/46_clean_earvn_benchmark.sh "$R" configs/diffusion_img2img_realid_stage7strong_earvn.yaml \
  "$R/checkpoints/earid_encoder.pth" > "$LOG/clean_base_encoder.log" 2>&1
echo "$(date +%T) all done"
