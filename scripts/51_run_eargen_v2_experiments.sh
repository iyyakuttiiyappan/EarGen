#!/usr/bin/env bash
set -uo pipefail

# Experiment chain for EarGen v2 (clean conditioning encoder), run after
# scripts/50_run_eargen_v2.sh. Everything that measures identity for filtering
# or auditing uses the same clean encoder the generator was conditioned on; the
# independent judge is the paper's base encoder.

cd "$(dirname "$0")/.."
LOG=outputs/eargen_v2/logs
mkdir -p "$LOG" outputs/eargen_v2/manifests
ENC=outputs/verifiers/real_131xall/checkpoints/earid_encoder.pth
CKPT=outputs/eargen_v2/model/step040000

while [ ! -f "$CKPT/idtokens_ema.safetensors" ]; do
  if ! pgrep -f "41_train_eargen.py --data outputs/eargen_v2" >/dev/null && [ ! -f "$CKPT/idtokens_ema.safetensors" ]; then
    echo "$(date +%T) v2 training not running and no final checkpoint"; exit 1
  fi
  sleep 60
done
sleep 30
echo "$(date +%T) v2 training done"

python scripts/42_eval_eargen.py --ckpt "$CKPT" --guidance 3 --data outputs/eargen_v2/data --encoder "$ENC" \
  > "$LOG/eval.log" 2>&1
python scripts/45_judge_eargen_samples.py --eval_dir outputs/eargen_v2/eval/step040000_g3 --data outputs/eargen_v2/data \
  --judge outputs/earsynth_diffusion_img2img_realid_stage7strong/checkpoints/earid_encoder.pth > "$LOG/judge.log" 2>&1
echo "$(date +%T) audit done"

python scripts/43_generate_eargen_dataset.py --ckpt "$CKPT" --mode realid --per_id 120 --data outputs/eargen_v2/data \
  --encoder "$ENC" --out outputs/eargen_v2/gen_realid_131x120 > "$LOG/gen_realid.log" 2>&1
echo "$(date +%T) realid set done"

python - <<'EOF'
import json, random
from pathlib import Path
M = Path("outputs/eargen_v2/manifests")
root = Path("outputs/eargen_v2/gen_realid_131x120").resolve()
g = {k: [str(root / p) for p in v] for k, v in json.load(open(root / "manifest.json")).items()}
rng = random.Random(0)
json.dump(g, open(M / "gen2_131x120.json", "w"), indent=1)
json.dump({k: sorted(rng.sample(v, min(24, len(v)))) for k, v in g.items()}, open(M / "gen2_131x24.json", "w"), indent=1)
real = json.load(open("outputs/eargen_v1/manifests/real_131xall.json"))
json.dump({k: real.get(k, []) + g.get(k, []) for k in sorted(set(real) | set(g))}, open(M / "real_plus_gen2.json", "w"), indent=1)
EOF

for n in gen2_131x24 gen2_131x120 real_plus_gen2; do
  echo "$(date +%T) verifier $n"
  bash scripts/44_train_verifier_on_manifest.sh "$n" "outputs/eargen_v2/manifests/$n.json" > "$LOG/verifier_$n.log" 2>&1
  R=outputs/verifiers/$n
  bash scripts/46_clean_earvn_benchmark.sh "$R" "configs/verifier_$n.yaml" "$R/checkpoints/earid_encoder.pth" \
    > "$LOG/clean_$n.log" 2>&1
done
echo "$(date +%T) all done"
