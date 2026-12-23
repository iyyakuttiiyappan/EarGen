#!/usr/bin/env bash
set -uo pipefail
# Ablation of subset-mean identity conditioning: EarGen retrained identically but
# conditioned on each training image's own embedding (scripts/41 --cond_mode self),
# then audited (scripts/42, 45), generated with the same filters (scripts/43), and
# evaluated with verifiers at the sizes of the EarGen rows (scripts/44, 46).
cd "$(dirname "$0")/.."
OUT=outputs/eargen_selfcond
LOG=$OUT/logs
ENC=outputs/verifiers/real_131xall/checkpoints/earid_encoder.pth
JUDGE=outputs/earsynth_diffusion_img2img_realid_stage7strong/checkpoints/earid_encoder.pth
mkdir -p "$LOG" "$OUT/manifests"
CK=$OUT/model/step040000
if [ ! -d "$CK" ]; then
  python scripts/41_train_eargen.py --data outputs/eargen_v2/data --out $OUT/model --cond_mode self \
    > "$LOG/train.log" 2>&1 || { echo "training failed"; exit 1; }
fi
echo "$(date +%T) training done"
python scripts/42_eval_eargen.py --ckpt $CK --data outputs/eargen_v2/data --encoder "$ENC" > "$LOG/eval.log" 2>&1 || echo "eval failed"
python scripts/45_judge_eargen_samples.py --eval_dir $OUT/eval/step040000_g3 --judge "$JUDGE" --data outputs/eargen_v2/data \
  > "$LOG/judge.log" 2>&1 || echo "judge failed"
G=$OUT/gen_realid_131x120
if [ ! -f "$G/report.json" ]; then
  python scripts/43_generate_eargen_dataset.py --ckpt $CK --mode realid --per_id 120 --data outputs/eargen_v2/data \
    --encoder "$ENC" --out "$G" > "$LOG/gen_realid.log" 2>&1 || { echo "generation failed"; exit 1; }
fi
echo "$(date +%T) generation done"
python - <<'PY'
import json, random
from pathlib import Path
root = Path("outputs/eargen_selfcond/gen_realid_131x120").resolve()
g = {k: [str(root / p) for p in v] for k, v in json.load(open(root / "manifest.json")).items()}
M = Path("outputs/eargen_selfcond/manifests")
json.dump(g, open(M / "selfcond_131x120.json", "w"), indent=1)
rng = random.Random(0)
json.dump({k: sorted(rng.sample(v, min(24, len(v)))) for k, v in g.items()}, open(M / "selfcond_131x24.json", "w"), indent=1)
PY
for n in selfcond_131x24 selfcond_131x120; do
  bash scripts/44_train_verifier_on_manifest.sh "$n" "$OUT/manifests/$n.json" "" > "$LOG/verifier_$n.log" 2>&1 || echo "verifier $n failed"
  R=outputs/verifiers/$n
  bash scripts/46_clean_earvn_benchmark.sh "$R" "configs/verifier_$n.yaml" "$R/checkpoints/earid_encoder.pth" > "$LOG/clean_$n.log" 2>&1 || echo "clean $n failed"
  echo "$(date +%T) done $n"
done
echo "$(date +%T) all done"
