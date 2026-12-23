#!/usr/bin/env bash
set -uo pipefail
# Two verifier runs collapsed (constant embedding: validation gap 0, ArcFace loss
# stuck at ~12.6): context-only encoder (scripts/68) and real + strong augmentation
# (scripts/62). Repeat both with the next seed (43); same recipe otherwise.
cd "$(dirname "$0")/.."
LOG=outputs/masked_encoders/logs
SEED=43 bash scripts/44_train_verifier_on_manifest.sh masked_context_s43 outputs/masked_encoders/manifest_context.json "" \
  > "$LOG/train_context_s43.log" 2>&1 || echo "context s43 exited non-zero"
echo "$(date +%T) context s43: $(grep -a 'INFO: Epoch 36:' $LOG/train_context_s43.log | grep -oE 'val_gap=[0-9.]+')"
MASKED_CONTEXT=masked_context_s43 python scripts/67_masked_encoders.py eval > "$LOG/eval_s43.log" 2>&1 || echo "eval failed"
tail -3 "$LOG/eval_s43.log"
N=real_plus_aug_s43; R=outputs/verifiers/$N
SEED=43 bash scripts/44_train_verifier_on_manifest.sh $N outputs/extra_controls/manifests/real_plus_aug.json "" \
  > outputs/extra_controls/logs/verifier_$N.log 2>&1 || echo "aug s43 failed"
bash scripts/46_clean_earvn_benchmark.sh "$R" "configs/verifier_$N.yaml" "$R/checkpoints/earid_encoder.pth" \
  > outputs/extra_controls/logs/clean_$N.log 2>&1 || echo "clean aug s43 failed"
echo "$(date +%T) aug s43: $(grep -a 'INFO: Epoch 36:' outputs/extra_controls/logs/verifier_$N.log | grep -oE 'val_gap=[0-9.]+')"
echo all done
