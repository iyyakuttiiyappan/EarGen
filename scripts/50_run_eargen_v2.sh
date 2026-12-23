#!/usr/bin/env bash
set -euo pipefail
# EarGen v2: identical to v1 except that the conditioning/filtering/evaluation
# encoder is the verifier trained only on the 16,073 clean EarVN training images
# (outputs/verifiers/real_131xall), so the generated data cannot carry knowledge
# from the 6,288 extra real images (incl. leaked EarVN benchmark images) that the
# paper's base encoder was trained on.
cd "$(dirname "$0")/.."
ENC=outputs/verifiers/real_131xall/checkpoints/earid_encoder.pth
python scripts/40_build_eargen_dataset.py --out outputs/eargen_v2/data --encoder "$ENC"
mkdir -p outputs/eargen_v2/model
python scripts/41_train_eargen.py --data outputs/eargen_v2/data --out outputs/eargen_v2/model --steps 40000 \
  > outputs/eargen_v2/model/train_stdout.log 2>&1
