#!/usr/bin/env bash
set -euo pipefail

# Leak-free EarVN1.0 evaluation. data/train_data and data/test_data contain the
# same files, and the real-data base encoder was trained on 1,572 of the 1,968
# images of the original EarVN1 benchmark. This re-runs the same template-quality
# protocol on EarVN1 restricted to the 33 identities that no model was trained on
# (data/test_data_clean/EarVN1, symlinks). Results go to
# <run>/external_benchmark_clean/ so the original benchmark is left untouched.
#
# Usage: bash scripts/46_clean_earvn_benchmark.sh <run_root> <base_config> <stage2_ckpt> [stage7_ckpt]

RUN_ROOT="$1"
BASE_CFG="$2"
S2="$3"
S7="${4:-$3}"
NAME="$(basename "$RUN_ROOT")"
CFG="configs/clean_earvn_${NAME}.yaml"

cat > "$CFG" <<EOF
inherit_from: "$(basename "$BASE_CFG")"

# Leak-free EarVN1 benchmark; see scripts/46_clean_earvn_benchmark.sh.
paths:
  output_root: "./${RUN_ROOT}"

external_benchmark:
  data_root: "./data/test_data_clean"
  output_subdir: "external_benchmark_clean"
EOF

python scripts/12_external_benchmark_with_plots.py --config "$CFG" --datasets EarVN1 \
  --embedding_batch_size 4 --device cuda --protocol_preset latex_template_quality \
  --stage2_ckpt "$S2" --stage7_ckpt "$S7" --no_plots
