#!/bin/bash
# Record MAGI-1's guess of the first second at noise levels 0.02, 0.10 and 0.30, before that second is finished,
# then stop the run (Table 5 of the report). One GPU. Candidates already done are skipped.
# Output: paper/data/early_guesses/preview_4.5B/gpu<GPU>/
#
#     GPU=0 SCENARIOS=2 SEEDS=0 bash paper/generation/run_preview.sh
set -euo pipefail
source "$(dirname "$0")/../../scripts/paths.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate magi
check_gpu_free
magi_env
RUN_OUT=${RUN_OUT:-$PAPER/data/early_guesses/preview_4.5B/gpu${GPU:-0}}
cd "$MAGI"
torchrun --nnodes=1 --nproc_per_node=1 --rdzv-backend=c10d --rdzv-endpoint=localhost:$((6200 + ${GPU:-0})) \
    "$CODE/generate_preview.py" --config "$MAGI_CONFIG" --inputs "$INPUTS" --out "$RUN_OUT" \
    --scenarios "${SCENARIOS:-2}" --seeds "${SEEDS:-0}"
cat "$RUN_OUT/preview_timing.csv"
