#!/bin/bash
# The Proprio baseline. MAGI-1 scores its own finished candidates. One GPU. Candidates already scored are skipped.
# Run the check first and go on only if it says PASS.
# Output: paper/data/proprio_videos/proprio_4.5B/gpu<GPU>/ (the check goes to .../check/)
#
#     GPU=0 CHECK=1 bash paper/generation/run_proprio.sh
#     GPU=0 SCENARIOS=2 SEEDS=0-7 bash paper/generation/run_proprio.sh
set -euo pipefail
source "$(dirname "$0")/../../scripts/paths.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate magi
check_gpu_free
magi_env
DEST=$PAPER/data/proprio_videos/proprio_4.5B
ARGS=(--config "$MAGI_CONFIG" --inputs "$INPUTS" --videos "$OUT/distill_4.5B")
if [ -n "${CHECK:-}" ]; then
    ARGS+=(--out "$DEST/check" --check)
else
    ARGS+=(--out "${RUN_OUT:-$DEST/gpu${GPU:-0}}" --scenarios "${SCENARIOS:-2}" --seeds "${SEEDS:-0-7}")
fi
cd "$MAGI"
torchrun --nnodes=1 --nproc_per_node=1 --rdzv-backend=c10d --rdzv-endpoint=localhost:$((6300 + ${GPU:-0})) \
    "$CODE/proprio_magi.py" "${ARGS[@]}"
