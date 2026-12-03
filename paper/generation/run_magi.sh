#!/bin/bash
# Generate the paper's MAGI-1 4.5B-distill candidates on one GPU (run scripts/setup_magi.sh once first).
# Videos already made are skipped. Output: paper/data/videos/distill_4.5B/gpu<GPU>/120f/<scenario>/candidate_<seed>.mp4
# and timing.csv, which records when each 1-second chunk was ready.
#
#     GPU=0 SCENARIOS=2 SEEDS=0 bash paper/generation/run_magi.sh          # one video, about 40 minutes on an A100
set -euo pipefail
source "$(dirname "$0")/../../scripts/paths.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate magi
check_gpu_free
magi_env
RUN_OUT=${RUN_OUT:-$OUT/distill_4.5B/gpu${GPU:-0}}
cd "$MAGI"
torchrun --nnodes=1 --nproc_per_node=1 --rdzv-backend=c10d --rdzv-endpoint=localhost:$((6100 + ${GPU:-0})) \
    "$CODE/generate.py" --config "$MAGI_CONFIG" --inputs "$INPUTS" --out "$RUN_OUT" \
    --scenarios "${SCENARIOS:-2}" --seeds "${SEEDS:-0}" --num_frames "${NUM_FRAMES:-120}"
cat "$RUN_OUT/timing.csv"
