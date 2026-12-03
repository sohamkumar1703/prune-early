#!/bin/bash
# Prune for real and time it, on the paper's scenarios. For each scenario: make the first second of seeds 0-7
# and stop each run, judge the 8 clips, finish the kept seed, and check it matches the main-run video.
# About 3 GPU-hours per scenario. Scenarios already done are skipped.
# Output: paper/outputs/stop_test/gpu<GPU>/stop_test.csv, read by paper/analysis/stop_test_results.py
# With RESUME=1 the kept seed continues from its state at 1 s instead of restarting (scripts/magi_resume.py),
# about 2.8 GPU-hours per scenario, written to paper/outputs/stop_test_resume/gpu<GPU>/.
#
#     GPU=0 SCENARIOS=134 bash paper/generation/run_stop_test.sh
#     GPU=0 SCENARIOS=134 RESUME=1 bash paper/generation/run_stop_test.sh
set -euo pipefail
source "$(dirname "$0")/../../scripts/paths.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate magi
check_gpu_free
magi_env
export RESUME=${RESUME:-0}
MODE=""; [ "$RESUME" = 1 ] && MODE=_resume
RUN_OUT=${RUN_OUT:-$PAPER/outputs/stop_test$MODE/gpu${GPU:-0}}
cd "$MAGI"
JUDGE_ROOT=$REPO JUDGE_PYTHON=$(command -v python) \
torchrun --nnodes=1 --nproc_per_node=1 --rdzv-backend=c10d --rdzv-endpoint=localhost:$((6500 + ${GPU:-0})) \
    "$CODE/stop_test.py" --config "$MAGI_CONFIG" --inputs "$INPUTS" --out "$RUN_OUT" \
    --main "$OUT/distill_4.5B" --scenarios "${SCENARIOS:-134}" --seeds "${SEEDS:-0-7}"
cat "$RUN_OUT/stop_test.csv"
