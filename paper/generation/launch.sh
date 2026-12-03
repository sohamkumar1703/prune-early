#!/bin/bash
# Run one of the paper's GPU jobs over several free GPUs in the background, for the 66 center-camera scenarios.
# The scenarios are dealt out evenly over the GPUs. A seed gives the same video on any GPU, so the split does
# not change the results. Finished videos are skipped, so a job can be restarted after it stops.
# Logs go to logs/<job>_gpu<N>.log at the top of the repository.
#
#     GPUS="0 1 2 3" JOB=main bash paper/generation/launch.sh      # seeds 0-7, the main test set (528 videos)
#     GPUS="0 1 2 3" JOB=more bash paper/generation/launch.sh      # seeds 8-15, for the number-of-candidates study
#     GPUS="0 1" JOB=preview bash paper/generation/launch.sh       # MAGI-1's guesses of the first second before it is done
#     GPUS="0 1" JOB=proprio bash paper/generation/launch.sh       # the Proprio baseline (run CHECK=1 run_proprio.sh first)
set -euo pipefail
source "$(dirname "$0")/../../scripts/paths.sh"
case "${JOB:?set JOB to main, more, preview or proprio}" in
    main)    RUN=$CODE/run_magi.sh;    SEEDS=0-7;  RUN_DIR=$OUT/distill_4.5B ;;
    more)    RUN=$CODE/run_magi.sh;    SEEDS=8-15; RUN_DIR=$OUT/distill_4.5B_more ;;
    preview) RUN=$CODE/run_preview.sh; SEEDS=0-7;  RUN_DIR=$PAPER/data/early_guesses/preview_4.5B ;;
    proprio) RUN=$CODE/run_proprio.sh; SEEDS=0-7;  RUN_DIR=$PAPER/data/proprio_videos/proprio_4.5B ;;
    *) echo "unknown JOB $JOB"; exit 1 ;;
esac
CENTER=(2 5 8 11 14 17 20 23 26 29 32 35 38 41 44 47 50 53 56 59 62 65 68 71 74 77 80 83 86 89 92 95
        98 101 104 107 110 113 116 119 122 125 128 131 134 137 140 143 146 149 152 155 158 161 164 167
        170 173 176 179 182 185 188 191 194 197)
read -ra GPU_LIST <<< "${GPUS:?set GPUS to free GPUs, for example GPUS=\"0 1 2 3\"}"
N=${#GPU_LIST[@]}
mkdir -p "$REPO/logs"
for k in $(seq 0 $((N - 1))); do
    GPU=${GPU_LIST[$k]}
    MINE=()
    for i in "${!CENTER[@]}"; do [ $((i % N)) -eq "$k" ] && MINE+=("${CENTER[$i]}"); done
    LIST=$(IFS=,; echo "${MINE[*]}")
    LOG=$REPO/logs/${JOB}_gpu$GPU.log
    GPU=$GPU SCENARIOS=$LIST SEEDS=$SEEDS RUN_OUT=$RUN_DIR/gpu$GPU setsid nohup bash "$RUN" >> "$LOG" 2>&1 < /dev/null &
    echo "GPU $GPU started, ${#MINE[@]} scenarios, log $LOG"
done
