#!/bin/bash
# Prune Early with MAGI-1 4.5B-distill on one GPU (run scripts/setup_magi.sh once first).
# All arguments go to scripts/prune_magi.py. Pick the GPU with GPU=<id> (default 0).
#
#     GPU=0 bash scripts/prune_magi.sh --prompt "A ball rolls off the table." --prefix my_clip.mp4 --candidates 8 --keep 1
#
# With 8 candidates and keep 1 this costs about 4.6 full videos of GPU time instead of 8 for finishing every
# candidate (the first second is 45% of a run, and the kept seed restarts because MAGI-1 cannot resume).
set -euo pipefail
source "$(dirname "$0")/paths.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate magi
check_gpu_free
magi_env

# torchrun runs from the MAGI-1 folder, so make the input and output paths absolute first
ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --prefix|--out) ARGS+=("$1" "$(realpath -m "$2")"); shift 2 ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
[[ " ${ARGS[*]} " == *" --out "* ]] || ARGS+=(--out "$(realpath -m prune_early_out)")

cd "$MAGI"   # MAGI-1 reads some of its files relative to its own folder
torchrun --nnodes=1 --nproc_per_node=1 --rdzv-backend=c10d --rdzv-endpoint=localhost:$((6400 + ${GPU:-0})) \
    "$SCRIPTS/prune_magi.py" --config "$MAGI_CONFIG" "${ARGS[@]}"
