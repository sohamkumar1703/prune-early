#!/bin/bash
# The VideoScore2 baseline on the first-second clips made by paper/analysis/videoscore2_extract.py, on one GPU
# (run setup_videoscore2.sh once first). Clips already scored are skipped.
# Output: paper/outputs/videoscore2/scores/, read by paper/analysis/videoscore2_judge.py
#
#     GPU=0 LIMIT=3 SETS=magi45 bash paper/generation/run_videoscore2.sh       # quick test on 3 clips
#     GPU=0 SHARD=0 OF=2 bash paper/generation/run_videoscore2.sh              # half, run SHARD=1 on a second GPU
set -euo pipefail
source "$(dirname "$0")/../../scripts/paths.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate vs2
check_gpu_free
export CUDA_VISIBLE_DEVICES=${GPU:-0}
python "$CODE/videoscore2_score.py" --clips "$PAPER/outputs/videoscore2/clips" --out "$PAPER/outputs/videoscore2/scores" \
    --repo "$EXT/VideoScore2" --sets "${SETS:-magi45,magi24b}" --shard "${SHARD:-0}" --of "${OF:-1}" --limit "${LIMIT:-0}"
