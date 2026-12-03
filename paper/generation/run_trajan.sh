#!/bin/bash
# The TRAJAN baseline on the first second of every MAGI-1 24B and 4.5B center candidate, on one GPU
# (run setup_trajan.sh once first). Videos already scored are skipped.
# Output: paper/outputs/trajan/trajan_<set>[_shard<k>of<n>].csv, read by paper/analysis/trajan_judge.py
#
#     GPU=0 TEST=1 bash paper/generation/run_trajan.sh              # time one video
#     GPU=0 bash paper/generation/run_trajan.sh                     # everything
#     GPU=0 SHARD=0 OF=2 bash paper/generation/run_trajan.sh        # half, run SHARD=1 on a second GPU
set -euo pipefail
source "$(dirname "$0")/../../scripts/paths.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate trajan
check_gpu_free
export CUDA_VISIBLE_DEVICES=${GPU:-0} XLA_PYTHON_CLIENT_PREALLOCATE=false CALL=${CALL:-512}
if [ "${TEST:-0}" = 1 ]; then python "$CODE/trajan_score.py" test; exit; fi
for SET in 24b 45b; do
    python "$CODE/trajan_score.py" $SET --shard "${SHARD:-0}" --of "${OF:-1}"
done
