#!/bin/bash
# One-time setup for the VideoScore2 baseline. Its own conda environment `vs2` with the versions the
# VideoScore2 README pins, the code in external/VideoScore2, and about 17 GB of weights. Safe to re-run.
#
#     bash paper/generation/setup_videoscore2.sh
set -euo pipefail
source "$(dirname "$0")/../../scripts/paths.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"
VS2=$EXT/VideoScore2

if [ ! -d "$VS2" ]; then git clone https://github.com/TIGER-AI-Lab/VideoScore2.git "$VS2"; fi
if ! conda env list | grep -q "^vs2 "; then conda create -y -n vs2 python=3.10.12; fi
conda activate vs2
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.53.2 qwen-vl-utils accelerate opencv-python-headless scipy numpy==2.2.6 pandas

for i in $(seq 20); do
    python -c "from huggingface_hub import snapshot_download; snapshot_download('TIGER-Lab/VideoScore2')" && break
    echo "--- download retry $i"; sleep 60
done
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
echo "setup done"
