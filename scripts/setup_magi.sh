#!/bin/bash
# One-time setup of MAGI-1 4.5B-distill on a Linux machine with an NVIDIA GPU (tested on A100s, CUDA 12.4).
# Makes a conda environment `magi` (Python 3.10) with MAGI-1's packages and this library, clones MAGI-1 at
# the commit we used into external/MAGI-1, and downloads about 36 GB of weights into external/magi_weights.
# Needs no GPU while it runs and is safe to re-run (finished steps are skipped).
#
#     bash scripts/setup_magi.sh
set -euo pipefail
source "$(dirname "$0")/paths.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"
mkdir -p "$EXT"

# 1. MAGI-1 code, pinned
if [ ! -d "$MAGI" ]; then
    git clone https://github.com/SandAI-org/MAGI-1.git "$MAGI"
fi
git -C "$MAGI" checkout -q "$MAGI_COMMIT"

# 2. Environment, following MAGI-1's "run with source code" steps, plus this library
if ! conda env list | grep -q "^magi "; then
    conda create -y -n magi python=3.10.12
fi
conda activate magi
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r <(grep -v '^flash-attn' "$MAGI/requirements.txt") pandas pygments
pip install -e "$REPO"
conda install -y -c conda-forge ffmpeg=4.4

# flash-attn has no prebuilt wheel for this torch. It is compiled against NVIDIA's CUDA 12.4 toolkit, which is
# installed into external/cuda-12.4 (no admin rights needed, the driver is not touched).
if ! python -c "import flash_attn" 2>/dev/null; then
    if command -v nvcc >/dev/null && nvcc --version | grep -q "release 12.4"; then
        NVCC_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
    else
        NVCC_HOME=$EXT/cuda-12.4
        if [ ! -x "$NVCC_HOME/bin/nvcc" ]; then
            RUN=cuda_12.4.1_550.54.15_linux.run
            wget -c -P "$EXT" "https://developer.download.nvidia.com/compute/cuda/12.4.1/local_installers/$RUN"
            sh "$EXT/$RUN" --silent --toolkit --toolkitpath="$NVCC_HOME" --tmpdir="$EXT"
        fi
    fi
    pip install -U setuptools wheel packaging einops psutil ninja typing_extensions
    PATH=$NVCC_HOME/bin:$PATH CUDA_HOME=$NVCC_HOME TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.0} \
        pip install --no-build-isolation flash-attn==2.4.2
fi

# 3. Weights. Large downloads sometimes drop mid-file, so retry (finished files are kept).
for i in $(seq 20); do
    python -c "
from huggingface_hub import snapshot_download
snapshot_download('sand-ai/MAGI-1', local_dir='$MAGI_WEIGHTS', max_workers=4,
                  allow_patterns=['ckpt/magi/4.5B_distill/*', 'ckpt/t5/*', 'ckpt/vae/*'])
" && break
    echo "--- download retry $i"; sleep 60
done

# 4. MAGI-1's configs expect the weights in ./downloads/<name> next to its code
mkdir -p "$MAGI/downloads"
ln -sfn "$MAGI_WEIGHTS/ckpt/magi/4.5B_distill" "$MAGI/downloads/4.5B_distill"
ln -sfn "$MAGI_WEIGHTS/ckpt/t5" "$MAGI/downloads/t5_pretrained"
ln -sfn "$MAGI_WEIGHTS/ckpt/vae" "$MAGI/downloads/vae"

echo "--- check"
du -sh "$MAGI_WEIGHTS"
cd "$MAGI"
PYTHONPATH="$MAGI" python -c "import torch, inference.pipeline, prune_early; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'imports ok')"
echo "setup done"
