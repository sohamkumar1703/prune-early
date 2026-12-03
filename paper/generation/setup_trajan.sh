#!/bin/bash
# One-time setup for the TRAJAN baseline. Conda environment `trajan` (JAX with CUDA 12), TAPNet at a pinned
# commit in external/tapnet, and its two public checkpoints (about 490 MB). Safe to re-run.
#
#     bash paper/generation/setup_trajan.sh
set -euo pipefail
source "$(dirname "$0")/../../scripts/paths.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"
TAPNET=$EXT/tapnet
COMMIT=ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b

mkdir -p "$EXT"
if [ ! -d "$TAPNET" ]; then git clone https://github.com/google-deepmind/tapnet.git "$TAPNET"; fi
git -C "$TAPNET" fetch -q --depth 1 origin "$COMMIT" 2>/dev/null || true
git -C "$TAPNET" checkout -q "$COMMIT"

if ! conda env list | grep -q "^trajan "; then conda create -y -n trajan python=3.11; fi
conda activate trajan
pip install "jax[cuda12]==0.10.2" flax==0.12.8 chex einops dm-haiku dm-tree optax jaxline mediapy \
    opencv-python-headless einshape tqdm pandas pillow scipy absl-py
pip install --no-deps -e "$TAPNET"

mkdir -p "$TAPNET/checkpoints"
cd "$TAPNET/checkpoints"
[ -s bootstapir_checkpoint_v2.npy ] || curl -sS -O https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.npy
[ -s track_autoencoder_ckpt.npz ] || curl -sS -O https://storage.googleapis.com/dm-tapnet/trajan/track_autoencoder_ckpt.npz
python -c "import jax; print(jax.__version__, jax.devices())"
echo "setup done"
