# Paths shared by every GPU script. Everything lives inside this repository, so nothing has to be copied.
# Sourced by the other scripts:  source scripts/paths.sh
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export REPO
export SCRIPTS=$REPO/scripts
export PAPER=$REPO/paper
export EXT=${EXT:-$REPO/external}       # MAGI-1 code, its weights and other outside code (not in git). Set EXT to use another disk.
export MAGI=$EXT/MAGI-1                 # MAGI-1 at a pinned commit
export MAGI_WEIGHTS=$EXT/magi_weights   # 4.5B-distill, T5 and VAE checkpoints, about 36 GB
export MAGI_CONFIG=$SCRIPTS/magi_4.5B_distill_1gpu.json
export MAGI_COMMIT=0fcefdef8ce2df37a3b8890979433c06eb003328
export CODE=$PAPER/generation           # the scripts that made the paper's videos
export INPUTS=$PAPER/data/inputs        # the paper's prompts and first-second prefixes (paper/generation/make_inputs.py)
export OUT=$PAPER/data/videos           # the paper's generated videos
export PYTHONNOUSERSITE=1               # use only the conda environment, ignore packages in ~/.local

# The MAGI-1 settings from its example/4.5B/run.sh, for one GPU. Change the arch list for GPUs other than the A100.
magi_env() {
    export CUDA_VISIBLE_DEVICES=${GPU:-0} PAD_HQ=1 PAD_DURATION=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OFFLOAD_T5_CACHE=true OFFLOAD_VAE_CACHE=true
    export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.0} PYTHONPATH="$MAGI"
}

# Refuse a GPU that someone else is using (an idle GPU shows about 1 GB in use).
check_gpu_free() {
    local used
    used=$(nvidia-smi -i "${GPU:-0}" --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$used" -gt "${MAX_USED:-2000}" ]; then echo "GPU ${GPU:-0} has $used MiB in use, pick a free GPU with GPU=<id>"; exit 1; fi
}
