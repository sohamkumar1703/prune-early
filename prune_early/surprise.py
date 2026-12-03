"""
V-JEPA 2 "surprise": how badly a video world model predicted each half second of a video.

The idea in one paragraph: V-JEPA 2 has two parts. The encoder turns a short clip into
features (one 1,024-number vector per 16x16 patch per 2 frames). The predictor gets the
features of the past and guesses the features of the next half second. We then encode what
really comes next and measure how far the guess was off. A large error = "surprise" = the
video did something the model didn't expect, which is often a physics mistake.

Everything is causal: the surprise of a block uses only frames up to the end of that block,
so the first values of a curve can be computed while a video is still being generated.

Timeline of one candidate, at 8 frames per second:

    | 3 s real past (24 frames) | 5 s generated (40 frames) |
                                 [block 0][block 1] ... [block 9]     10 blocks of 0.5 s
    for block k: context = the 16 frames (2 s) before it, target = its 4 frames
"""
from pathlib import Path

import cv2
import numpy as np
import torch

MODEL_NAME = "facebook/vjepa2-vitl-fpc64-256"
FPS = 8                      # frames per second we feed the model
PAST_FRAMES = 24             # 3 s of the real video before the switch
GENERATED_FRAMES = 40        # 5 s of generated video
CONTEXT_FRAMES = 16          # the model sees 2 s ...
TARGET_FRAMES = 4            # ... and predicts the next 0.5 s
N_BLOCKS = GENERATED_FRAMES // TARGET_FRAMES     # 10 blocks
BLOCK_SECONDS = TARGET_FRAMES / FPS              # 0.5 s

PIXEL_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
PIXEL_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def read_frames(path, source_fps, count, from_end=False):
    """Read `count` frames at 8 fps from a video recorded at `source_fps`, as RGB arrays.
    from_end=True takes the last `count` frames (used for the real past)."""
    video = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        frames.append(frame)
    video.release()
    step = source_fps / FPS                                   # 3 for 24 fps, 3.75 for 30 fps
    total = int(len(frames) / step)
    wanted = range(total - count, total) if from_end else range(count)
    picked = [frames[min(round(i * step), len(frames) - 1)] for i in wanted]
    return [cv2.cvtColor(small(f), cv2.COLOR_BGR2RGB) for f in picked]


def small(frame):
    """V-JEPA 2's own preprocessing: short side to 292 pixels, then the central 256 x 256."""
    h, w = frame.shape[:2]
    scale = 292 / min(h, w)
    frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LINEAR)
    h, w = frame.shape[:2]
    top, left = (h - 256) // 2, (w - 256) // 2
    return frame[top:top + 256, left:left + 256]


def to_tensor(frames):
    """List of 256 x 256 RGB frames -> normalised tensor [1, T, 3, 256, 256]."""
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float()[None] / 255
    return (x - PIXEL_MEAN) / PIXEL_STD


def load_model(device):
    from transformers import AutoModel
    dtype = torch.float32 if device == "cpu" else torch.float16
    return AutoModel.from_pretrained(MODEL_NAME, dtype=dtype).eval().to(device)


@torch.inference_mode()
def surprise_curve(model, past, generated, device):
    """past: 24 real frames, generated: 40 generated frames (from read_frames).
    Returns two arrays of 10 values, one per 0.5 s block of the generated video:
      mean: average prediction error over all patches of the block
      top:  average over the 5% worst-predicted patches (catches small, local mistakes)"""
    dtype = next(model.parameters()).dtype
    clip = to_tensor(past + generated).to(device, dtype)               # [1, 64, 3, 256, 256]
    patches = (model.config.crop_size // model.config.patch_size) ** 2  # 256 patches per 2 frames
    n_context = CONTEXT_FRAMES // model.config.tubelet_size * patches   # 2,048 context tokens
    n_target = TARGET_FRAMES // model.config.tubelet_size * patches     # 512 target tokens

    starts = [PAST_FRAMES + k * TARGET_FRAMES for k in range(N_BLOCKS)]   # first frame of each block
    contexts = torch.cat([clip[:, s - CONTEXT_FRAMES:s] for s in starts])                  # [10, 16, ...]
    windows = torch.cat([clip[:, s - CONTEXT_FRAMES:s + TARGET_FRAMES] for s in starts])   # [10, 20, ...]

    context_features = model(contexts, skip_predictor=True).last_hidden_state   # what the model saw
    actual = model(windows, skip_predictor=True).last_hidden_state[:, n_context:]  # what really came next
    B = len(starts)
    context_mask = [torch.arange(n_context, device=device).repeat(B, 1)]
    target_mask = [torch.arange(n_context, n_context + n_target, device=device).repeat(B, 1)]
    predicted = model.predictor(encoder_hidden_states=context_features,
                                context_mask=context_mask, target_mask=target_mask).last_hidden_state

    error = (predicted.float() - actual.float()).abs().mean(-1)        # [10 blocks, 512 tokens]
    k = max(1, int(0.05 * error.shape[1]))
    top = error.topk(k, dim=1).values.mean(1)
    return error.mean(1).cpu().numpy(), top.cpu().numpy()


def scenario_paths(scenario_id, candidates_folder, conditioning_folder):
    """The real-past video and the 16 candidate videos of one scenario."""
    number = scenario_id.split("_")[0]
    past = next(Path(conditioning_folder).glob(f"{number}_conditioning-videos_30FPS_*take-1*.mp4"))
    folder = Path(candidates_folder) / scenario_id
    return past, [folder / f"candidate_{c:03d}.mp4" for c in range(16)]


def score_scenario(model, scenario_id, candidates_folder, conditioning_folder, device):
    """Surprise curves of all 16 candidates: two arrays [16 candidates, 10 blocks]."""
    past_path, candidate_paths = scenario_paths(scenario_id, candidates_folder, conditioning_folder)
    past = read_frames(past_path, source_fps=30, count=PAST_FRAMES, from_end=True)
    means, tops = [], []
    for path in candidate_paths:
        generated = read_frames(path, source_fps=24, count=GENERATED_FRAMES)
        mean, top = surprise_curve(model, past, generated, device)
        means.append(mean); tops.append(top)
    return np.stack(means), np.stack(tops)


def score_all(scenario_ids, candidates_folder, conditioning_folder, cache_folder, device, progress=True):
    """Score many scenarios, saving one small file per scenario so the run can be stopped
    and resumed. Returns {scenario_id: (mean [16,10], top [16,10])}."""
    import time
    cache_folder = Path(cache_folder); cache_folder.mkdir(parents=True, exist_ok=True)
    model, results, start, done_now = None, {}, time.time(), 0
    for i, scenario_id in enumerate(scenario_ids):
        cached = cache_folder / f"{scenario_id}.npz"
        if not cached.exists():
            if model is None:
                model = load_model(device)
            mean, top = score_scenario(model, scenario_id, candidates_folder, conditioning_folder, device)
            np.savez(cached, mean=mean, top=top)
            done_now += 1
            if progress:
                per = (time.time() - start) / done_now
                left = sum(not (cache_folder / f"{s}.npz").exists() for s in scenario_ids[i + 1:])
                print(f"  {i + 1}/{len(scenario_ids)} {scenario_id[:40]:40s} {per:.0f} s each, ~{left * per / 60:.0f} min left", flush=True)
        data = np.load(cached)
        results[scenario_id] = (data["mean"], data["top"])
    return results


if __name__ == "__main__":
    # Command-line run over all 198 scenarios, e.g. on a GPU server:
    #   python -m prune_early.surprise --device cuda --data <project>/data --out outputs/vjepa_surprise/surprise
    import argparse
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent.parent / "data"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "outputs" / "vjepa_surprise" / "surprise"))
    ap.add_argument("--first", type=int, default=None, help="only the first N scenarios")
    a = ap.parse_args()
    data = Path(a.data)
    meta = pd.read_csv(data / "geophys-candidates" / "videos" / "metadata.csv")
    ids = sorted(meta["scenario_id"].unique())[:a.first]
    score_all(ids, data / "geophys-candidates" / "videos" / "candidates",
              data / "physics-IQ-benchmark-verified" / "split-videos" / "conditioning" / "30FPS",
              a.out, a.device)
