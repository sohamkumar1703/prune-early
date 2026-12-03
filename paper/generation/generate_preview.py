"""Record MAGI-1's guess of the first second before it is finished (Table 5).
Run through paper/generation/run_preview.sh.

MAGI-1 denoises each 1-second chunk in 4 stages. After stages 1, 2 and 3 (noise level t = 0.02, 0.10, 0.30, where
1 is clean) this script takes the model's current guess of the clean chunk, decodes it and saves it as a 24-frame
video, then stops the run. The request is 120 frames as in the main run, so only the stopping point differs.
The recorder only reads tensors and does not change the generation.

Writes <out>/<scenario>/candidate_<seed>_t<level>.mp4 and <out>/preview_timing.csv (when each guess was ready).
"""
import argparse
import csv
import time
from pathlib import Path

import pandas as pd
import torch

from inference.common import MagiConfig, set_random_seed
from inference.infra.distributed import dist_init
from inference.model.dit import get_dit
from inference.pipeline import video_generate
from inference.pipeline.prompt_process import get_txt_embeddings
from inference.pipeline.video_generate import generate_per_chunk
from inference.pipeline.video_process import post_chunk_process, process_prefix_video, save_video_to_disk

STAGE_STEPS = (16, 32, 48)                 # chunk 1's completed steps at the end of stages 1, 2, 3
STATE = {}                                  # per video: start time, decode time, saved previews


class LastPreviewSaved(Exception):
    """Raised after the t = 0.30 preview to stop the run; nothing later is needed."""


def ready_seconds():
    torch.cuda.synchronize()
    return time.time() - STATE["start"] - STATE["decode_seconds"]


def save_preview(frames, level, seconds):
    path = STATE["folder"] / f"candidate_{STATE['seed']:03d}_t{level:.2f}.mp4"
    save_video_to_disk(frames, str(path), fps=STATE["fps"])
    STATE["rows"].append([STATE["scenario"], STATE["seed"], f"{level:.2f}", round(seconds, 2)])


def preview_integrate_velocity(self, infer_idx, cur_denoise_step):
    """Before MAGI-1's own integrate_velocity runs: if chunk 1 has just finished a stage, decode its clean guess."""
    (per_stage, _, denoise_idx), (offset, start, end, t_start, t_end) = \
        self.generate_denoise_status_and_sequences(infer_idx, cur_denoise_step)
    done_steps = self.chunk_denoise_count[infer_idx][offset]
    if start <= offset < end and done_steps in STAGE_STEPS and done_steps not in STATE["taken"]:
        seconds = ready_seconds()
        x, v = self.x_chunks[infer_idx], self.velocities[infer_idx]
        if start > offset and denoise_idx == 0:                       # MAGI-1 strips the extra clean chunk
            x, v = x[:, :, self.chunk_width:], v[:, :, self.chunk_width:]
        t = self.get_timestep(self.ts[infer_idx], per_stage, t_start, t_end, denoise_idx)[offset - start].item()
        width = slice((offset - start) * self.chunk_width, (offset - start + 1) * self.chunk_width)
        guess = (x[:1, :, width].float() + v[:1, :, width].float() * (1.0 - t)).to(x.dtype)   # [1, C, 6, H, W]
        tic = time.time()
        save_preview(post_chunk_process(guess, STATE["config"]), t, seconds)
        torch.cuda.synchronize()
        STATE["decode_seconds"] += time.time() - tic
        STATE["taken"].add(done_steps)
        if done_steps == STAGE_STEPS[-1]:
            raise LastPreviewSaved
    return ORIGINAL(self, infer_idx, cur_denoise_step)


ORIGINAL = video_generate.SampleTransport.integrate_velocity
video_generate.SampleTransport.integrate_velocity = preview_integrate_velocity


def numbers(text):
    """'0-3,7' -> [0, 1, 2, 3, 7]"""
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--inputs", required=True, help="folder with prompts.csv and prefix/ (generation/make_inputs.py)")
parser.add_argument("--out", required=True)
parser.add_argument("--scenarios", default="0002", help="scenario numbers, e.g. 0002 or 2,14,26")
parser.add_argument("--seeds", default="0", help="e.g. 0-3")
parser.add_argument("--num_frames", default="120", help="kept at 120 so the run matches the main run")
args = parser.parse_args()
assert args.num_frames == "120", "previews must come from the same 120-frame request as the main run"

config = MagiConfig.from_json(args.config)
dist_init(config)
assert torch.distributed.get_world_size() == 1, "one GPU per run"
model = get_dit(config)
model.runtime_config.num_frames = config.runtime_config.num_frames = 120

inputs = pd.read_csv(Path(args.inputs) / "prompts.csv")
wanted = {f"{n:04d}" for n in numbers(args.scenarios)}
inputs = inputs[inputs.scenario_id.str[:4].isin(wanted)]
out = Path(args.out)
timing_path = out / "preview_timing.csv"

for _, row in inputs.iterrows():
    prefix = process_prefix_video(str(Path(args.inputs) / row["prefix"]), config)
    caption_embs, emb_masks = get_txt_embeddings(row["prompt"], config)
    for seed in numbers(args.seeds):
        folder = out / row["scenario_id"]
        if (folder / f"candidate_{seed:03d}_t0.30.mp4").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        STATE.clear()
        STATE.update(folder=folder, seed=seed, scenario=row["scenario_id"], config=config, fps=config.runtime_config.fps,
                     taken=set(), rows=[], decode_seconds=0.0)
        set_random_seed(seed)
        torch.cuda.synchronize()
        STATE["start"] = time.time()
        try:
            for _ in generate_per_chunk(model=model, prefix_video=prefix, caption_embs=caption_embs, emb_masks=emb_masks):
                raise AssertionError("chunk 1 finished before the t = 0.30 preview was taken")
        except LastPreviewSaved:
            pass                                         # stopped right after the t = 0.30 preview
        torch.cuda.empty_cache()
        assert len(STATE["rows"]) == 3, f"expected 3 previews, got {len(STATE['rows'])}"
        new = not timing_path.exists()
        with open(timing_path, "a") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["scenario_id", "seed", "t", "seconds_ready"])
            writer.writerows(STATE["rows"])
        print(f"{row['scenario_id']} seed {seed}: previews ready at "
              + ", ".join(f"t={r[2]} {r[3]:.0f}s" for r in STATE["rows"]), flush=True)
