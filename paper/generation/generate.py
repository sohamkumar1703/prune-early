"""Generate MAGI-1 video-to-video candidates for Physics-IQ scenarios, loading the model once.
Run through paper/generation/run_magi.sh, which starts it with torchrun from the MAGI-1 folder.

Writes <out>/<num_frames>f/<scenario>/candidate_<seed>.mp4, and adds one row per video to <out>/timing.csv with the
time at which each 1-second chunk was ready, so the cost of the first second can be read off directly.
"""
import argparse
import csv
import os
import time
from pathlib import Path

import pandas as pd
import torch

from inference.common import MagiConfig, set_random_seed
from inference.infra.distributed import dist_init
from inference.model.dit import get_dit
from inference.pipeline.prompt_process import get_txt_embeddings
from inference.pipeline.video_generate import generate_per_chunk
from inference.pipeline.video_process import post_chunk_process, process_prefix_video, save_video_to_disk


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
parser.add_argument("--scenarios", default="0002", help="scenario numbers, e.g. 0002 or 1-198 or all")
parser.add_argument("--seeds", default="0", help="e.g. 0-15")
parser.add_argument("--num_frames", default="120", help="e.g. 120 or 24,120 (24 = only the first second)")
args = parser.parse_args()

config = MagiConfig.from_json(args.config)
dist_init(config)
rank0 = torch.distributed.get_rank() == 0
model = get_dit(config)                       # built and loaded once, reused for every video

inputs = pd.read_csv(Path(args.inputs) / "prompts.csv")
if args.scenarios != "all":
    wanted = {f"{n:04d}" for n in numbers(args.scenarios)}
    inputs = inputs[inputs.scenario_id.str[:4].isin(wanted)]
out = Path(args.out)
timing_path = out / "timing.csv"

for _, row in inputs.iterrows():
    prefix = process_prefix_video(str(Path(args.inputs) / row["prefix"]), config)
    caption_embs, emb_masks = get_txt_embeddings(row["prompt"], config)   # once per scenario
    for num_frames in numbers(args.num_frames):
        model.runtime_config.num_frames = num_frames      # the model reads its own runtime_config
        config.runtime_config.num_frames = num_frames
        for seed in numbers(args.seeds):
            path = out / f"{num_frames}f" / row["scenario_id"] / f"candidate_{seed:03d}.mp4"
            if path.exists():
                continue
            set_random_seed(seed)
            torch.cuda.synchronize()
            start, chunk_times, chunks = time.time(), [], []
            for chunk in generate_per_chunk(model=model, prefix_video=prefix,
                                            caption_embs=caption_embs, emb_masks=emb_masks):
                chunks.append(post_chunk_process(chunk, config))
                torch.cuda.synchronize()
                chunk_times.append(round(time.time() - start, 2))
            video = torch.cat(chunks, dim=0)
            if rank0:
                path.parent.mkdir(parents=True, exist_ok=True)
                save_video_to_disk(video[:num_frames], str(path), fps=config.runtime_config.fps)
                new = not timing_path.exists()
                with open(timing_path, "a") as f:
                    writer = csv.writer(f)
                    if new:
                        writer.writerow(["scenario_id", "seed", "num_frames", "frames_made", "frames_per_chunk",
                                         "seconds_total", "seconds_when_each_chunk_ready", "gpus"])
                    writer.writerow([row["scenario_id"], seed, num_frames, video.shape[0],
                                     "/".join(str(c.shape[0]) for c in chunks), chunk_times[-1],
                                     "/".join(map(str, chunk_times)), torch.distributed.get_world_size()])
                print(f"{row['scenario_id']} seed {seed} {num_frames}f: {video.shape[0]} frames in "
                      f"{chunk_times[-1]:.0f} s (chunks ready at {chunk_times})", flush=True)
