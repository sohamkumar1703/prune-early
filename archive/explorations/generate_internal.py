"""generation/generate.py plus a recorder: while MAGI-1 denoises the FIRST generated chunk (the first second), save what the
model computes about it, so step 9 can test the generator's own signals as an early judge.

    torchrun --nproc_per_node=1 archive/explorations/generate_internal.py --config generation/magi_4.5B_distill_1gpu.json \
        --inputs $INPUTS --out $OUT --scenarios 0002 --seeds 0 --num_frames 24

The recorder only reads tensors; the video is unchanged (check: same seed, same file as the main run).
Besides the videos and timing.csv that generate.py writes, it saves <out>/internal/<num_frames>f/<scenario>/candidate_<seed>.npz:
  t            noise level of chunk 1 at each of its denoising steps (0 = noise, 1 = clean)
  x0           the model's guess of the clean chunk at each step, pooled to [steps, C, T, 12, 20] (float16)
  v_norm       size of the model's velocity for chunk 1 at each step
  final        the finished chunk-1 latent, pooled to [C, T, 24, 40] (float16)
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from inference.common import MagiConfig, set_random_seed
from inference.infra.distributed import dist_init
from inference.model.dit import get_dit
from inference.pipeline import video_generate
from inference.pipeline.prompt_process import get_txt_embeddings
from inference.pipeline.video_generate import generate_per_chunk
from inference.pipeline.video_process import post_chunk_process, process_prefix_video, save_video_to_disk

RECORD = {}


def recording_integrate_velocity(self, infer_idx, cur_denoise_step):
    """Read chunk 1's state before MAGI-1's own integrate_velocity runs, then call it unchanged."""
    (per_stage, _, denoise_idx), (offset, start, end, t_start, t_end) = \
        self.generate_denoise_status_and_sequences(infer_idx, cur_denoise_step)
    if start <= offset < end and not RECORD.get("done"):
        x, v = self.x_chunks[infer_idx], self.velocities[infer_idx]
        if start > offset and denoise_idx == 0:                       # MAGI-1 strips the extra clean chunk
            x, v = x[:, :, self.chunk_width:], v[:, :, self.chunk_width:]
        t = self.get_timestep(self.ts[infer_idx], per_stage, t_start, t_end, denoise_idx)[offset - start].item()
        width = slice((offset - start) * self.chunk_width, (offset - start + 1) * self.chunk_width)
        x1, v1 = x[0, :, width].float(), v[0, :, width].float()
        x0 = x1 + v1 * (1.0 - t)                                      # flow step straight to clean (t = 1)
        RECORD["t"].append(t)
        RECORD["v_norm"].append(v1.norm().item())
        RECORD["x0"].append(F.adaptive_avg_pool3d(x0[None], (x0.shape[1], 12, 20))[0].half().cpu())
    result = ORIGINAL(self, infer_idx, cur_denoise_step)
    if not RECORD.get("done") and self.chunk_denoise_count[infer_idx][offset] == self.transport_inputs[infer_idx].num_steps:
        final = self.xs[infer_idx][0, :, offset * self.chunk_width:(offset + 1) * self.chunk_width].float()
        RECORD["final"] = F.adaptive_avg_pool3d(final[None], (final.shape[1], 24, 40))[0].half().cpu()
        RECORD["done"] = True
    return result


ORIGINAL = video_generate.SampleTransport.integrate_velocity
video_generate.SampleTransport.integrate_velocity = recording_integrate_velocity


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
parser.add_argument("--num_frames", default="24", help="24 = only the first second (enough for the recorder)")
args = parser.parse_args()

config = MagiConfig.from_json(args.config)
dist_init(config)
rank0 = torch.distributed.get_rank() == 0
model = get_dit(config)

inputs = pd.read_csv(Path(args.inputs) / "prompts.csv")
if args.scenarios != "all":
    wanted = {f"{n:04d}" for n in numbers(args.scenarios)}
    inputs = inputs[inputs.scenario_id.str[:4].isin(wanted)]
out = Path(args.out)
timing_path = out / "timing.csv"

for _, row in inputs.iterrows():
    prefix = process_prefix_video(str(Path(args.inputs) / row["prefix"]), config)
    caption_embs, emb_masks = get_txt_embeddings(row["prompt"], config)
    for num_frames in numbers(args.num_frames):
        model.runtime_config.num_frames = num_frames
        config.runtime_config.num_frames = num_frames
        for seed in numbers(args.seeds):
            path = out / f"{num_frames}f" / row["scenario_id"] / f"candidate_{seed:03d}.mp4"
            record_path = out / "internal" / f"{num_frames}f" / row["scenario_id"] / f"candidate_{seed:03d}.npz"
            if path.exists() and record_path.exists():
                continue
            RECORD.clear()
            RECORD.update(t=[], v_norm=[], x0=[])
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
                record_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(record_path, t=np.array(RECORD["t"]), v_norm=np.array(RECORD["v_norm"]),
                                    x0=torch.stack(RECORD["x0"]).numpy(), final=RECORD["final"].numpy())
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
                      f"{chunk_times[-1]:.0f} s, recorded {len(RECORD['t'])} steps of chunk 1", flush=True)
