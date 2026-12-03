"""Prune Early with MAGI-1: start N candidates, stop each after its first second, finish only the best K.

Run it through scripts/prune_magi.sh, which sets up MAGI-1's environment and starts torchrun from the MAGI-1 folder:

    bash scripts/prune_magi.sh --prompt "A ball rolls off the table." --prefix my_clip.mp4 --candidates 8 --keep 1

What it does, on one GPU:
  1. For each seed, start MAGI-1 from the prefix video (the start of the scene, at 24 fps), generate the
     first 1-second chunk, save it, and stop that run. Nothing after the first chunk is computed.
  2. Score the N first seconds with the frozen judge (prune_early.score) and pick the best K.
  3. Finish the K picked seeds from where they stopped (scripts/magi_resume.py saves each run's state at 1 s).
     With --restart they start over instead, as MAGI-1's own code would, which repeats their first second.

Writes, under --out:
  first_second/seed_<s>.mp4   the first second of every candidate
  final/seed_<s>.mp4          the finished videos of the kept seeds
  state/seed_<s>.pt           the paused runs (about 90 MB each), deleted at the end unless --keep_states
  result.json                 the judge's scores, the kept seeds and how long each part took (seconds)
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch

import prune_early
from inference.common import MagiConfig
from inference.infra.distributed import dist_init
from inference.model.dit import get_dit
from inference.pipeline.prompt_process import get_txt_embeddings
from inference.pipeline.video_process import post_chunk_process, process_prefix_video, save_video_to_disk
from magi_resume import Run                     # scripts/magi_resume.py, next to this file

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--prompt", required=True, help="text description of the video")
parser.add_argument("--prefix", required=True, help="video that MAGI-1 continues, for example the last second of a real clip")
parser.add_argument("--candidates", type=int, default=8, help="how many seeds to start (default 8)")
parser.add_argument("--keep", type=int, default=1, help="how many to finish (default 1)")
parser.add_argument("--seconds", type=int, default=5, help="length of the finished video in seconds (default 5)")
parser.add_argument("--first_seed", type=int, default=0, help="seeds are first_seed, first_seed + 1, ...")
parser.add_argument("--out", default="prune_early_out", help="output folder")
parser.add_argument("--config", required=True, help="MAGI-1 config (scripts/magi_4.5B_distill_1gpu.json)")
parser.add_argument("--restart", action="store_true", help="finish kept seeds from the start instead of resuming")
parser.add_argument("--keep_states", action="store_true", help="keep the paused runs in <out>/state/")
args = parser.parse_args()

config = MagiConfig.from_json(args.config)
dist_init(config)
model = get_dit(config)
fps = config.runtime_config.fps
chunk = fps                                     # MAGI-1 makes one second (24 frames) per chunk
model.runtime_config.num_frames = config.runtime_config.num_frames = args.seconds * fps
seeds = list(range(args.first_seed, args.first_seed + args.candidates))

out = Path(args.out)
(out / "first_second").mkdir(parents=True, exist_ok=True)
(out / "final").mkdir(parents=True, exist_ok=True)
(out / "state").mkdir(parents=True, exist_ok=True)
prefix = process_prefix_video(args.prefix, config)
caption_embs, emb_masks = get_txt_embeddings(args.prompt, config)


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def decode(latents):
    return torch.cat([post_chunk_process(latent, config) for latent in latents], dim=0)


# 1. the first second of every candidate, then pause it
first_paths, first_secs = [], []
for seed in seeds:
    torch.cuda.synchronize()
    tic = time.time()
    run = Run(model, prefix, caption_embs, emb_masks, seed)
    frames = decode(run.chunks(stop_after=1))   # stop here, later chunks are never computed
    torch.save(run.state(), out / "state" / f"seed_{seed}.pt")
    del run
    free_gpu()
    seconds = time.time() - tic
    path = out / "first_second" / f"seed_{seed}.mp4"
    save_video_to_disk(frames[:chunk], str(path), fps=fps)
    first_paths.append(str(path))
    first_secs.append(round(seconds, 1))
    print(f"seed {seed}: first second ready in {seconds:.0f} s", flush=True)

# 2. the judge
tic = time.time()
scores = prune_early.score(first_paths)
kept = [seeds[i] for i in prune_early.keep(first_paths, args.keep)]
judge_secs = time.time() - tic
print(f"judge: {judge_secs:.1f} s, finishing seed(s) {kept}", flush=True)

# 3. finish the kept seeds, from where they paused (or from the start with --restart)
final_secs = {}
for seed in kept:
    torch.cuda.synchronize()
    tic = time.time()
    if args.restart:
        run = Run(model, prefix, caption_embs, emb_masks, seed)
    else:
        run = Run.resume(model, prefix, caption_embs, emb_masks, torch.load(out / "state" / f"seed_{seed}.pt"))
    frames = decode(run.chunks(replay=True))
    del run
    free_gpu()
    seconds = time.time() - tic
    save_video_to_disk(frames[:args.seconds * fps], str(out / "final" / f"seed_{seed}.mp4"), fps=fps)
    final_secs[seed] = round(seconds, 1)
    print(f"seed {seed}: finished in {seconds:.0f} s ({'restarted' if args.restart else 'resumed'}), "
          f"saved to {out / 'final'}", flush=True)

if not args.keep_states:
    for f in (out / "state").glob("seed_*.pt"):
        f.unlink()
    (out / "state").rmdir()

(out / "result.json").write_text(json.dumps({
    "prompt": args.prompt, "prefix": args.prefix, "seeds": seeds,
    "judge_scores": {str(s): round(float(v), 4) for s, v in zip(seeds, scores)}, "kept": kept,
    "first_second_seconds": dict(zip(map(str, seeds), first_secs)), "judge_seconds": round(judge_secs, 2),
    "final_seconds": {str(s): v for s, v in final_secs.items()},
    "finished_by": "restart" if args.restart else "resume",
}, indent=2))
print("done, see", out / "result.json")
