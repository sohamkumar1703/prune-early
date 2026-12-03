"""Prune for real and time it, instead of projecting the saving from finished runs.
Run through paper/generation/run_stop_test.sh, which starts it with torchrun from the MAGI-1 folder.

For each scenario, on one GPU:
  1. start each seed, save its first 1-second chunk, and stop that run (nothing after chunk 1 is computed),
  2. run the frozen judge on the 8 first seconds and time it,
  3. finish only the kept seed, from the start, since MAGI-1's own code cannot resume. The same seed gives the
     same video as the main run, which is checked by comparing the files.

With --resume (or RESUME=1), step 1 saves each run's state at 1 s (scripts/magi_resume.py) and step 3 continues
the kept seed from there instead of starting over. The finished video must still match the main run's file.

Writes <out>/<scenario>/first_second/, <out>/<scenario>/kept/ and one row per scenario to <out>/stop_test.csv
(all times in seconds). paper/analysis/stop_test_results.py summarizes it.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
import subprocess
import sys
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

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts")]    # magi_resume.py, next to this file or in scripts/

JUDGE = """
import json, sys, time
tic = time.time()
from prune_early import frozen_judge
paths = json.loads(sys.argv[1])
scores = [float(x) for x in frozen_judge.score(paths)]
print(json.dumps({"scores": scores, "seconds_inside": time.time() - tic}))
"""


def numbers(text):
    """'0-3,7' -> [0, 1, 2, 3, 7]"""
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--inputs", required=True, help="folder with prompts.csv and prefix/ (generation/make_inputs.py)")
parser.add_argument("--out", required=True)
parser.add_argument("--main", required=True, help="main-run folder with gpu*/120f/<scenario>/candidate_<seed>.mp4")
parser.add_argument("--scenarios", default="134", help="scenario numbers, e.g. 134 or 2,134,155")
parser.add_argument("--seeds", default="0-7")
parser.add_argument("--judge_root", default=os.environ.get("JUDGE_ROOT", ""), help="folder that holds prune_early/")
parser.add_argument("--judge_python", default=os.environ.get("JUDGE_PYTHON", "python"))
parser.add_argument("--resume", action="store_true", default=os.environ.get("RESUME") == "1",
                    help="pause each run at 1 s and resume the kept seed instead of restarting it")
args = parser.parse_args()
if args.resume:
    from magi_resume import Run

config = MagiConfig.from_json(args.config)
dist_init(config)
model = get_dit(config)
model.runtime_config.num_frames = config.runtime_config.num_frames = 120     # as in the main run
seeds = numbers(args.seeds)

inputs = pd.read_csv(Path(args.inputs) / "prompts.csv")
inputs = inputs[inputs.scenario_id.str[:4].isin({f"{n:04d}" for n in numbers(args.scenarios)})]
out = Path(args.out)
log_path = out / "stop_test.csv"
done = set(pd.read_csv(log_path).scenario_id) if log_path.exists() else set()


def run(seed, prefix, caption_embs, emb_masks, first_only):
    """One MAGI-1 run. Returns (frames, seconds when chunk 1 was ready, seconds in all)."""
    set_random_seed(seed)
    torch.cuda.synchronize()
    start, chunks, first = time.time(), [], None
    gen = generate_per_chunk(model=model, prefix_video=prefix, caption_embs=caption_embs, emb_masks=emb_masks)
    for chunk in gen:
        chunks.append(post_chunk_process(chunk, config))
        torch.cuda.synchronize()
        if first is None:
            first = time.time() - start
        if first_only:
            gen.close()                      # stop the run: nothing after the first chunk is computed
            break
    del gen
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return torch.cat(chunks, dim=0), first, time.time() - start


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def first_second_paused(seed, prefix, caption_embs, emb_masks, state_path):
    """Run the first chunk, save the run's state and free the GPU. Returns (frames, seconds to chunk 1,
    seconds to save the state, seconds in all)."""
    torch.cuda.synchronize()
    start = time.time()
    run = Run(model, prefix, caption_embs, emb_masks, seed)
    frames = torch.cat([post_chunk_process(c, config) for c in run.chunks(stop_after=1)], dim=0)
    torch.cuda.synchronize()
    first = time.time() - start
    torch.save(run.state(), state_path)
    saved = time.time() - start - first
    del run
    free_gpu()
    return frames, first, saved, time.time() - start


def finish_resumed(prefix, caption_embs, emb_masks, state_path):
    """Load a paused run and finish it. Returns (frames of the whole video, seconds)."""
    torch.cuda.synchronize()
    start = time.time()
    run = Run.resume(model, prefix, caption_embs, emb_masks, torch.load(state_path))
    frames = torch.cat([post_chunk_process(c, config) for c in run.chunks(replay=True)], dim=0)
    del run
    free_gpu()
    return frames, time.time() - start


for _, row in inputs.iterrows():
    sid = row["scenario_id"]
    if sid in done:
        continue
    prefix = process_prefix_video(str(Path(args.inputs) / row["prefix"]), config)
    caption_embs, emb_masks = get_txt_embeddings(row["prompt"], config)
    folder = out / sid
    (folder / "first_second").mkdir(parents=True, exist_ok=True)
    (folder / "kept").mkdir(parents=True, exist_ok=True)

    # 1. first second of every seed, then stop
    first_paths, first_secs, first_of = [], [], {}
    state_secs = {}
    for seed in seeds:
        if args.resume:
            (folder / "state").mkdir(exist_ok=True)
            frames, first, state_secs[seed], total = first_second_paused(
                seed, prefix, caption_embs, emb_masks, folder / "state" / f"seed_{seed:03d}.pt")
            first_of[seed] = first
        else:
            frames, first, total = run(seed, prefix, caption_embs, emb_masks, first_only=True)
        path = folder / "first_second" / f"candidate_{seed:03d}.mp4"
        save_video_to_disk(frames[:24], str(path), fps=config.runtime_config.fps)
        first_paths.append(str(path))
        first_secs.append(round(total, 2))
        print(f"{sid} seed {seed}: first second in {first:.0f} s, stopped at {total:.0f} s", flush=True)

    # 2. the frozen judge, in its own python, timed from launch to answer
    tic = time.time()
    res = subprocess.run([args.judge_python, "-c", JUDGE, json.dumps(first_paths)], cwd=args.judge_root or None,
                         capture_output=True, text=True, check=True)
    judge_wall = time.time() - tic
    answer = json.loads(res.stdout.strip().splitlines()[-1])
    scores = answer["scores"]
    kept = seeds[max(range(len(seeds)), key=lambda i: (scores[i], -i))]      # highest score, lowest seed on ties
    print(f"{sid}: judge kept seed {kept} in {judge_wall:.1f} s", flush=True)

    # 3. finish the kept seed: resume it from its saved state, or run it again from the start
    if args.resume:
        frames, total = finish_resumed(prefix, caption_embs, emb_masks, folder / "state" / f"seed_{kept:03d}.pt")
        first = first_of[kept]
        for f in (folder / "state").glob("seed_*.pt"):
            f.unlink()                                       # about 90 MB each, not needed any more
    else:
        frames, first, total = run(kept, prefix, caption_embs, emb_masks, first_only=False)
    kept_path = folder / "kept" / f"candidate_{kept:03d}.mp4"
    save_video_to_disk(frames[:120], str(kept_path), fps=config.runtime_config.fps)
    main = sorted(Path(args.main).glob(f"gpu*/120f/{sid}/candidate_{kept:03d}.mp4"))
    same = (md5(kept_path) == md5(main[0])) if main else None
    how = "resumed" if args.resume else "finished"
    print(f"{sid}: kept seed {kept} {how} in {total:.0f} s, identical to the main run: {same}", flush=True)

    new = not log_path.exists()
    with open(log_path, "a") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["scenario_id", "seeds", "first_second_seconds", "judge_seconds_wall", "judge_seconds_inside",
                        "judge_scores", "kept_seed", "kept_full_seconds", "kept_first_chunk_seconds",
                        "same_as_main_run", "gpu"] + (["mode", "kept_resume_seconds", "state_save_seconds"]
                                                      if args.resume else []))
        # in resume mode kept_full_seconds stays empty: the kept seed is never run from start to end
        w.writerow([sid, "/".join(map(str, seeds)), "/".join(map(str, first_secs)), round(judge_wall, 2),
                    round(answer["seconds_inside"], 2), "/".join(f"{s:.4f}" for s in scores), kept,
                    "" if args.resume else round(total, 2), round(first, 2), same, torch.cuda.get_device_name()]
                   + (["resume", round(total, 2), "/".join(f"{state_secs[s]:.2f}" for s in seeds)] if args.resume else []))
