"""Run GeoPhys++, the strongest published physics verifier, unchanged on our finished 5 s videos.
Uses the `geophys` environment.

    python analysis/geophys_our_videos.py data/videos/distill_4.5B outputs/magi_4.5B/distill_4.5B_main --seeds 0-7

Reads <videos>[/gpu*]/120f/<scenario>/candidate_<seed>.mp4 and writes to <out>:
  geophys_scores.csv     the GeoPhys++ score of each candidate (LOWER is better, unlike our judge)
  geophys_stores/        extracted features, so a rerun is quick

--skip dinov3 leaves out those members. That is no longer GeoPhys++, so it writes geophys_scores_NOT_FULL.csv.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[1]
GEOPHYS = P.parent / "external" / "GeoPhys"
sys.path.insert(0, str(GEOPHYS))

parser = argparse.ArgumentParser()
parser.add_argument("videos")
parser.add_argument("out")
parser.add_argument("--seeds", default="0-3", help="e.g. 0-3 or 0-7; each scenario must have all of them")
parser.add_argument("--device", default="cpu", help="cpu or cuda (GeoPhys's CORnet pooling step fails on Apple mps)")
parser.add_argument("--skip", default="", help="backbone to leave out, for checks only")
args = parser.parse_args()

out = Path(args.out).resolve()
os.environ["GEOPHYS_STORES"] = str(out / "geophys_stores")    # read by geophys.extract when imported
from geophys.ensemble import fuse
from geophys.extract import ensure_store
from geophys.members import _CACHE, compute_member, open_store

first, _, last = args.seeds.partition("-")
seeds = list(range(int(first), int(last or first) + 1))
config = json.load(open(GEOPHYS / "configs" / "geophys_plusplus_physicsiq.json"))
members = [m for m in config["members"] if m["backbone"] != args.skip]

found = {}
for path in sorted(Path(args.videos).resolve().glob("**/candidate_*.mp4")):
    if "24f" not in path.parts:
        found[(path.parent.name, int(re.search(r"candidate_(\d+)", path.name)[1]))] = str(path)
scenarios = sorted({s for s, _ in found if all((s, seed) in found for seed in seeds)})
if not scenarios:
    sys.exit("no scenario has all of these seeds")
videos = [found[(s, seed)] for s in scenarios for seed in seeds]
index = [{"scen": s, "cand": seed, "vi": i * len(seeds) + k} for i, s in enumerate(scenarios) for k, seed in enumerate(seeds)]
print(f"{len(scenarios)} scenarios x {len(seeds)} seeds = {len(videos)} videos | {len(members)} of {len(config['members'])} members")

tag = f"ours{len(videos)}"                                     # geophys refuses a store made from other videos
need = {}
for member in members:
    need.setdefault((member["backbone"], member["prep"]), set()).add(str(member["layer"]))
for (backbone, prep), layers in sorted(need.items()):
    ensure_store(tag, backbone, prep, videos, dict(scenarios=scenarios, index=index), sorted(layers), args.device)
_CACHE.clear()

tables = []
for member in members:
    values = compute_member(member, tag)
    store = open_store(tag, member["backbone"], member["prep"])
    table = np.full((len(scenarios), len(seeds)), np.nan)
    for entry in store.meta["index"]:
        table[scenarios.index(entry["scen"]), seeds.index(entry["cand"])] = values[entry["vi"]]
    tables.append(table)

np.save(out / "geophys_members.npy", np.stack(tables))             # members x scenarios x seeds, to re-fuse on subsets
scores = pd.DataFrame(fuse(tables, config["fusion"]), index=scenarios, columns=seeds)
name ="geophys_scores_NOT_FULL.csv" if args.skip else "geophys_scores.csv"
scores.to_csv(out / name)
print("wrote", out / name)
