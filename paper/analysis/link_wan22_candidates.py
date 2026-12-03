"""Lay out the downloaded public Wan 2.2 candidates the way evaluate_candidates.py reads them (as symlinks).

    python analysis/link_wan22_candidates.py

data/wan22_videos/hf/<folder>/<NNNN>/<scenario>_cXX.mp4  ->  data/wan22_videos/<model>/120f/<scenario>/candidate_0XX.mp4
Scenarios with fewer than 16 candidates are left out.
"""
import collections
from pathlib import Path

P = Path(__file__).resolve().parent.parent
HF = P / "data/wan22_videos/hf"
for folder, model in (("wan22_5b_candidates", "wan22_5b"), ("wan22_a14b", "wan22_a14b")):
    files = sorted((HF / folder).glob("*/*.mp4"))
    by_scenario = collections.defaultdict(list)
    for f in files:
        scenario, _, cand = f.stem.rpartition("_c")
        by_scenario[scenario].append((int(cand), f))
    kept = 0
    for scenario, items in by_scenario.items():
        if len(items) < 16:
            continue
        kept += 1
        for cand, f in items:
            link = P / f"data/wan22_videos/{model}/120f/{scenario}/candidate_{cand:03d}.mp4"
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.exists():
                link.symlink_to(f.resolve())
    print(f"{model}: {len(files)} videos, {len(by_scenario)} scenarios, {kept} with all 16 kept")
