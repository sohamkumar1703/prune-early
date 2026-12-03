"""How long the judge itself takes, so the GPU time saved by stopping early can include it.

Times prune_early.score on 8 first-second clips per scenario (24 frames, 1280 x 720), on a CPU. The clips are
MAGI-1's 24-frame guesses of the first second in data/early_guesses, which have the same size and length as a
finished first second. The judge's time does not depend on what the frames show.

    python analysis/judge_time.py

Writes outputs/judge_time.txt
"""
import collections
import glob
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prune_early import frozen_judge  # noqa: E402

groups = collections.defaultdict(dict)
for p in glob.glob(str(ROOT / "data/early_guesses/preview_4.5B/*/*/candidate_*_t0.30.mp4")):
    groups[Path(p).parent.name][int(re.search(r"candidate_(\d+)_", p).group(1))] = p
n_seeds = 8 if any(len(d) >= 8 for d in groups.values()) else 4     # the repository keeps seeds 0-3 only
sets = {sc: [d[s] for s in range(n_seeds)] for sc, d in groups.items() if all(s in d for s in range(n_seeds))}

times = []
for sc, paths in sorted(sets.items()):
    tic = time.perf_counter()
    frozen_judge.score(paths)
    times.append(time.perf_counter() - tic)
times = np.array(times)

try:
    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
except FileNotFoundError:
    cpu = platform.processor()
first_second_min, full_min, keep = 18.0, 39.9, 1          # outputs/compute_hours.txt, seeds 0-7, A100 timing logs
gpu_full = 8 * full_min
gpu_pruned = 8 * first_second_min + keep * (full_min - first_second_min)
judge_min = times.mean() / 60 * 8 / n_seeds       # reading the clips dominates, so 4 clips scale to 8 by 2x
lines = [
    f"Frozen judge time, {len(times)} scenarios x {n_seeds} first-second clips (24 frames, 1280 x 720), laptop CPU ({cpu}), no GPU.",
    f"per scenario: mean {times.mean():.2f} s, median {np.median(times):.2f} s, max {times.max():.2f} s",
    "",
    f"Per scenario, 8 candidates, keep {keep} (MAGI-1 4.5B, A100 minutes from outputs/compute_hours.txt):",
    f"  all 8 finished               {gpu_full:6.1f} A100-min",
    f"  stop 7 at 1 s, finish 1      {gpu_pruned:6.1f} A100-min + judge {judge_min * 60:.1f} s on CPU",
    f"  saved                        {gpu_full - gpu_pruned:6.1f} A100-min ({1 - gpu_pruned / gpu_full:.1%}), "
    f"judge = {judge_min / gpu_pruned:.3%} of what is spent",
    f"  over the 66 center scenarios {(gpu_full - gpu_pruned) * 66 / 60:6.1f} A100-hours saved",
]
out = ROOT / "outputs/judge_time.txt"
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
