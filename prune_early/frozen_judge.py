"""
The frozen early judge (step 4). Chosen on 2026-10-28 on all 198 released MAGI-1 scenarios, then
fixed: do NOT change anything in this file or in frozen_judge.json once new videos exist.

What it does, for one scenario: read the first second of each candidate, make Physics-IQ-style
motion masks, and score each candidate by three signals (all "higher is better"):
  consensus_overlap  how much the area where it moves overlaps where the other candidates move
  area               how much of the frame moves at all
  consensus_corr     the same as consensus_overlap, but weighting by how much moves where
Each signal is rescaled within the scenario (median 0, typical spread 1) and the three are added.
Keep the K candidates with the highest total.

Only the first second of the candidates is used: no real future frames, no later frames.

    from prune_early import frozen_judge
    scores = frozen_judge.score(list_of_16_mp4_paths)        # higher = better
    keep = frozen_judge.keep(list_of_16_mp4_paths, 4)        # indices of the 4 to finish
"""
import json
from pathlib import Path

import cv2
import numpy as np

from prune_early.early_signals import _corr, motion_grid

SPEC = json.load(open(Path(__file__).with_name("frozen_judge.json")))


def first_second_grids(path, seconds=SPEC["seconds"]):
    """Motion grids (18 x 32, fraction of pixels moving) for the first `seconds` of one video."""
    fps = cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS) or SPEC["assumed_fps"]
    return motion_grid(path, max_frames=int(round(fps * seconds)))


def signals_from_grids(grids):
    """grids: one [frames, 18, 32] array per candidate. Returns {signal: [n_candidates]} (raw values)."""
    moving = [g[1:].astype(np.float32) for g in grids]          # frame 0 has no motion; float32 as when tuned
    maps = [m.sum(0) for m in moving]                             # where, and how much, each candidate moves
    areas = [m.max(0) > SPEC["area_threshold"] for m in moving]   # where it moves at all
    n = len(grids)
    out = {"consensus_overlap": np.zeros(n), "area": np.zeros(n), "consensus_corr": np.zeros(n)}
    for k in range(n):
        others = [o for o in range(n) if o != k]
        out["area"][k] = areas[k].mean()
        out["consensus_corr"][k] = np.mean([_corr(maps[k], maps[o]) for o in others])
        out["consensus_overlap"][k] = np.mean([(areas[k] & areas[o]).sum() / max((areas[k] | areas[o]).sum(), 1)
                                               for o in others])
    return out


def robust_z(values):
    """Within-scenario rescaling: (x - median) / (1.4826 * MAD), clipped to +-30 (GeoPhys's z_mad)."""
    values = np.asarray(values, np.float64)
    median = np.median(values)
    spread = 1.4826 * np.median(np.abs(values - median)) + 1e-9
    return np.clip((values - median) / spread, -30, 30)


def score_from_grids(grids):
    raw = signals_from_grids(grids)
    return sum(robust_z(raw[s["name"]]) * (1 if s["prefer"] == "higher" else -1) for s in SPEC["signals"])


def score(paths):
    """One score per candidate video of a single scenario; higher = better. Needs all candidates together."""
    return score_from_grids([first_second_grids(p) for p in paths])


def keep(paths, k):
    """Indices of the k candidates to finish (best first)."""
    return list(np.argsort(-score(paths), kind="stable")[:k])
