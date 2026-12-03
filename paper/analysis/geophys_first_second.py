"""GeoPhys++ given only the first second of our MAGI-1 4.5B videos (Table 1).

The features of the finished videos are cut to their first second, then GeoPhys++ runs unchanged.
Run geophys_our_videos.py first. Uses the `geophys` environment.

    python analysis/geophys_first_second.py
    python analysis/geophys_first_second.py --more    # seeds 8-15, for Table 3

Writes outputs/magi_4.5B/distill_4.5B_main/geophys_first_second.txt
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
GEOPHYS = PROJECT.parent / "external" / "GeoPhys"
MAIN = PROJECT / "outputs/magi_4.5B/distill_4.5B_main"
MORE = "--more" in sys.argv
OUT = PROJECT / "outputs/num_candidates/geophys_more" if MORE else MAIN
STORES = str(OUT / "geophys_stores")
os.environ["GEOPHYS_STORES"] = STORES
sys.path.insert(0, str(GEOPHYS))
from geophys import members as gm        # noqa: E402
from geophys.ensemble import fuse        # noqa: E402

TAG, SEEDS, N_BOOT = "ours528", list(range(8, 16)) if MORE else list(range(8)), 10000
config = json.load(open(GEOPHYS / "configs" / "geophys_plusplus_physicsiq.json"))

true = pd.read_csv(PROJECT / "outputs/num_candidates/distill_4.5B_16seeds/per_video_scores.csv" if MORE
                   else MAIN / "per_video_scores.csv", index_col=0)
true = true[true.index.str.contains("perspective-center")][[str(s) for s in SEEDS]].dropna()
assert true.shape == (66, 8)
scenarios, values = list(true.index), true.to_numpy()


class FirstSecondsOnly:
    """A GeoPhys feature store that shows only its first `frames` frames (12 per second)."""
    def __init__(self, store, frames):
        self.store, self.frames = store, frames
        self.meta, self.layers, self.atoms = store.meta, store.layers, store.atoms

    @property
    def gram(self):
        return self.store.gram[..., :self.frames, :self.frames]

    def tokens(self, variant):
        steps = self.store.tokens(variant)
        return None if steps is None else (steps[0][..., :self.frames - 1], steps[1][..., :self.frames - 2])


def members_at(seconds):
    root = None
    if seconds < 5:
        frames = int(round(12 * seconds))
        root = f"{STORES}#first{frames}"
        for member in config["members"]:
            real = gm.open_store(TAG, member["backbone"], member["prep"], STORES)
            gm._CACHE[(TAG, member["backbone"], member["prep"], root)] = FirstSecondsOnly(real, frames)
    tables = []
    for member in config["members"]:
        member_values = gm.compute_member(member, TAG, root)
        store = gm.open_store(TAG, member["backbone"], member["prep"], STORES)
        table = np.full((len(scenarios), len(SEEDS)), np.nan)
        for entry in store.meta["index"]:
            table[scenarios.index(entry["scen"]), SEEDS.index(entry["cand"])] = member_values[entry["vi"]]
        tables.append(table)
    return np.stack(tables)                                    # [members, 66, 8]


def scores_at(seconds):
    return np.asarray(fuse(list(members_at(seconds)), config["fusion"]))          # lower is better


def row(seconds):
    pick = values[np.arange(66), scores_at(seconds).argmin(1)]
    gain = pick - values.mean(1)
    rng = np.random.default_rng(0)
    boot = [gain[rng.integers(0, 66, 66)].mean() for _ in range(N_BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return f"pick {pick.mean():6.2f}   gain {gain.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


lines = ["GeoPhys++ on MAGI-1 4.5B, 66 center scenarios x 8 candidates. The first-second row cuts the feature stores",
         "to 12 frames, as on 24B. Gain = pick minus random pick, 95% CI resampling experiments.", "",
         f"random pick             {values.mean(1).mean():6.2f}",
         f"GeoPhys++, first 1 s    {row(1.0)}",
         f"GeoPhys++, whole 5 s    {row(5.0)}",
         f"oracle                  {values.max(1).mean():6.2f}"]
np.save(OUT / "geophys_members_1s.npy", members_at(1.0))
if MORE:
    np.save(OUT / "geophys_members_5s.npy", members_at(5.0))
text = "\n".join(lines) + "\n"
(OUT / "geophys_first_second.txt").write_text(text)
print(text)
