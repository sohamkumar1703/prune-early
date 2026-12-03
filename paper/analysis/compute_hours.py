"""GPU time of the experiments, summed from the generation timing logs: how long the first second and a full
video take, and the share of a run spent on the first second (45%).

    python analysis/compute_hours.py

Writes outputs/compute_hours.txt
"""
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
VIDEOS = PROJECT / "data/videos"


def read(pattern):
    return pd.concat([pd.read_csv(f) for f in sorted(VIDEOS.glob(pattern))])


main = read("distill_4.5B/gpu*/timing.csv")
test = main[main.scenario_id.str.contains("perspective-center") & (main.num_frames == 120)]
test = test.drop_duplicates(["scenario_id", "seed"])
more = read("distill_4.5B_more/gpu*/timing.csv")
rerun = read("rerun_check/timing.csv")
assert len(test) == 528 and len(more) == 528
hours = lambda frame: frame.seconds_total.sum() / 3600        # noqa: E731
test_hours = hours(test) + hours(more)
first = test.seconds_when_each_chunk_ready.str.split("/").str[0].astype(float)

lines = ["GPU time from the timing logs, NVIDIA A100 40 GB, in A100-hours.", "",
         f"seeds 0-7, 528 test videos        {hours(test):7.1f}",
         f"seeds 8-15, 528 test videos       {hours(more):7.1f}",
         f"1,056 test videos                 {test_hours:7.1f}",
         f"pilot videos in the main folder   {hours(main) - hours(test):7.1f}   ({len(main) - len(test)} videos)",
         f"same-seed reruns                  {hours(rerun):7.1f}   ({len(rerun)} videos)",
         "VideoScore2 (estimate, not logged)   15.0",
         f"report total: test videos + reruns + VideoScore2 = {test_hours + hours(rerun) + 15:.0f}",
         "", "Seeds 0-7, mean per video:",
         f"full 5 s video        {test.seconds_total.mean() / 60:5.1f} min",
         f"first second ready    {first.mean() / 60:5.1f} min   ({(first / test.seconds_total).mean():.1%} of the run)"]

previews = sorted((PROJECT / "data/early_guesses/preview_4.5B").glob("gpu*/preview_timing.csv"))
if previews:
    timing = pd.concat([pd.read_csv(f) for f in previews]).drop_duplicates(["scenario_id", "seed", "t"])
    total = test.set_index(["scenario_id", "seed"]).seconds_total
    lines += ["", "Deciding before 1 s: when each guess is ready, and GPU time saved by keeping 1 of 8 there",
              "(cost = 8 x share + 1 x (1 - share) full videos, out of 8)."]
    shares = {}
    for level in (0.02, 0.10, 0.30):
        part = timing[timing.t.round(2) == level].set_index(["scenario_id", "seed"])
        shares[level] = (part.seconds_ready / total.loc[part.index]).mean()
    shares[1.00] = (first / test.seconds_total).mean()
    for level, share in shares.items():
        lines.append(f"t = {level:.2f}   share {share:5.1%}   saved {1 - (8 * share + 1 - share) / 8:4.0%}")
    lines.append(f"preview recording so far: {timing.groupby(['scenario_id', 'seed']).seconds_ready.max().sum() / 3600:.1f} A100-hours")

text = "\n".join(lines) + "\n"
(PROJECT / "outputs/compute_hours.txt").write_text(text)
print(text)
