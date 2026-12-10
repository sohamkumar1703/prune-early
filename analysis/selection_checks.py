"""Cross-check the frozen judge's picks using archived scores. Pass the project root."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main(root):
    folder = root / "paper/outputs/magi_4.5B/distill_4.5B_main"
    geophys = pd.read_csv(folder / "geophys_scores.csv", index_col=0)
    seeds = list(map(str, range(8)))
    assert geophys.shape == (66, 8)
    assert geophys.index.str.contains("perspective-center").all()
    geophys = geophys[seeds]
    def aligned(name):
        scores = pd.read_csv(folder / name, index_col=0).loc[geophys.index, seeds]
        assert scores.notna().all().all()
        return scores.to_numpy()
    judge = aligned("judge_scores.csv")
    truth = aligned("per_video_scores.csv")
    rows = np.arange(len(judge))
    picks = judge.argmax(axis=1)
    # Lower is better for GeoPhys++. Rank 1 is the best. Use average ranks for ties.
    ranks = geophys.rank(axis=1, ascending=True).to_numpy()
    picked = ranks[rows, picks]
    differences = ranks.mean(axis=1) - picked
    rng = np.random.default_rng(0)
    boot = rng.choice(differences, (10000, len(rows)), replace=True).mean(axis=1)
    print("Mean selected rank, random rank:", picked.mean(), ranks.mean())
    print("Rank improvement and 95% CI:", differences.mean(), np.percentile(boot, [2.5, 97.5]))
    labels = pd.read_csv(root / "external/physics-IQ-benchmark/descriptions/descriptions_original.csv")
    categories = dict(zip(labels.scenario.str[:4], labels.category))
    failures = truth[rows, picks] < truth.mean(axis=1)
    print(pd.DataFrame({"category": [categories[s[:4]] for s in geophys.index],
                        "below_mean": failures}).groupby("category").below_mean.agg(["sum","count"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parents[1], help="repository root (default: this repository)")
    main(parser.parse_args().root)
