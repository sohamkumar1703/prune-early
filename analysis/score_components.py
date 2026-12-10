"""Reproduce the sampled-pool quality breakdown from saved center-camera runs."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_components(folder, scenarios):
    from physiq.calculate_iq_score_stable import IQTable, VIEWS, clip

    columns = ["spatial_iou_v1_score", "weighted_spatial_iou_v1_score",
               "spatiotemporal_iou_v1_score", "v1_mse_score"]
    experiments = [s.split("_", 2)[2] for s in scenarios]
    by_seed = []
    for seed in range(16):
        table = IQTable.from_csv(str(folder / f"metrics_seed{seed:03}.csv"))
        row_index = pd.Index(table.df.scenario.str.removesuffix(".mp4"))
        rows = row_index.get_indexer(experiments)
        assert row_index.is_unique and (rows >= 0).all()
        data = table.compute_scores_scenario_by_view()[columns].to_numpy()
        views = clip(data).reshape(len(table), len(VIEWS), len(columns))
        by_seed.append(100 * views[rows, list(VIEWS).index("perspective-center")])
    return np.stack(by_seed, axis=1)


def main(root):
    sys.path[:0] = [str(root), str(root / "external/physics-IQ-benchmark")]
    from prune_early.frozen_judge import score_from_grids

    folder = root / "paper/outputs/num_candidates/distill_4.5B_16seeds"
    scores = pd.read_csv(folder / "per_video_scores.csv", index_col=0)
    scores = scores.loc[scores.index.str.contains("perspective-center")].dropna()
    truth = scores[[str(i) for i in range(16)]].to_numpy()
    assert truth.shape == (66, 16)
    components = load_components(folder, scores.index)
    np.testing.assert_allclose(components.mean(axis=-1), truth, atol=1e-6)
    measures = np.stack([truth, components[:,:,:3].mean(axis=-1), components[:,:,3]], axis=-1)
    grids = np.load(folder / "first_second_grids_16seeds.npy", mmap_mode="r")

    # Follow the reported N=2,4,8 sampling order so that the N=8 comparison uses identical sets.
    rng = np.random.default_rng(0)
    for size in (2, 4, 8):
        pools = [np.sort(rng.choice(16, size, replace=False)) for _ in range(200)]
    picked = np.zeros((66, 3))
    random_pick = np.zeros_like(picked)
    for pool in pools:
        for i, scenario_grids in enumerate(grids):
            selected = pool[np.argmax(score_from_grids(scenario_grids[pool]))]
            picked[i] += measures[i, selected]
        random_pick += measures[:, pool].mean(axis=1)
    picked /= len(pools)
    random_pick /= len(pools)
    gains = picked - random_pick
    boot = np.random.default_rng(1).integers(66, size=(10000, 66))
    intervals = np.percentile(gains[boot].mean(axis=1), [2.5, 97.5], axis=0)
    for i, name in enumerate(["Full", "Motion masks (mean)", "Pixel MSE"]):
        print(name, "judge, random, gain, lower, upper:",
              np.round([picked[:,i].mean(), random_pick[:,i].mean(), gains[:,i].mean(), *intervals[:,i]], 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, nargs="?", default=Path(__file__).resolve().parents[1], help="repository root (default: this repository)")
    main(parser.parse_args().project.resolve())
