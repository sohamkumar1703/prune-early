"""Score generated candidates with the official Physics-IQ Verified scorer and with the frozen judge.
Works for any folder laid out as paper/generation/generate.py writes it.

    python analysis/evaluate_candidates.py data/videos/distill_4.5B outputs/magi_4.5B/distill_4.5B_main
    python analysis/evaluate_candidates.py data/wan22_videos/wan22_a14b outputs/wan22/wan22_a14b --fps 16

Reads <videos>[/gpu*]/120f/<scenario>/candidate_<seed>.mp4 and writes to <out>:
  per_video_scores.csv   the official Physics-IQ Verified score of each candidate (cached per seed)
  judge_scores.csv       the frozen judge's score of each candidate (first second only)
  summary.txt            random pick, judge pick and best possible pick, with confidence intervals

The official scorer needs all 3 camera views of an experiment. A missing view borrows another view's file so the
scorer runs, and is then dropped from the results.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P))
sys.path.insert(0, str(P.parent / "external" / "physics-IQ-benchmark"))
from physiq.binary_mask_generator import generate_mask                    # official
from physiq.calculate_and_write_metrics_to_csv import process_videos      # official
from physiq.calculate_iq_score_stable import IQTable, VIEWS, clip         # official
from prune_early import frozen_judge as fj                                # frozen, do not edit

REAL = P / "data" / "physics-IQ-benchmark-verified"
FPS = int(sys.argv[sys.argv.index("--fps") + 1]) if "--fps" in sys.argv else 24     # the videos' frame rate
REAL_VIDEOS, REAL_MASKS = REAL / f"split-videos/testing/{FPS}FPS", REAL / f"video-masks/real/{FPS}FPS"
N_PROCESSES = 2   # each worker holds ~4.5 GB of frames: more than 2 makes this Mac swap
N_BOOT = 10000


def find_candidates(videos):
    """{(scenario, seed): path} for the 5 s videos, whether or not they are split into gpu*/ folders."""
    found = {}
    for path in sorted(Path(videos).glob("**/120f/*/candidate_*.mp4")):
        found[(path.parent.name, int(path.stem.split("_")[1]))] = path
    return found


def link_fresh(folder):
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    return folder


def score_seed(seed, paths, out):
    """Official per-video scores for one seed. paths: {scenario: mp4}. Returns {scenario: score, 0-100}."""
    csv_path = out / f"metrics_seed{seed:03d}.csv"
    done = out / f"metrics_seed{seed:03d}.scenarios.txt"
    wanted = sorted(paths)
    by_experiment = {}
    for scenario in wanted:
        number, view, experiment = scenario.split("_", 2)
        by_experiment.setdefault(experiment, {})[view] = paths[scenario]

    if not (csv_path.exists() and done.exists() and done.read_text().split("\n") == wanted):
        # the official code walks every real file, so show it only the experiments we have
        real_links = link_fresh(out / "tmp_real")
        gen_links = link_fresh(out / "tmp_generated")
        for real in REAL_VIDEOS.glob("*.mp4"):
            if real.name.split("_")[5].removesuffix(".mp4") in by_experiment:
                (real_links / real.name).symlink_to(real.resolve())
                if "take-1" in real.name:
                    number, experiment = real.name.split("_")[0], real.name.split("_")[5].removesuffix(".mp4")
                    view = real.name.split("_")[3]
                    source = by_experiment[experiment].get(view, next(iter(by_experiment[experiment].values())))
                    (gen_links / f"{number}_{view}_{experiment}.mp4").symlink_to(Path(source).resolve())
        masks = out / "masks" / f"seed{seed:03d}"
        masks.mkdir(parents=True, exist_ok=True)
        # the official code renames the mask file, so look it up by the video's number (as in notebook 01)
        todo = [v for v in sorted(gen_links.glob("*.mp4")) if not list(masks.glob(f"{v.name[:4]}_*"))]
        Parallel(n_jobs=N_PROCESSES)(delayed(generate_mask)(str(v), str(masks / v.name), is_real=False) for v in todo)
        process_videos(real_folder=str(real_links), generated_folder=str(gen_links),
                       binary_real_folder=str(REAL_MASKS), binary_generated_folder=str(masks),
                       csv_file_path=str(csv_path), fps=FPS, video_time_selection="first", n_processes=N_PROCESSES)
        done.write_text("\n".join(wanted))
        shutil.rmtree(real_links), shutil.rmtree(gen_links)

    table = IQTable.from_csv(str(csv_path))
    by_view = clip(table.compute_scores_scenario_by_view())["final_arithmetic"].to_numpy()
    by_view = by_view.reshape(len(table), len(VIEWS))           # rows = experiments, columns = views
    experiments = table.df["scenario"].str.removesuffix(".mp4")
    scores = {(e, v): by_view[i, j] for i, e in enumerate(experiments) for j, v in enumerate(VIEWS)}
    return {s: 100 * scores[(s.split("_", 2)[2], s.split("_", 2)[1])] for s in wanted}


def summarize(scores, judge):
    """scores, judge: same-shaped [scenarios, seeds] tables. Only scenarios with all seeds are compared."""
    complete = scores.notna().all(axis=1) & judge.notna().all(axis=1)
    true, picks = scores[complete].to_numpy(), judge[complete].to_numpy()
    n, c = true.shape
    order, rows = np.argsort(-picks, axis=1, kind="stable"), np.arange(n)
    lines = [f"{n} scenarios with all {c} candidates (left out: {(~complete).sum()})",
             f"random pick                {true.mean():6.2f}",
             f"judge picks 1              {true[rows, order[:, 0]].mean():6.2f}"]
    for k in [2, 4, 8]:
        if k < c:
            lines.append(f"judge keeps {k}, mean of kept {true[rows[:, None], order[:, :k]].mean():6.2f}")
    lines += [f"judge's worst 1            {true[rows, order[:, -1]].mean():6.2f}",
              f"best possible 1            {true.max(1).mean():6.2f}"]
    gain = true[rows, order[:, 0]] - true.mean(1)
    # confidence interval: resample experiments (all cameras of an experiment together)
    experiment = np.array([s.split("_", 2)[2] for s in scores.index[complete]])
    groups = [np.where(experiment == e)[0] for e in np.unique(experiment)]
    rng = np.random.default_rng(0)
    boot = [np.concatenate([gain[groups[g]] for g in rng.integers(0, len(groups), len(groups))]).mean()
            for _ in range(N_BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])
    lines.append(f"judge pick - random        {gain.mean():+6.2f}   95% CI [{low:+.2f}, {high:+.2f}], "
                 f"{len(groups)} experiments")
    agreement = [spearmanr(j, s)[0] for j, s in zip(picks, true) if np.ptp(s) > 0 and np.ptp(j) > 0]
    lines.append(f"within-scenario agreement  {np.nanmean(agreement):6.3f}   mean spread (SD) {true.std(1).mean():.2f}")
    return "\n".join(lines)


def main():
    videos, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    found = find_candidates(videos)
    if not found:
        sys.exit(f"no 120f videos under {videos}")
    seeds = sorted({seed for _, seed in found})
    scenarios = sorted({s for s, _ in found})
    print(f"{len(found)} videos, {len(scenarios)} scenarios, {len(seeds)} seeds", flush=True)

    scores = pd.DataFrame(index=scenarios, columns=seeds, dtype=float)
    for seed in seeds:
        result = score_seed(seed, {s: p for (s, k), p in found.items() if k == seed}, out)
        scores.loc[list(result), seed] = pd.Series(result)
        print("scored seed", seed, flush=True)
    scores.to_csv(out / "per_video_scores.csv")

    def judge_one(scenario):
        have = [k for k in seeds if (scenario, k) in found]
        return scenario, have, fj.score([found[(scenario, k)] for k in have]) if len(have) > 1 else None
    judge = pd.DataFrame(index=scenarios, columns=seeds, dtype=float)
    for scenario, have, values in Parallel(n_jobs=4)(delayed(judge_one)(s) for s in scenarios):
        if values is not None:
            judge.loc[scenario, have] = values
    judge.to_csv(out / "judge_scores.csv")

    text = summarize(scores, judge)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":   # needed: macOS starts worker processes by re-importing this file
    main()
