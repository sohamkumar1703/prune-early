"""Physics-IQ on the first second, as an early oracle. Not a judge: it compares each candidate's first second
with the REAL first second after the switch point, which no judge has when it decides.

The question is how much of a video's final (5 s) Physics-IQ score is already decided in its first second.
Picking the candidate whose first second scores best against the real one is the most a 1 s judge could hope
to know, so it puts our frozen judge's gain in context.

Uses the official scorer unchanged: physiq.process_view with a 24-frame window (frames 0-23 of the candidate,
of both real takes and of their masks) instead of the official 120, then the official IQTable aggregation.
The candidates' masks are the ones made for the 5 s scoring (the mask recipe is causal, so their first 24
frames are the first second's masks).

    python analysis/physiq_first_second.py

Writes outputs/physiq_first_second/<model>/metrics_seedNNN.csv (cached), scores_1s.csv and the summary
outputs/physiq_first_second/summary.txt.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P.parent / "external" / "physics-IQ-benchmark"))
from physiq.calculate_and_write_metrics_to_csv import ViewPaths, process_view    # official
from physiq.calculate_iq_score_stable import IQTable, VIEWS, clip                # official
import cv2
import physiq.calculate_and_write_metrics_to_csv as official


def _load_and_resize_video(filepath, start_frame, end_frame, target_size=None, normalize=True):
    """The official loader, but it stops reading after end_frame instead of decoding the rest of the video.
    Same frames, same resize, so the same arrays, about 5x faster for a 24-frame window."""
    assert Path(filepath).exists(), f"File not found: {filepath}"
    for attempt in range(3):          # under parallel load OpenCV now and then returns no frame, so retry
        cap, frames, frame_idx = cv2.VideoCapture(filepath), [], 0
        while cap.isOpened() and frame_idx < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            if start_frame <= frame_idx:
                if target_size:
                    frame = cv2.resize(frame, target_size)
                if normalize:
                    frame = frame / 255.0
                frames.append(frame)
            frame_idx += 1
        cap.release()
        if len(frames) == end_frame - start_frame:
            break
    if not frames:
        raise ValueError(f"no frames read from {filepath}")
    return np.stack(frames)


official.load_and_resize_video = _load_and_resize_video

FPS, FRAMES, N_BOOT = 24, 24, 10000
REAL = P / "data/physics-IQ-benchmark-verified"
REAL_VIDEOS, REAL_MASKS = REAL / f"split-videos/testing/{FPS}FPS", REAL / f"video-masks/real/{FPS}FPS"
OUT = P / "outputs/physiq_first_second"

MODELS = {   # name: candidate videos, their masks, official 5 s scores and frozen-judge scores
    "magi_24B": dict(videos=lambda s, k: P / f"data/geophys-candidates/videos/candidates/{s}/candidate_{k:03d}.mp4",
                     masks=P / "outputs/magi_24B/magi24b/masks", seeds=range(16),
                     true=P / "outputs/magi_24B/magi24b/per_video_scores.csv",
                     judge=P / "outputs/magi_24B/magi24b/judge_scores.csv"),
    "magi_4.5B": dict(videos=None, masks=P / "outputs/magi_4.5B/distill_4.5B_main/masks", seeds=range(8),
                      true=P / "outputs/magi_4.5B/distill_4.5B_main/per_video_scores.csv",
                      judge=P / "outputs/magi_4.5B/distill_4.5B_main/judge_scores.csv"),
}
_45B = {(p.parent.name, int(p.stem.split("_")[1])): p
        for p in sorted((P / "data/videos").glob("distill_4.5B*/**/120f/*/candidate_*.mp4"))}
MODELS["magi_4.5B"]["videos"] = lambda s, k: _45B[(s, k)]


def real_takes():
    """{experiment (with .mp4): {view: (id take-1, id take-2)}} from the real file names."""
    takes = {}
    for f in sorted(REAL_VIDEOS.glob("*.mp4")):
        number, _, _, view, take, experiment = f.name.split("_")
        takes.setdefault(experiment, {}).setdefault(view, {})[take] = number
    return {e: {v: (t["take-1"], t["take-2"]) for v, t in views.items()} for e, views in takes.items()}


def view_metrics(model, seed, experiment, view, ids):
    official.load_and_resize_video = _load_and_resize_video      # set again in each parallel worker
    id1, id2 = ids
    scenario = f"{id1}_{view}_{experiment.removesuffix('.mp4')}"
    paths = ViewPaths(
        real_v1=str(REAL_VIDEOS / f"{id1}_testing-videos_{FPS}FPS_{view}_take-1_{experiment}"),
        real_v2=str(REAL_VIDEOS / f"{id2}_testing-videos_{FPS}FPS_{view}_take-2_{experiment}"),
        generated=str(MODELS[model]["videos"](scenario, seed)),
        mask_v1=str(REAL_MASKS / f"{id1}_video-masks_{FPS}FPS_{view}_take-1_{experiment}"),
        mask_v2=str(REAL_MASKS / f"{id2}_video-masks_{FPS}FPS_{view}_take-2_{experiment}"),
        mask_generated=str(MODELS[model]["masks"] / f"seed{seed:03d}" / f"{id1}_video-masks_{FPS}FPS_{view}_take-1_{experiment}"))
    return experiment, process_view(paths, view, 0, FRAMES, FRAMES)


def scores_1s(model, takes):
    """[scenario x seed] table of 1 s Physics-IQ scores (0-100), official aggregation per seed."""
    out = OUT / model
    out.mkdir(parents=True, exist_ok=True)
    table = {}
    for seed in MODELS[model]["seeds"]:
        csv = out / f"metrics_seed{seed:03d}.csv"
        if not csv.exists():
            done = Parallel(n_jobs=6)(delayed(view_metrics)(model, seed, e, v, ids)
                                      for e, views in takes.items() for v, ids in views.items())
            rows = {}
            for experiment, result in done:
                rows.setdefault(experiment, {"scenario": experiment}).update(
                    {k: [float(x) for x in v] if isinstance(v, list) else v for k, v in result.items()})
            pd.DataFrame(list(rows.values())).to_csv(csv, index=False)
            print(model, "seed", seed, "done", flush=True)
        iq = IQTable.from_csv(str(csv))
        by_view = clip(iq.compute_scores_scenario_by_view())["final_arithmetic"].to_numpy().reshape(len(iq), len(VIEWS))
        experiments = iq.df["scenario"].str.removesuffix(".mp4")
        for i, e in enumerate(experiments):
            for j, v in enumerate(VIEWS):
                ids = takes[e + ".mp4"][v]
                table.setdefault(f"{ids[0]}_{v}_{e}", {})[seed] = 100 * by_view[i, j]
    frame = pd.DataFrame(table).T.sort_index()
    frame.to_csv(out / "scores_1s.csv")
    return frame


def interval(gain, experiments):
    groups = [np.where(experiments == e)[0] for e in np.unique(experiments)]
    rng = np.random.default_rng(0)
    boot = [np.concatenate([gain[groups[g]] for g in rng.integers(0, len(groups), len(groups))]).mean()
            for _ in range(N_BOOT)]
    return np.percentile(boot, [2.5, 97.5])


def compare(name, true, early, judge):
    """true, early, judge: aligned [scenario x seed] tables. Picks are the highest of each row."""
    t, e, j = true.to_numpy(), early.to_numpy(), judge.to_numpy()
    rows = np.arange(len(t))
    experiments = np.array([s.split("_", 2)[2] for s in true.index])
    pick_e, pick_j = e.argmax(1), np.argsort(-j, axis=1, kind="stable")[:, 0]
    random = t.mean(1)
    lines = [f"{name}: {len(t)} scenarios ({len(np.unique(experiments))} experiments) x {t.shape[1]} candidates",
             f"  {'pick':34} {'Physics-IQ (5 s)':>16}  {'gain over random (95% CI)':>28}"]
    for label, picked in (("Random", None), ("Our judge, 1 s (frozen)", pick_j),
                          ("Physics-IQ at 1 s (early oracle)", pick_e), ("Oracle, 5 s", t.argmax(1))):
        if picked is None:
            lines.append(f"  {label:34} {random.mean():16.2f}")
            continue
        gain = t[rows, picked] - random
        low, high = interval(gain, experiments)
        lines.append(f"  {label:34} {t[rows, picked].mean():16.2f}  {gain.mean():+8.2f} [{low:+6.2f}, {high:+6.2f}]")
    diff = t[rows, pick_e] - t[rows, pick_j]
    low, high = interval(diff, experiments)
    def rho(a, b):   # mean within-scenario Spearman (rows where both vary) with its 95% CI over experiments
        keep = [i for i in rows if np.ptp(a[i]) > 0 and np.ptp(b[i]) > 0]
        r = np.array([spearmanr(a[i], b[i])[0] for i in keep])
        low, high = interval(r, experiments[keep])
        return f"{r.mean():.3f} [{low:.3f}, {high:.3f}]"
    lines += [f"  early oracle minus our judge      {diff.mean():+.2f} [{low:+.2f}, {high:+.2f}], "
              f"better in {(diff > 0).sum()}, worse in {(diff < 0).sum()}, same score in {(diff == 0).sum()} scenarios",
              f"  same pick in {(pick_e == pick_j).mean():.0%} of scenarios",
              f"  within-scenario Spearman with the 5 s score: early oracle {rho(e, t)}, our judge {rho(j, t)}",
              f"  within-scenario Spearman of our judge with the 1 s score: {rho(j, e)}", ""]
    return lines


def main():
    takes = real_takes()
    lines = ["Physics-IQ on the first second (24 frames) as an early oracle, against the frozen judge.",
             "The early oracle scores each candidate's first second against the REAL first second, so it is not a",
             "usable judge. Every pick is graded by the official 5 s Physics-IQ score. 95% CI resampling experiments.", ""]
    for model in MODELS:
        early = scores_1s(model, takes)
        true = pd.read_csv(MODELS[model]["true"], index_col=0)
        judge = pd.read_csv(MODELS[model]["judge"], index_col=0)
        seeds = [str(k) for k in MODELS[model]["seeds"]]
        true, judge = true[seeds].astype(float), judge[seeds].astype(float)
        early.columns = early.columns.astype(str)
        both = true.dropna().index.intersection(judge.dropna().index).intersection(early[seeds].dropna().index)
        if model == "magi_24B":
            lines += compare("MAGI-1 24B, all cameras", true.loc[both], early.loc[both, seeds], judge.loc[both])
        else:
            center = both[both.str.contains("perspective-center")]
            lines += compare("MAGI-1 4.5B, center camera (the paper's main test)", true.loc[center],
                             early.loc[center, seeds], judge.loc[center])
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
