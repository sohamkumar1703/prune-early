"""
Early-judge signals computed from the first seconds of each candidate, for step 3.

Two families:
  per-patch signals   from GeoPhys's released per-patch steps: for every 16x16 patch, how its
                      features move frame to frame (speed, turning, acceleration, ...), then
                      summarised over the patches (mean, top 25 %, a middle band, ...)
  pixel motion        from Physics-IQ-style motion masks (blur, running average, threshold):
                      how much moves, where, whether it agrees with where the OTHER attempts move
                      (consensus), and whether it continues where things moved in the real past

Every signal is returned as a 198 x 16 table, rescaled within each scenario (median 0, typical
spread 1) so signals can be compared and added. Direction is not fixed here: a tuning step decides
whether low or high is good.
"""
from pathlib import Path

import cv2
import numpy as np


# ------------------------------------------------------------- per-patch --
def per_patch_signals(seconds, stores, scenarios):
    """All GeoPhys per-patch signals over the first `seconds` (12 frames per second).

    Careful: GeoPhys's released "spd" steps are divided by each patch's mean speed over the WHOLE
    video, which is information from the future for an early judge. So we never read them: our
    "spd" is rebuilt from the raw steps, divided by the mean speed over the first `seconds` only."""
    from geophys import members as geophys_members
    from geophys.signals import token_signals, token_reduce
    from geophys.ensemble import z_mad
    frames = int(round(12 * seconds))
    index = {s: i for i, s in enumerate(scenarios)}
    pool = {}
    for backbone in ("dinov2", "dinov3", "cornet", "vonenet"):
        for prep in ("direct", "hf"):
            for variant in ("raw", "l2", "spd"):
                tables = {}
                for half in ("v2v", "v2v16"):
                    store = geophys_members.open_store(half, backbone, prep, stores)
                    steps = store.tokens("raw" if variant == "spd" else variant)
                    if steps is None:                      # not downloaded for this store
                        break
                    sq = np.array(steps[0][:, 0, :, :frames - 1], np.float32)
                    dot = np.array(steps[1][:, 0, :, :frames - 2], np.float32)
                    sq[sq == 0] = np.nan
                    dot[np.isnan(sq[..., :-1])] = np.nan
                    if variant == "spd":                   # divide by each patch's speed so far, not the whole video's
                        speed = np.nanmean(np.sqrt(np.clip(sq, 0, None)), axis=-1, keepdims=True) + 1e-8
                        sq, dot = sq / speed ** 2, dot / speed ** 2
                    for signal, per_patch in token_signals(sq, dot).items():
                        for summary, values in token_reduce(per_patch).items():
                            table = tables.setdefault(f"{backbone} {prep} patch-{variant} {signal} {summary}",
                                                      np.full((len(scenarios), 16), np.nan))
                            for entry in store.meta["index"]:
                                table[index[entry["scen"]], entry["cand"]] = values[entry["vi"]]
                for name, table in tables.items():
                    if np.isfinite(table).mean() > 0.9:
                        pool[name] = np.nan_to_num(z_mad(table))
    return pool


# ---------------------------------------------------------- pixel motion --
WIDTH, HEIGHT, GRID_H, GRID_W = 480, 270, 18, 32
_KERNEL = np.ones((5, 5), np.uint8)


def motion_grid(path, max_frames=None):
    """Physics-IQ's motion mask recipe at 480x270, pooled to an 18 x 32 grid of
    'fraction of pixels moving', one grid per frame."""
    video = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        small = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        frames.append(cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0))
        if max_frames and len(frames) >= max_frames:
            break
    video.release()
    background = frames[0].astype("float")
    grids = [np.zeros((GRID_H, GRID_W), np.float32)]
    for gray in frames[1:]:
        cv2.accumulateWeighted(gray, background, 0.3)
        mask = cv2.threshold(cv2.absdiff(gray, cv2.convertScaleAbs(background)), 10, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL), cv2.MORPH_CLOSE, _KERNEL)
        grids.append(cv2.resize((mask > 0).astype(np.float32), (GRID_W, GRID_H), interpolation=cv2.INTER_AREA))
    return np.stack(grids)


def all_motion_grids(scenarios, candidates_folder, conditioning_folder, cache_file, n_jobs=8):
    """Motion grids of the first 2.5 s of every attempt and the last 3 s of every real past.
    Cached to one file (about 4 MB); the first run takes about 15 minutes."""
    cache_file = Path(cache_file)
    if cache_file.exists():
        saved = np.load(cache_file)
        return saved["attempts"], saved["past"]
    from joblib import Parallel, delayed
    conditioning_folder, candidates_folder = Path(conditioning_folder), Path(candidates_folder)
    past_paths = [next(conditioning_folder.glob(f"{s.split('_')[0]}_*take-1*.mp4")) for s in scenarios]
    past = Parallel(n_jobs=n_jobs)(delayed(motion_grid)(p) for p in past_paths)
    past = np.stack([g[-90:] if len(g) >= 90 else np.pad(g, ((90 - len(g), 0), (0, 0), (0, 0))) for g in past])
    attempt_paths = [candidates_folder / s / f"candidate_{c:03d}.mp4" for s in scenarios for c in range(16)]
    attempts = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(motion_grid)(p, 60) for p in attempt_paths)
    attempts = np.stack(attempts).reshape(len(scenarios), 16, 60, GRID_H, GRID_W)
    attempts = (attempts * 255).round().astype(np.uint8)
    past = (past * 255).round().astype(np.uint8)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_file, attempts=attempts, past=past)
    return attempts, past


def _corr(x, y):
    x = x - x.mean(); y = y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else 0.0


def pixel_motion_signals(attempts, past, seconds):
    """13 signals from the motion grids over the first `seconds` (24 frames per second)."""
    from geophys.ensemble import z_mad
    A = attempts[:, :, 1:int(round(24 * seconds))].astype(np.float32) / 255      # skip frame 0 (always empty)
    R = past[:, -30:].astype(np.float32) / 255                                   # last second of the real past
    n, c = A.shape[:2]
    names = ["amount", "amount_first_half", "amount_second_half", "frozen_frames", "peak", "area",
             "overlap_with_past", "corr_with_past", "outside_past", "consensus_corr", "consensus_overlap"]
    out = {k: np.zeros((n, c)) for k in names}
    for i in range(n):
        past_map = R[i].sum(0); past_area = R[i].max(0) > 0.1
        past_near = cv2.dilate(past_area.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        maps = A[i].sum(1); areas = A[i].max(1) > 0.1
        for k in range(c):
            a = A[i, k]; per_frame = a.mean((1, 2)); half = len(a) // 2
            out["amount"][i, k] = a.mean()
            out["amount_first_half"][i, k] = a[:half].mean()
            out["amount_second_half"][i, k] = a[half:].mean()
            out["frozen_frames"][i, k] = (per_frame < 0.001).mean()
            out["peak"][i, k] = per_frame.max()
            out["area"][i, k] = areas[k].mean()
            union = (areas[k] | past_area).sum()
            out["overlap_with_past"][i, k] = (areas[k] & past_area).sum() / union if union else 0
            out["corr_with_past"][i, k] = _corr(maps[k], past_map)
            out["outside_past"][i, k] = (maps[k] * ~past_near).sum() / (maps[k].sum() + 1e-9) if past_area.any() else 0
            others = [o for o in range(c) if o != k]
            out["consensus_corr"][i, k] = np.mean([_corr(maps[k], maps[o]) for o in others])
            out["consensus_overlap"][i, k] = np.mean([(areas[k] & areas[o]).sum() / max((areas[k] | areas[o]).sum(), 1)
                                                      for o in others])
    return {f"pixel motion {k}": np.nan_to_num(z_mad(v)) for k, v in out.items()}
