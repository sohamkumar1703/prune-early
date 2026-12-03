"""Frames for the poster's example slide, center camera, MAGI-1 4.5B, seeds 0-7. The action happens early, so the
frames are the last second of the 3 s input and the first 1.5 s of the output, real and generated.
0155 rolling reflection (optics). Our 1 s judge picks seed 2 (63.6), GeoPhys++ on the full 5 s picks seed 4 (50.1).
0134 paper falls into water (fluids). Our judge picks seed 6 (57.5), GeoPhys++ on 5 s picks seed 3 (45.5).
0059 duck falls into a box (solids), a failure kept for the final report's appendix. Our judge picks seed 3 (5.0),
the best candidate is seed 2 (31.1).
Picks and scores from outputs/magi_4.5B/distill_4.5B_main (judge_scores.csv, geophys_members.npy, per_video_scores.csv).

    python poster/make_example_images.py
"""
import glob
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "poster" / "mm"
T_IN = (2.0, 2.5, 3.0)                  # seconds into the 3 s input
T_OUT = (0.25, 0.5, 0.75, 1.0, 1.5)     # seconds into the generated (and real) continuation


def frame(path, t, crop):
    """Frame at time t seconds, cropped to (x0, y0, size) in fractions of the frame (16:9 kept)."""
    cap = cv2.VideoCapture(str(path))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(n - 1, max(0, int(round(t * fps)) - 1)))
    ok, f = cap.read()
    assert ok, path
    h, w = f.shape[:2]
    x0, y0, k = crop
    f = f[int(y0 * h):int((y0 + k) * h), int(x0 * w):int((x0 + k) * w)]
    return cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA)


real = ROOT / "data/physics-IQ-benchmark-verified/split-videos"
# scenario: (crop around the action, {row name: seed})
EXAMPLES = {"0155": ((0.18, 0.3, 0.66), {"judge": 2, "geophys": 4}),
            "0134": ((0.14, 0.14, 0.74), {"judge": 6, "geophys": 3}),
            "0059": ((0.2, 0.02, 0.6), {"judge": 3, "best": 2})}
for sid, (crop, picks) in EXAMPLES.items():
    cond = glob.glob(str(real / f"conditioning/30FPS/{sid}_*perspective-center_take-1*"))[0]
    test = glob.glob(str(real / f"testing/24FPS/{sid}_*perspective-center_take-1*"))[0]
    cand = lambda s: glob.glob(str(ROOT / f"data/videos/distill_4.5B/*/120f/{sid}_perspective-center*/candidate_{s:03d}.mp4"))[0]
    for k, t in enumerate(T_IN):
        cv2.imwrite(str(OUT / f"ex{sid}_input_{k}.png"), frame(cond, t, crop))
    for name, path in [("real", test)] + [(name, cand(seed)) for name, seed in picks.items()]:
        for k, t in enumerate(T_OUT):
            cv2.imwrite(str(OUT / f"ex{sid}_{name}_{k}.png"), frame(path, t, crop))
print("wrote", OUT)
