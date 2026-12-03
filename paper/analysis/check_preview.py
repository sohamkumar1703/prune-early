"""Check that MAGI-1's early guesses of the first second were recorded faithfully (Table 5), before they are analysed.

Each guess is compared with the first 24 frames of the main-run video of the same seed. Every guess must have
24 frames and get closer to the final first second as the noise level t rises (0.02, then 0.10, then 0.30).
Prints PASS or FAIL.

    python analysis/check_preview.py data/early_guesses/preview_4.5B
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
MAIN = P / "data/videos/distill_4.5B"


def frames(path, n=24):
    capture, out = cv2.VideoCapture(str(path)), []
    while len(out) < n:
        ok, frame = capture.read()
        if not ok:
            break
        out.append(frame.astype(np.float32))
    return np.stack(out)


previews = Path(sys.argv[1])
ok = True
for final in sorted(previews.glob("gpu*/*/candidate_*_t0.30.mp4")):
    scenario, seed = final.parent.name, final.name.split("_")[1]
    main = next(MAIN.glob(f"gpu*/120f/{scenario}/candidate_{seed}.mp4"), None)
    if main is None:
        print(scenario, seed, "no main-run video to compare with"); continue
    reference = frames(main)
    line, diffs = [], []
    for level in ("0.02", "0.10", "0.30", "1.00"):
        path = final.with_name(f"candidate_{seed}_t{level}.mp4")
        if not path.exists():
            continue
        f = frames(path)
        diff = np.abs(f - reference[:len(f)]).mean()
        line.append(f"t={level}: {len(f)} frames, diff {diff:6.2f}")
        ok &= len(f) == 24
        if level == "1.00":
            ok &= diff < 1.0
        else:
            diffs.append(diff)
    ok &= len(diffs) == 3 and diffs[0] > diffs[1] > diffs[2]
    print(scenario[:4], "seed", seed, " | ".join(line))
timing = pd.concat([pd.read_csv(f) for f in previews.glob("gpu*/preview_timing.csv")])
print(timing.groupby("t").seconds_ready.describe()[["count", "mean", "min", "max"]].round(1))
print("PASS" if ok else "FAIL: a preview is short, does not get closer to the main run, or t=1.00 does not match")
