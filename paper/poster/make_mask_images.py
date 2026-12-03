"""Images for poster slides 3 and 4: the motion-mask recipe run on one real MAGI-1 4.5B candidate
(ball in sand, center camera, seed 1). Same steps as prune_early/early_signals.py, motion_grid."""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "mm"
OUT.mkdir(exist_ok=True)
VIDEO = next((HERE.parent / "data/videos/distill_4.5B").glob("*/120f/0017_*/candidate_001.mp4"))
T = 4                                   # the frame shown step by step
K = np.ones((5, 5), np.uint8)
BLUE = np.array([0xC4, 0x72, 0x44], float)      # BGR of the poster blue

cap = cv2.VideoCapture(str(VIDEO))
color, gray = [], []
while len(color) < 24:
    ok, f = cap.read()
    small = cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA)
    color.append(small)
    gray.append(cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0))

bg = gray[0].astype(float)
grids = []
for t in range(1, 24):
    cv2.accumulateWeighted(gray[t], bg, 0.3)
    diff = cv2.absdiff(gray[t], cv2.convertScaleAbs(bg))
    raw = cv2.threshold(diff, 10, 255, cv2.THRESH_BINARY)[1]
    clean = cv2.morphologyEx(cv2.morphologyEx(raw, cv2.MORPH_OPEN, K), cv2.MORPH_CLOSE, K)
    grids.append(cv2.resize((clean > 0).astype(np.float32), (32, 18), interpolation=cv2.INTER_AREA))
    if t == T:
        cv2.imwrite(str(OUT / "blur.png"), gray[t])
        cv2.imwrite(str(OUT / "background.png"), cv2.convertScaleAbs(bg))
        cv2.imwrite(str(OUT / "diff.png"), np.clip(diff.astype(int) * 4, 0, 255).astype(np.uint8))
        cv2.imwrite(str(OUT / "threshold.png"), raw)
        cv2.imwrite(str(OUT / "clean.png"), clean)


def grid_image(values):
    """18 x 32 grid drawn at 960 x 540: white to poster blue, thin grey lines."""
    img = np.full((540, 960, 3), 255.0)
    for r in range(18):
        for c in range(32):
            v = float(values[r, c])
            img[r * 30:(r + 1) * 30, c * 30:(c + 1) * 30] = 255 + (BLUE - 255) * v
    img[::30, :] = img[:, ::30] = 200
    return img.astype(np.uint8)


cv2.imwrite(str(OUT / "pooled.png"), grid_image(grids[T - 1]))
cv2.imwrite(str(OUT / "area.png"), grid_image((np.stack(grids).max(0) > 0.1).astype(float)))
motion = np.stack(grids).sum(0)
cv2.imwrite(str(OUT / "motion.png"), grid_image(motion / motion.max()))   # shown relative to its largest cell
for t in (0, 2, 4):
    cv2.imwrite(str(OUT / f"frame{t}.png"), color[t])
print("pooled share at frame", T, "max", grids[T - 1].max().round(2), "area cells", int((np.stack(grids).max(0) > 0.1).sum()))
