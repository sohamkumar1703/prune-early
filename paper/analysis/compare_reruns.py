"""Does the same scenario and seed give the same video twice? Compares a rerun with the main run, frame by frame.

    python analysis/compare_reruns.py data/videos/rerun_check data/videos/distill_4.5B

Identical files mean generation is deterministic. Otherwise a PSNR above about 40 dB on every frame means only
floating-point noise, and anything lower means the seed does not reproduce the video.
"""
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np


def frames(path):
    video, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = video.read()
        if not ok:
            return np.stack(out).astype(np.float32)
        out.append(frame)


rerun_folder, main_folder = Path(sys.argv[1]), Path(sys.argv[2])
for rerun in sorted(rerun_folder.glob("**/120f/*/candidate_*.mp4")):
    main = next(main_folder.glob(f"gpu*/120f/{rerun.parent.name}/{rerun.name}"))
    same_file = hashlib.sha256(rerun.read_bytes()).digest() == hashlib.sha256(main.read_bytes()).digest()
    a, b = frames(rerun), frames(main)
    if a.shape != b.shape:
        print(f"{rerun.parent.name[:30]} {rerun.stem}: different shapes {a.shape} vs {b.shape}")
        continue
    mse = ((a - b) ** 2).mean(axis=(1, 2, 3))
    psnr = np.where(mse == 0, np.inf, 10 * np.log10(255 ** 2 / np.maximum(mse, 1e-12)))
    print(f"{rerun.parent.name[:30]} {rerun.stem}: identical file {same_file}, max pixel difference "
          f"{np.abs(a - b).max():.0f}, lowest PSNR {psnr.min():.1f} dB (first second {psnr[:24].min():.1f} dB)")
