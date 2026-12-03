"""Make the MAGI-1 inputs for every Physics-IQ Verified scenario: a prefix video and a prompt.
Needs the Physics-IQ Verified data (paper/notebooks/01_score_videos.ipynb downloads it).

    python generation/make_inputs.py                # writes data/inputs/prefix/*.mp4 and data/inputs/prompts.csv

The prefix is the last 24 frames (1 s at 24 fps) before the switch point, at 1280 x 720. MAGI-1 works in chunks
of 24 video frames, so a 24-frame prefix fills exactly one chunk and every generated chunk is exactly one second.
The prompt is the benchmark's own description of the scenario.
"""
import subprocess
from pathlib import Path

import imageio_ffmpeg
import pandas as pd

P = Path(__file__).resolve().parents[1]
CONDITIONING = P / "data/physics-IQ-benchmark-verified/split-videos/conditioning/30FPS"
DESCRIPTIONS = P.parent / "external/physics-IQ-benchmark/descriptions/best_practice/descriptions_base.csv"
OUT = P / "data/inputs"
PREFIX_FRAMES, FPS, W, H = 24, 24, 1280, 720

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
(OUT / "prefix").mkdir(parents=True, exist_ok=True)

descriptions = pd.read_csv(DESCRIPTIONS)
descriptions = descriptions[descriptions["scenario"].str.contains("_take-1_")]   # one row per scenario
rows = []
for _, row in descriptions.iterrows():
    scenario = row["generated_video_name"].removesuffix(".mp4")     # e.g. 0001_perspective-left_trimmed-...
    source = next(CONDITIONING.glob(f"{scenario[:4]}_*.mp4"))
    prefix = OUT / "prefix" / f"{scenario}.mp4"
    if not prefix.exists():
        # 3 s at 24 fps = 72 frames; keep frames 48..71 and re-time them to 24 fps
        subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-i", str(source),
                        "-vf", f"fps={FPS},scale={W}:{H},select='gte(n\\,{3 * FPS - PREFIX_FRAMES})',setpts=N/{FPS}/TB",
                        "-r", str(FPS), "-frames:v", str(PREFIX_FRAMES), "-c:v", "libx264", "-crf", "12",
                        "-pix_fmt", "yuv420p", "-an", str(prefix)], check=True)
    rows.append({"scenario_id": scenario, "prefix": f"prefix/{scenario}.mp4", "prompt": row["description"]})

pd.DataFrame(rows).to_csv(OUT / "prompts.csv", index=False)
print(len(rows), "scenarios written to", OUT)
