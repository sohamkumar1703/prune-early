"""Make one folder holding all 16 seeds of MAGI-1 4.5B, as links (no copies), for Table 3.

Seeds 0-7 are the main run (data/videos/distill_4.5B), seeds 8-15 the extra run (data/videos/distill_4.5B_more).

    python analysis/make_16seed_folder.py

Writes data/videos/distill_4.5B_16seeds/
"""
import os
import sys
from pathlib import Path

VIDEOS = Path(__file__).resolve().parent.parent / "data/videos"
DEST = Path(sys.argv[1]) if len(sys.argv) > 1 else VIDEOS / "distill_4.5B_16seeds"

count = 0
for source, prefix in (("distill_4.5B", "main_"), ("distill_4.5B_more", "more_")):
    for video in sorted((VIDEOS / source).glob("gpu*/120f/*/candidate_*.mp4")):
        gpu, _, scenario, name = video.relative_to(VIDEOS / source).parts
        link = DEST / f"{prefix}{gpu}" / "120f" / scenario / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(os.path.relpath(video, link.parent))
        count += 1
print(count, "videos linked in", DEST)
