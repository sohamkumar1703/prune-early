"""The friendly front door to the frozen judge: input checks, clear errors and a readable result.

Nothing here changes what the judge decides. Every score comes from frozen_judge.score_from_grids,
and the ranking is the same stable sort as frozen_judge.keep.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence, Union

import cv2
import numpy as np

from prune_early import frozen_judge

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
PathLike = Union[str, os.PathLike]


class PruneEarlyError(ValueError):
    """A problem with the input, explained in plain words."""


class VideoError(PruneEarlyError):
    """A video that is missing, unreadable or too short."""


def _natural_key(path: Path):
    """Sort seed2 before seed10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(path))]


def find_videos(videos: Union[PathLike, Iterable[PathLike]]) -> List[Path]:
    """Turn a folder, a glob pattern or a list of paths into a list of video files.

    A folder gives every video file directly inside it, sorted naturally (seed2 before seed10).
    A pattern such as "runs/*.mp4" is expanded. A list keeps its order.
    """
    items = [videos] if isinstance(videos, (str, os.PathLike)) else list(videos)
    found: List[Path] = []
    for item in items:
        path = Path(item).expanduser()
        if path.is_dir():
            inside = sorted((p for p in path.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS), key=_natural_key)
            if not inside:
                raise VideoError(f"no video files in the folder {path} (looked for {', '.join(VIDEO_EXTENSIONS)})")
            found.extend(inside)
        elif path.exists():
            found.append(path)
        elif any(c in str(item) for c in "*?["):
            matches = sorted((Path(p) for p in glob.glob(str(path))), key=_natural_key)
            if not matches:
                raise VideoError(f"no files match {item}")
            found.extend(matches)
        else:
            raise VideoError(f"video not found: {item}")
    return found


def _check_readable(path: Path) -> None:
    video = cv2.VideoCapture(str(path))
    ok_first, _ = video.read()
    ok_second, _ = video.read()
    video.release()
    if not ok_first:
        raise VideoError(f"OpenCV cannot read {path}. If it plays elsewhere, re-encode it to H.264, for example "
                         f"ffmpeg -i {path.name} -c:v libx264 fixed.mp4")
    if not ok_second:
        raise VideoError(f"{path} has only one frame, and the judge needs motion, so at least two frames")


def _prepare(videos, keep=None) -> List[Path]:
    paths = find_videos(videos)
    if len(paths) < 2:
        raise PruneEarlyError("give at least two candidates of the same prompt, because the judge compares them "
                              f"with each other (got {len(paths)})")
    if keep is not None:
        if isinstance(keep, bool) or not isinstance(keep, (int, np.integer)):
            raise PruneEarlyError(f"keep must be a whole number, got {keep!r}")
        if not 1 <= keep <= len(paths):
            raise PruneEarlyError(f"keep must be between 1 and the number of candidates ({len(paths)}), got {keep}")
    for path in paths:
        _check_readable(path)
    return paths


@dataclass
class Choice:
    """What the judge decided for one prompt.

    videos   the candidates, in the order given
    scores   one score per candidate, higher is better (a sum of three within-prompt z-scores)
    ranking  indices of all candidates, best first
    keep     how many to finish
    """
    videos: List[Path]
    scores: List[float]
    ranking: List[int]
    keep: int = 1
    signals: dict = field(default_factory=dict, repr=False)

    @property
    def kept(self) -> List[int]:
        """Indices of the candidates to finish, best first."""
        return self.ranking[:self.keep]

    @property
    def finish(self) -> List[Path]:
        """The videos to finish, best first."""
        return [self.videos[i] for i in self.kept]

    @property
    def stop(self) -> List[Path]:
        """The videos to stop, in the order given."""
        kept = set(self.kept)
        return [v for i, v in enumerate(self.videos) if i not in kept]

    @property
    def best(self) -> Path:
        """The single best candidate."""
        return self.videos[self.ranking[0]]

    def to_dict(self) -> dict:
        return {"keep": self.keep,
                "finish": [str(v) for v in self.finish],
                "stop": [str(v) for v in self.stop],
                "candidates": [{"video": str(self.videos[i]), "rank": r + 1, "score": round(self.scores[i], 4),
                                "decision": "finish" if r < self.keep else "stop",
                                "signals": {k: float(v[i]) for k, v in self.signals.items()}}
                               for r, i in enumerate(self.ranking)]}

    def __str__(self) -> str:
        parents = {v.parent for v in self.videos}
        names = [v.name if len(parents) == 1 else str(v) for v in self.videos]
        width = max(len(n) for n in names + ["video"])
        lines = [f"Candidates in {next(iter(parents))}"] if len(parents) == 1 else []
        lines.append(f"{'rank':>4}  {'video':<{width}}  {'score':>7}  decision")
        for r, i in enumerate(self.ranking):
            lines.append(f"{r + 1:>4}  {names[i]:<{width}}  {self.scores[i]:+7.2f}  "
                         f"{'finish' if r < self.keep else 'stop'}")
        return "\n".join(lines)


def judge(videos, keep: int = 1) -> Choice:
    """Judge the candidates of ONE prompt from their first second and decide which to finish.

    videos  a folder, a glob pattern such as "runs/*.mp4", or a list of video paths. They can be whole
            videos or just their first second, only the first second is read.
    keep    how many candidates to finish (default 1)

        >>> choice = prune_early.judge("candidates/", keep=1)
        >>> print(choice)          # a table of ranks, scores and decisions
        >>> choice.best            # path of the best candidate
    """
    paths = _prepare(videos, keep)
    grids = [frozen_judge.first_second_grids(p) for p in paths]
    scores = np.asarray(frozen_judge.score_from_grids(grids), dtype=float)
    ranking = [int(i) for i in np.argsort(-scores, kind="stable")]
    return Choice(videos=paths, scores=[float(s) for s in scores], ranking=ranking, keep=int(keep),
                  signals=frozen_judge.signals_from_grids(grids))


def score(videos) -> List[float]:
    """One score per candidate of a single prompt, in the order given. Higher is better."""
    return judge(videos).scores


def keep(videos, k: int = 1) -> List[int]:
    """Indices of the k candidates to finish, best first."""
    return judge(videos, keep=k).kept
