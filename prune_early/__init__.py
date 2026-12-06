"""Prune Early: decide which video-generation candidates to finish, from their first second.

Generate several candidates for the same prompt, stop each after its first second, and keep the ones
whose motion agrees most with the others. Only the kept candidates are finished.

    import prune_early

    choice = prune_early.judge("candidates/", keep=1)   # a folder, a pattern or a list of videos
    print(choice)                                       # ranks, scores and finish / stop for each
    choice.best                                         # the candidate to finish

The videos can be the first second alone or whole videos (only the first second is read).
Judge all candidates of a prompt together, because each one is compared with the others.

The judge is frozen. Its settings are in frozen_judge.json and were not changed after testing began.
"""
from prune_early._api import Choice, PruneEarlyError, VideoError, find_videos, judge, keep, score
from prune_early.early_signals import motion_grid
from prune_early.frozen_judge import first_second_grids, score_from_grids, signals_from_grids

__version__ = "1.0.1"
__all__ = ["judge", "score", "keep", "Choice", "PruneEarlyError", "VideoError", "find_videos",
           "score_from_grids", "signals_from_grids", "first_second_grids", "motion_grid", "__version__"]
