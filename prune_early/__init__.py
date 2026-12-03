"""Prune Early: decide which video-generation candidates to finish, from their first second.

Generate several candidates for the same prompt, stop each after its first second, and keep the ones
whose motion agrees most with the others. Only the kept candidates are finished.

    import prune_early

    paths = ["seed0.mp4", "seed1.mp4", "seed2.mp4", "seed3.mp4"]   # candidates of ONE prompt
    scores = prune_early.score(paths)        # one score per candidate, higher is better
    best = prune_early.keep(paths, k=1)      # indices of the candidates to finish, best first

The videos can be the first second alone or whole videos (only the first second is read).
Score all candidates of a prompt together, because each one is compared with the others.

The judge is frozen. Its settings are in frozen_judge.json and were not changed after testing began.
"""
from prune_early.early_signals import motion_grid
from prune_early.frozen_judge import first_second_grids, keep, score, score_from_grids, signals_from_grids

__version__ = "1.0.0"
__all__ = ["score", "keep", "score_from_grids", "signals_from_grids", "first_second_grids", "motion_grid"]
