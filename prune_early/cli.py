"""Command line entry point, installed as `prune-early`.

    prune-early seed0.mp4 seed1.mp4 seed2.mp4 seed3.mp4 --keep 1
    prune-early candidates/*.mp4 --keep 2 --json

Scores every candidate of one prompt from its first second and prints which ones to finish.
"""
import argparse
import json

import prune_early


def main():
    parser = argparse.ArgumentParser(prog="prune-early",
                                     description="Pick which candidates of one prompt to finish, from their first second.")
    parser.add_argument("videos", nargs="+", help="two or more candidate videos generated for the same prompt")
    parser.add_argument("--keep", type=int, default=1, help="how many candidates to finish (default 1)")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args()
    if len(args.videos) < 2:
        parser.error("give at least two candidates, the judge compares them with each other")

    scores = prune_early.score(args.videos)
    kept = [int(i) for i in prune_early.keep(args.videos, args.keep)]
    if args.json:
        print(json.dumps({"scores": {v: float(s) for v, s in zip(args.videos, scores)},
                          "keep": [args.videos[i] for i in kept]}, indent=2))
        return
    width = max(len(v) for v in args.videos)
    for i, (video, s) in enumerate(zip(args.videos, scores)):
        print(f"{video:<{width}}  {s:+7.2f}  {'finish' if i in kept else 'stop'}")


if __name__ == "__main__":
    main()
