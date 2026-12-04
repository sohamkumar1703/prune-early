"""Command line entry point, installed as `prune-early` (also `python -m prune_early`).

    prune-early candidates/                    # every video in a folder
    prune-early seed0.mp4 seed1.mp4 seed2.mp4 --keep 2
    prune-early "runs/*.mp4" --json            # machine-readable output

Scores every candidate of one prompt from its first second and prints which ones to finish.
"""
import argparse
import json
import sys

import prune_early

EXAMPLES = """examples:
  prune-early candidates/                     judge every video in a folder, finish 1
  prune-early seed0.mp4 seed1.mp4 seed2.mp4 --keep 2
  prune-early "runs/*.mp4" --json             print JSON for scripts

Give the candidates of ONE prompt. Whole videos or just their first second both work.
"""


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="prune-early", epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Pick which candidates of one prompt to finish, from their first second.")
    parser.add_argument("videos", nargs="+", help="candidate videos, a folder of them, or a pattern like 'runs/*.mp4'")
    parser.add_argument("-k", "--keep", type=int, default=1, help="how many candidates to finish (default 1)")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument("-q", "--quiet", action="store_true", help="print only the videos to finish, one per line")
    parser.add_argument("-V", "--version", action="version", version=f"prune-early {prune_early.__version__}")
    args = parser.parse_args(argv)

    try:
        choice = prune_early.judge(args.videos, keep=args.keep)
    except prune_early.PruneEarlyError as error:
        print(f"prune-early: error: {error}", file=sys.stderr)
        sys.exit(2)

    if args.json:
        print(json.dumps(choice.to_dict(), indent=2))
    elif args.quiet:
        print("\n".join(str(v) for v in choice.finish))
    else:
        print(choice)
        print(f"\nFinish {choice.keep} of {len(choice.videos)}: " + ", ".join(str(v) for v in choice.finish))


if __name__ == "__main__":
    main()
