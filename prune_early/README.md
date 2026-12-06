# prune-early

**Generate several videos, stop each after its first second, and finish only the best one.**

`prune-early` is a small, training-free judge for best-of-N video generation. Give it the candidates you made for one prompt. It reads only their first second, scores how much of each frame moves and how well that motion agrees with the other candidates, and tells you which ones to finish. With MAGI-1, picking 1 of 8 this way scored +2.48 Physics-IQ points above a random pick on a typical set of seeds (+4.46 on the paper's seeds 0 to 7) and cost 48% less GPU time than finishing all 8.

<p align="center"><img src="https://raw.githubusercontent.com/sohamkumar1703/prune-early/main/figures/overview.png" width="100%" alt="Method overview"></p>

## Install

```bash
pip install prune-early
```

It needs Python 3.9 or newer and runs on a CPU. Its only dependencies are NumPy and OpenCV.

To get exactly the scores from the paper, install the OpenCV version we used. Newer versions decode videos very slightly differently, which moved scores by up to about 0.1 in our check (the pick stayed the same).

```bash
pip install "prune-early[exact]"
```

## Use it from the command line

Point it at a folder with the candidates of **one** prompt.

```bash
prune-early candidates/
```

```
Candidates in candidates
rank  video                score  decision
   1  candidate_003.mp4    +1.44  finish
   2  candidate_005.mp4    +1.23  stop
   3  candidate_006.mp4    +1.04  stop
   4  candidate_001.mp4    +0.84  stop
   5  candidate_002.mp4    -0.21  stop
   6  candidate_004.mp4    -0.48  stop
   7  candidate_000.mp4    -1.57  stop
   8  candidate_007.mp4   -13.44  stop

Finish 1 of 8: candidates/candidate_003.mp4
```

These are 8 real MAGI-1 4.5B candidates of one Physics-IQ scenario. Candidate 7 barely moves, so it scores lowest.

More ways to call it.

```bash
prune-early seed0.mp4 seed1.mp4 seed2.mp4 seed3.mp4 --keep 2   # list the videos, finish 2
prune-early "runs/*.mp4" --json                                   # JSON for scripts
prune-early candidates/ --quiet                                   # only the paths to finish
python -m prune_early candidates/                                 # same as prune-early
```

## Use it from Python

```python
import prune_early

choice = prune_early.judge("candidates/", keep=1)   # a folder, a pattern or a list of paths
print(choice)            # the table above

choice.best              # Path of the best candidate
choice.finish            # paths to finish, best first
choice.stop              # paths to stop
choice.scores            # one score per candidate, in the order given, higher is better
choice.to_dict()         # everything, ready for json.dump
```

Shortcuts, if you only need one thing.

```python
prune_early.score(["seed0.mp4", "seed1.mp4", "seed2.mp4"])    # one float per video, higher is better
prune_early.keep(["seed0.mp4", "seed1.mp4", "seed2.mp4"], 1)  # indices to finish, best first
```

Bad input raises `prune_early.PruneEarlyError` with a message that says what to fix, for example a missing file, a video OpenCV cannot read, or fewer than two candidates.

## Things to know

- **Judge all candidates of a prompt together.** Each candidate is scored against the others, so the scores of one prompt cannot be compared with those of another.
- **Whole videos or just the first second both work.** Only the first second is read. To save GPU time, stop your generator after one second, judge, then continue only the kept candidates.
- **Score the frames as they will appear in the final video.** Encode the first second once, with the same codec and quality as your full videos. Re-compressing a clip changes the motion masks a little and can change the pick.
- **More candidates help.** The gain grows from 2 to 8 candidates.
- **It rewards agreement.** If most candidates make the same mistake, the judge keeps the mistake.

## How it works

For each candidate the judge makes Physics-IQ-style motion masks of the first second (grayscale, blur, running background, threshold) and pools them to an 18×32 grid. It then computes three signals, how much of the frame moves, how much the moving area overlaps the other candidates' (consensus overlap), and how well the motion map correlates with theirs (consensus correlation). Each signal is rescaled within the prompt and the three are added. The judge was chosen on the released MAGI-1 24B videos and then frozen, so its settings never saw a test video. They ship with the package in `frozen_judge.json`.

## Prune a real MAGI-1 run

The [GitHub repository](https://github.com/sohamkumar1703/prune-early) has `scripts/prune_magi.sh`, which runs N MAGI-1 seeds to their first second, judges them with this package, and resumes only the kept ones from where they paused.

## Citation

```bibtex
@misc{pruneearly2026,
  title  = {Prune Early: Judging Physics from the First Second of Autoregressive Video Generation},
  author = {Kumar, Soham and Sathyanarayanan, Shreenidhi and Mukherjee, Aniruddha},
  year   = {2026},
  url    = {https://github.com/sohamkumar1703/prune-early}
}
```

MIT license. Paper, code and results are on [GitHub](https://github.com/sohamkumar1703/prune-early).
