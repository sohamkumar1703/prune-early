# Prune Early: Judging Physics from the First Second of Autoregressive Video Generation

<p align="center">
  <a href="paper/report/main.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper"></a>
  <a href="paper/poster/poster.pdf"><img src="https://img.shields.io/badge/Poster-PDF-orange" alt="Poster"></a>
  <a href="https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified"><img src="https://img.shields.io/badge/Benchmark-Physics--IQ%20Verified-yellow" alt="Physics-IQ Verified"></a>
  <a href="https://github.com/SandAI-org/MAGI-1"><img src="https://img.shields.io/badge/Generator-MAGI--1-blue" alt="MAGI-1"></a>
</p>

Soham Kumar, Shreenidhi Sathyanarayanan, Aniruddha Mukherjee. Carnegie Mellon University.

Generate several videos, stop each after its **first second**, and finish only the one whose motion agrees most with the others. With MAGI-1 this gives more realistic physics than a random pick, beats the best published verifier, and costs **48% less GPU time** than finishing every candidate.

## Latest News

- **Dec 2026.** Code, paper and poster released. `pip install prune-early` installs the judge, and `scripts/prune_magi.sh` runs the whole method with MAGI-1.

## 1. About

Making several videos and keeping the best one gives more realistic physics, but every extra video costs a full run. MAGI-1 generates a video one second at a time, so we ask whether a judge can tell from the first second which candidates to keep, and stop the rest early.

Our judge needs no training. It reads where things move in the first second of each candidate and keeps the one whose motion agrees most with the others. We chose it on the released MAGI-1 24B videos, froze it, and tested it on 2,112 MAGI-1 4.5B-distill videos we generated for [Physics-IQ Verified](https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified).

## 2. Method

<p align="center"><a href="figures/overview_paper.png"><img src="figures/overview_paper.png" width="100%" alt="Method overview"></a></p>

1. Start N runs of MAGI-1 from the same input video, each with its own seed.
2. When the first second is ready (24 frames, 45% of the GPU time of a run), turn each candidate into motion masks and pool them to an 18×32 grid.
3. Score each candidate by three signals, how much of the frame moves (**area**), how much its moving area overlaps the others' (**consensus overlap**), and how well its motion map correlates with the others' (**consensus correlation**). Each is scaled within the prompt and the three are added.
4. Finish the top K and stop the rest.

With 8 candidates and K = 1 this costs 8 × 0.45 + 0.55 = 4.15 full videos instead of 8. The judge itself takes about 1.4 s per prompt on a CPU.

## 3. Results

Test set, 66 scenarios × 8 candidates of MAGI-1 4.5B-distill, scored with the official Physics-IQ Verified scorer.

| Pick 1 of 8 candidates at 1 s (seeds 0 to 7) | Physics-IQ |
|---|---|
| Random | 44.51 |
| GeoPhys++ (best published verifier) | 45.29 |
| **Prune Early (ours)** | **48.97** (+4.46, 95% CI +2.49 to +6.61) |
| Oracle | 58.76 |

- On a typical set of 8 seeds (200 random sets drawn from 16) the gain is **+2.48** (+1.02 to +3.81). Seeds 0 to 7, above, are a favourable set.
- Stopping the other 7 after one second saves **48% of GPU time** (47.1% measured on four experiments). At that cost it beats finishing fewer videos and picking with the same judge by **+1.87** (+0.47 to +3.36).
- Its pick scores 2.96 above GeoPhys++ given the whole 5 s video (46.00), with a 95% interval of −0.26 to +6.29.
- The gain holds on all three camera views and is positive in every physics category, and it grows with the number of candidates.

<p align="center"><a href="figures/curve_paper.png"><img src="figures/curve_paper.png" width="70%" alt="Gain over random against GPU time, and when keeping more than one"></a></p>

Fixed seeds 0 to 7, center camera. A, each method returns one video. At 2.76 A100-hours, pruning to one beats best-of-M with the same judge by 1.87. B, the mean gain of all retained videos falls as more are kept.

<p align="center"><a href="figures/examples_paper.png"><img src="figures/examples_paper.png" width="100%" alt="Picks on three test scenarios"></a></p>

Each row shows the last input frame and three continuations 1.5 s later. Our judge ranked eight candidates after one second, and GeoPhys++ ranked the same eight after five seconds. Parentheses give the Physics-IQ Verified score of each full clip. The last row is a failure. Details are in the [paper](paper/report/main.pdf).

## 4. Quick start

### 4.1 Install the judge

The judge runs on any computer with Python 3.9 or newer (Linux, macOS or Windows) and needs only a CPU.

```bash
pip install prune-early
```

Add `[exact]` (`pip install "prune-early[exact]"`) to get exactly the paper's scores, with the OpenCV version we used.

### 4.2 Judge candidates you already have

Give it the candidates of **one** prompt, as a folder, a pattern or a list of videos. Whole videos or just their first second both work. It prints which ones to finish.

```bash
prune-early candidates/ --keep 1
```

The same from Python.

```python
import prune_early

choice = prune_early.judge("candidates/", keep=1)
print(choice)          # rank, score and finish or stop for each candidate
choice.best            # the candidate to finish
```

Run `prune-early --help` for more options, such as `--json` for scripts. The [package page](prune_early/README.md) has the full guide.

### 4.3 Generate with MAGI-1 and prune early

This part runs on Linux with an NVIDIA GPU with at least 40 GB of memory (we used A100 40 GB) and [conda](https://docs.conda.io/en/latest/miniconda.html). It needs the repository.

```bash
git clone https://github.com/sohamkumar1703/prune-early.git && cd prune-early
```

One-time setup. It makes a conda environment `magi`, clones MAGI-1 into `external/` and downloads about 36 GB of weights.

```bash
bash scripts/setup_magi.sh
```

Then give it a prompt and an input video for MAGI-1 to continue. It makes the first second of 8 seeds, judges them, and finishes the best one.

```bash
GPU=0 bash scripts/prune_magi.sh --prompt "A ball rolls off the table and falls to the floor." --prefix my_clip.mp4 --candidates 8 --keep 1 --out results
```

The finished video is in `results/final/`, the first seconds in `results/first_second/`, and the judge's scores and timings in `results/result.json`. Each candidate is paused after its first second, and the kept one continues from there (`scripts/magi_resume.py`), so 8 candidates with `--keep 1` cost about 4.15 full videos instead of 8.

## 5. Repository

```
prune_early/       the judge, the prune-early package on PyPI with its command
tests/             tests of the package on small synthetic videos
scripts/           setup_magi.sh, prune_magi.sh (the method with MAGI-1 on a CUDA GPU) and magi_resume.py
get_started/       notebooks 1 to 7, a guided tour from the benchmark to choosing and testing the judge
figures/           images for this page
paper/             what produced the paper's results
  report/          the paper (LaTeX source and PDF)
  generation/      GPU scripts that made our 2,112 videos and ran the GPU baselines
  analysis/        scoring and every table and figure of the paper
  data/, outputs/  our videos, their scores and every result file the paper quotes
  poster/          the poster (PDF)
```

`prune_early/frozen_judge.py` and `frozen_judge.json` are the frozen judge. They have not changed since the judge was chosen, before any test video existed. Because they are frozen, `frozen_judge.json` still calls notebook 5 by its earlier name, 03b.

## 6. Acknowledgements

We use, without changes, the [Physics-IQ scorer](https://github.com/google-deepmind/physics-IQ-benchmark), [MAGI-1](https://github.com/SandAI-org/MAGI-1), [GeoPhys](https://github.com/ChristianInterno/GeoPhys), V-JEPA 2, [VideoScore2](https://github.com/TIGER-AI-Lab/VideoScore2) and [TAPNet](https://github.com/google-deepmind/tapnet) (TRAJAN). Setup scripts clone them into `external/`. Our code is released under the MIT license (LICENSE). Physics-IQ videos, including the frames shown here, follow their own terms. This work was a course project for CMU 10-423/623/723 Generative AI. We used Claude to help write analysis code and draft text, and checked every script against a known answer.

## 7. Citation

```bibtex
@misc{pruneearly2026,
  title  = {Prune Early: Judging Physics from the First Second of Autoregressive Video Generation},
  author = {Kumar, Soham and Sathyanarayanan, Shreenidhi and Mukherjee, Aniruddha},
  year   = {2026}
}
```

## 8. Contact

Please open a GitHub issue for questions about the code or the results.
