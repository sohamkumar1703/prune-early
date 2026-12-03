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

- **Dec 2026.** Code, paper and poster released. `prune_early` installs with pip, and `scripts/prune_magi.sh` runs the whole method with MAGI-1.

## 1. About

Making several videos and keeping the best one gives more realistic physics, but every extra video costs a full run. MAGI-1 generates a video one second at a time, so we ask whether a judge can tell from the first second which candidates to keep, and stop the rest early.

Our judge needs no training. It reads where things move in the first second of each candidate and keeps the one whose motion agrees most with the others. We chose it on the released MAGI-1 24B videos, froze it, and tested it on 2,112 MAGI-1 4.5B-distill videos we generated for [Physics-IQ Verified](https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified).

## 2. Method

<p align="center"><a href="figures/overview.png"><img src="figures/overview.png" width="100%" alt="Method overview"></a></p>

1. Start N runs of MAGI-1 from the same input video, each with its own seed.
2. When the first second is ready (24 frames, 45% of the GPU time of a run), turn each candidate into motion masks and pool them to an 18×32 grid.
3. Score each candidate by three signals, how much of the frame moves (**area**), how much its moving area overlaps the others' (**consensus overlap**), and how well its motion map correlates with the others' (**consensus correlation**). Each is scaled within the prompt and the three are added.
4. Finish the top K and stop the rest.

With 8 candidates and K = 1 this costs 8 × 0.45 + 0.55 = 4.15 full videos instead of 8. The judge itself takes about 1.4 s per prompt on a CPU.

## 3. Results

Test set, 66 scenarios × 8 candidates of MAGI-1 4.5B-distill, scored with the official Physics-IQ Verified scorer.

| Pick 1 of 8 candidates at 1 s | Physics-IQ |
|---|---|
| Random | 44.51 |
| GeoPhys++ (best published verifier) | 45.29 |
| **Prune Early (ours)** | **48.97** (+4.46, 95% CI +2.49 to +6.61) |
| Oracle | 58.76 |

- Stopping the other 7 after one second saves **48% of GPU time** and still beats GeoPhys++ given the whole 5 s video (46.00).
- The gain holds on all three camera views and in every physics category, and grows with the number of candidates.

<p align="center"><a href="figures/curve.png"><img src="figures/curve.png" width="55%" alt="Quality against GPU time"></a></p>

<p align="center"><a href="figures/examples.png"><img src="figures/examples.png" width="100%" alt="Picks on three test scenarios"></a></p>

Picks on three test scenarios, with the Physics-IQ score of each pick. The last row is a failure. Details are in the [paper](paper/report/main.pdf).

## 4. Quick start

Everything runs on Linux. The judge itself needs only a CPU. Generating videos with MAGI-1 needs an NVIDIA GPU with at least 40 GB of memory (we used A100 40 GB) and [conda](https://docs.conda.io/en/latest/miniconda.html).

### 4.1 Install the judge

```bash
git clone https://github.com/sohamkumar1703/prune-early.git
```

```bash
cd prune-early
```

```bash
pip install -e .
```

### 4.2 Judge candidates you already have

Give it the candidates of **one** prompt, as whole videos or just their first second. It prints which ones to finish.

```bash
prune-early seed0.mp4 seed1.mp4 seed2.mp4 seed3.mp4 --keep 1
```

The same from Python.

```python
import prune_early

paths = ["seed0.mp4", "seed1.mp4", "seed2.mp4", "seed3.mp4"]
scores = prune_early.score(paths)       # one score per candidate, higher is better
keep = prune_early.keep(paths, k=1)     # indices of the candidates to finish
```

### 4.3 Generate with MAGI-1 and prune early

One-time setup. It makes a conda environment `magi`, clones MAGI-1 into `external/` and downloads about 36 GB of weights.

```bash
bash scripts/setup_magi.sh
```

Then give it a prompt and an input video for MAGI-1 to continue. It makes the first second of 8 seeds, judges them, and finishes the best one.

```bash
GPU=0 bash scripts/prune_magi.sh --prompt "A ball rolls off the table and falls to the floor." --prefix my_clip.mp4 --candidates 8 --keep 1 --out results
```

The finished video is in `results/final/`, the first seconds in `results/first_second/`, and the judge's scores and timings in `results/result.json`. MAGI-1 cannot resume a stopped run, so the kept seed restarts from the beginning (same seed, same video), which costs about 4.6 full videos instead of 8.

## 5. Repository

```
prune_early/       the judge, an installable Python library with the prune-early command
scripts/           setup_magi.sh and prune_magi.sh, the method with MAGI-1 on a CUDA GPU
figures/           images for this page
paper/             everything that reproduces the paper
  report/          the paper (LaTeX source and PDF)
  poster/          the poster and the scripts that build it
  generation/      GPU scripts that made our 2,112 videos and the GPU baselines
  analysis/        scoring and every table and figure of the paper
  notebooks/       the study on MAGI-1 24B that chose the judge
  data/, outputs/  our videos, their scores and every result file the paper quotes
archive/           earlier and exploratory work, not needed to use or reproduce anything
```

`prune_early/frozen_judge.py` and `frozen_judge.json` are the frozen judge. They have not changed since the judge was chosen, before any test video existed.

## 6. Reproduce the paper

All commands run on a Linux machine with NVIDIA GPUs, from the repository folder unless they start with `cd paper`.

### 6.1 Environment

```bash
conda create -n physiq python=3.11 -y
```

```bash
conda activate physiq
```

```bash
pip install -r requirements.txt
```

The official Physics-IQ scorer and GeoPhys++ go in `external/`, at the commits we used.

```bash
git clone https://github.com/google-deepmind/physics-IQ-benchmark.git external/physics-IQ-benchmark
```

```bash
git -C external/physics-IQ-benchmark checkout d3f3de1
```

```bash
git clone https://github.com/ChristianInterno/GeoPhys external/GeoPhys
```

```bash
git -C external/GeoPhys checkout de81c33
```

### 6.2 Rerun the analysis, about 15 minutes

Our 4.5B videos, their official scores and the judge's scores are in the repository. This prints the 4.5B column of Table 1 for random, our judge and the oracle.

```bash
cd paper
```

```bash
python analysis/compare_main.py outputs/magi_4.5B/distill_4.5B_main
```

The rest, in order. Each takes seconds to a few minutes, except `by_candidates_random_sets.py` (about 10 minutes).

```bash
for s in judge_baseline held_out_check extra_experiments simple_baselines category_by_k make_16seed_folder by_candidates_fixed_seeds by_candidates_random_sets videoscore2_judge still_video_check consensus_motion_check compute_hours judge_time; do python analysis/$s.py; done
```

```bash
N=8 python analysis/preview_results.py
```

Every script prints its result and writes it under `paper/outputs/`. Afterwards `git status` should show no change to the result files, except `judge_time.txt`, which is a timing. Section 7 maps each number of the paper to its script.

### 6.3 Generate the videos

Set up MAGI-1 (section 4.3), then make the inputs, 198 prompts and 1-second input videos. This needs the Physics-IQ Verified data, which `paper/notebooks/01_score_videos.ipynb` downloads (accept the dataset terms on Hugging Face and run `huggingface-cli login` first).

```bash
python paper/generation/make_inputs.py
```

One video, as a test. About 40 minutes on an A100. It prints when each 1-second chunk was ready.

```bash
GPU=0 SCENARIOS=2 SEEDS=0 bash paper/generation/run_magi.sh
```

The main test set, 66 center-camera scenarios × seeds 0 to 7 (528 videos, about 350 GPU-hours), in the background on 4 GPUs. A seed gives the same video on any GPU.

```bash
GPUS="0 1 2 3" JOB=main bash paper/generation/launch.sh
```

Score the videos with the official scorer and the judge, then run section 6.2.

```bash
cd paper
```

```bash
python analysis/evaluate_candidates.py data/videos/distill_4.5B outputs/magi_4.5B/distill_4.5B_main
```

<details>
<summary>Seeds 8 to 15, GeoPhys++, side cameras, the GPU baselines and decisions before 1 s</summary>

Run these from `paper/`.

**Seeds 8 to 15 (Table 3).**

```bash
GPUS="0 1 2 3" JOB=more bash generation/launch.sh
```

```bash
python analysis/make_16seed_folder.py
```

```bash
python analysis/evaluate_candidates.py data/videos/distill_4.5B_16seeds outputs/num_candidates/distill_4.5B_16seeds
```

**GeoPhys++** runs in its own environment, about 40 s per video. Accept the [DINOv3 licence](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) first.

```bash
conda create -n geophys python=3.10 -y
```

```bash
conda activate geophys
```

```bash
pip install -e ../external/GeoPhys git+https://github.com/dicarlolab/CORnet git+https://github.com/dicarlolab/vonenet
```

```bash
python analysis/geophys_our_videos.py data/videos/distill_4.5B outputs/magi_4.5B/distill_4.5B_main --seeds 0-7 --device cuda
```

```bash
python analysis/geophys_first_second.py
```

**Side cameras (Table 6, 1,056 videos).** The left and right scenarios are the ids the main run does not use.

```bash
SIDES=$(python -c "print(','.join(str(i) for i in range(1, 199) if i % 3 != 2))")
```

```bash
GPU=0 SCENARIOS=$SIDES SEEDS=0-7 RUN_OUT=$PWD/data/videos/distill_4.5B_sides/gpu0 bash generation/run_magi.sh
```

```bash
python analysis/evaluate_candidates.py data/videos/distill_4.5B_sides outputs/side_cameras/distill_4.5B_sides
```

```bash
python analysis/side_views_table.py
```

**VideoScore2.**

```bash
python analysis/videoscore2_extract.py
```

```bash
bash generation/setup_videoscore2.sh
```

```bash
GPU=0 bash generation/run_videoscore2.sh
```

```bash
python analysis/videoscore2_judge.py
```

**TRAJAN.**

```bash
bash generation/setup_trajan.sh
```

```bash
GPU=0 bash generation/run_trajan.sh
```

```bash
python analysis/trajan_judge.py
```

**Proprio.** The check must print PASS before the main run.

```bash
GPU=0 CHECK=1 bash generation/run_proprio.sh
```

```bash
GPUS="0 1" JOB=proprio bash generation/launch.sh
```

```bash
python analysis/proprio_results.py
```

**Deciding before 1 s (Table 5).** Records MAGI-1's guess of the first second at noise levels 0.02, 0.10 and 0.30, then stops. The check must print PASS before the analysis. The test rule, written before any guess existed, is `outputs/early_guesses/test_rule.txt`.

```bash
GPUS="0 1" JOB=preview bash generation/launch.sh
```

```bash
python analysis/check_preview.py data/early_guesses/preview_4.5B
```

```bash
N=8 python analysis/preview_results.py
```

</details>

### 6.4 Stop runs for real and time them

`paper/generation/run_stop_test.sh` prunes for real on the paper's scenarios. It makes the first second of seeds 0 to 7 and stops each run, judges the 8 clips, finishes the kept seed and checks that it matches the main-run video, timing every step. About 3 GPU-hours per scenario.

```bash
GPU=0 SCENARIOS=134 bash paper/generation/run_stop_test.sh
```

```bash
cd paper
```

```bash
python analysis/stop_test_results.py outputs/stop_test
```

### 6.5 The study on MAGI-1 24B that chose the judge

The notebooks download the Physics-IQ Verified data and the released 24B candidates. Accept the dataset terms at [Physics-IQ-Verified](https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified), run `huggingface-cli login`, then open them with `jupyter lab` from `paper/notebooks/`.

| What | Notebook |
|---|---|
| Download the data, and reproduce GeoPhys++ (59.8 against the published 59.90) | `01_score_videos.ipynb` |
| V-JEPA 2 surprise, used by Table 1 | `02b_surprise.ipynb` |
| The pool of 11 early signals | `03b_stronger_early_judge.ipynb` |
| Choose and freeze the three signals (writes `prune_early/frozen_judge.json`) | `04_freeze_the_judge.ipynb` |
| A 36-video pilot on our own MAGI-1 4.5B videos | `05_judge_our_videos.ipynb` |

The 24B column of Table 1 also needs the official scores of the 3,168 released 24B videos, about 6 hours.

```bash
cd paper
```

```bash
python analysis/evaluate_candidates.py data/magi_24B_videos outputs/magi_24B/magi24b
```

```bash
python analysis/single_signals_24b.py
```

```bash
python analysis/table1_24b_official.py
```

## 7. Where each number comes from

<details>
<summary>Every number in the paper, with its script and result file (paths are inside <code>paper/</code>)</summary>

### Table 1, quality of the pick at 1 s

| Row | 24B | 4.5B (test) | Result file | Script |
|---|---|---|---|---|
| Random, our judge, oracle | 50.71, 53.48, 65.13 | 44.51, 48.97, 58.76 | 4.5B `outputs/magi_4.5B/distill_4.5B_main/comparison.txt`, 24B `outputs/magi_24B/table1_24b_official.txt` | `analysis/compare_main.py`, `analysis/table1_24b_official.py` |
| GeoPhys++ at 1 s | 50.23 | 45.29 | `outputs/magi_4.5B/distill_4.5B_main/geophys_first_second.txt` | `analysis/geophys_first_second.py` |
| GeoPhys++ at 5 s | 59.79 | 46.00 | `comparison.txt` | `analysis/compare_main.py` |
| Moving area, consensus overlap, consensus correlation | 51.29, 52.51, 52.60 | 46.26, 47.44, 47.87 | `outputs/magi_4.5B/distill_4.5B_main/simple_baselines.txt` | `analysis/simple_baselines.py` |
| VideoScore2 | 49.38 | 44.45 | `outputs/videoscore2/summary.txt` | `analysis/videoscore2_judge.py` |
| V-JEPA 2 surprise | 49.68 | 43.99 | `outputs/magi_4.5B/distill_4.5B_main/vjepa_surprise.txt` | `analysis/vjepa_surprise.py` |
| TRAJAN | 49.92 | 40.71 | `outputs/trajan/trajan_summary.txt` | `analysis/trajan_judge.py` |
| Proprio | not run | 44.38 | `outputs/proprio/summary.txt` | `analysis/proprio_results.py` |
| Motion correlation column | | −0.60 … +0.79 | `outputs/magi_4.5B/distill_4.5B_main/still_video_check.txt` | `analysis/still_video_check.py` |

### Main gain and its checks

| In the paper | Number | Result file | Script |
|---|---|---|---|
| Main gain | +4.46 (+2.49 to +6.61) | `comparison.txt` | `analysis/compare_main.py` |
| Same recipe on held-out experiments | +4.05 (+2.26 to +5.93) | `outputs/magi_4.5B/distill_4.5B_main/held_out_summary.txt` | `analysis/held_out_check.py` |
| Frozen judge on seeds 8 to 15 | +2.38 (−0.27 to +5.03) | `outputs/magi_24B/verified_tuning.txt` | `analysis/tune_on_verified_24b.py` |
| Consensus does not favour still videos | Spearman +0.24, +0.13 | `outputs/magi_4.5B/distill_4.5B_main/consensus_motion_check.txt` | `analysis/consensus_motion_check.py` |
| Gain by seconds seen, +4.46 at 1 s to +1.98 at 5 s | | `outputs/magi_4.5B/distill_4.5B_main/extra_summary.txt` | `analysis/extra_experiments.py` |

### Table 2, physics categories

All rows are in `outputs/magi_4.5B/distill_4.5B_main/category_by_k.txt`, made by `analysis/category_by_k.py`.

### Table 3, number of candidates

| Column | Result file | Script |
|---|---|---|
| Gain over 200 random seed sets (+1.35, +1.63, +2.48, +2.79, +3.29) and oracle | `outputs/num_candidates/by_candidates_equal.txt` | `analysis/by_candidates_random_sets.py` |
| Seeds 0 to N−1 (+1.69, +1.86, +4.46, +3.52, +3.29) | `outputs/num_candidates/by_candidates.txt` | `analysis/by_candidates_fixed_seeds.py` |

### Pruning against best-of-M (Table 4 and the curve)

| In the paper | Number | Result file | Script |
|---|---|---|---|
| The curve | | `outputs/magi_4.5B/distill_4.5B_main/curve.png` | `analysis/compare_main.py` |
| Cost, saved, quality for K = 1, 2, 4, 8 | 4.15, 4.70, 5.80, 8.00 videos, 48%, 41%, 27%, 0%, 48.97, 49.67, 49.50, 46.00 | `outputs/magi_4.5B/distill_4.5B_main/curve.csv` | `analysis/compare_main.py` |
| Pruning beats judge-picked best-of-M | +1.87 (+0.47 to +3.36) | `outputs/magi_4.5B/distill_4.5B_main/judge_baseline.txt` | `analysis/judge_baseline.py` |
| 18.0 and 39.9 min, first second = 45% of a run | | `outputs/compute_hours.txt` | `analysis/compute_hours.py` |
| Judge time 1.4 s per scenario, saving still 48% | 169 A100-hours over 66 scenarios | `outputs/judge_time.txt` | `analysis/judge_time.py` |

### Other model families (selection only)

The public Wan 2.2 and Cosmos3 candidates come from [physicsiq-candidates](https://huggingface.co/datasets/yongyizang/physicsiq-candidates).

| In the paper | Number | Result file | Script |
|---|---|---|---|
| Wan 2.2 A14B to 5B | +2.60 (+0.87 to +4.57) | `outputs/other_families/summary_reverse.txt` | `analysis/link_wan22_candidates.py`, `analysis/evaluate_candidates.py ... --fps 16`, `analysis/wan_tuning.py`, `analysis/transfer_between_sizes.py --reverse` |
| Cosmos3 32B to 8B | +0.78 (−0.46 to +2.05) | `outputs/other_families/summary_Cosmos3-Super_all_views_to_Cosmos3-Nano_all_views.txt` | `analysis/transfer_between_sizes.py --tune "Cosmos3-Super all views" --test "Cosmos3-Nano all views"` |

### Table 5, deciding before 1 s

Share and saved come from `outputs/compute_hours.txt`, timed on seeds 0 to 3, which ran on idle GPUs. Gain and agreement come from `outputs/early_guesses/preview_results_8.txt` (`N=8 python analysis/preview_results.py`).

### Table 6, camera views

All rows are in `outputs/side_cameras/side_views_table.txt`, made by `analysis/side_views_table.py`.

### What is and is not in the repository

In it are the 528 main-run videos (`data/videos/distill_4.5B/`), seeds 8 to 15 (`distill_4.5B_more/`), three same-seed reruns (`rerun_check/`), MAGI-1's early guesses (`data/early_guesses/`), and the scores and results behind every table (`outputs/`). Not in it are the side-view videos, the Physics-IQ Verified data, the released 24B videos, the public Wan 2.2 and Cosmos3 candidates and the model weights. The notebooks and setup scripts download them.

</details>

## 8. Acknowledgements

We use, without changes, the [Physics-IQ scorer](https://github.com/google-deepmind/physics-IQ-benchmark), [MAGI-1](https://github.com/SandAI-org/MAGI-1), [GeoPhys](https://github.com/ChristianInterno/GeoPhys), V-JEPA 2, [VideoScore2](https://github.com/TIGER-AI-Lab/VideoScore2) and [TAPNet](https://github.com/google-deepmind/tapnet) (TRAJAN). Setup scripts clone them into `external/`. Our code is released under the MIT license (LICENSE). Physics-IQ videos, including the frames shown here, follow their own terms. This work was a course project for CMU 10-423/623/723 Generative AI. We used Claude to help write analysis code and draft text, and checked every script against a known answer.

## 9. Citation

```bibtex
@misc{pruneearly2026,
  title  = {Prune Early: Judging Physics from the First Second of Autoregressive Video Generation},
  author = {Kumar, Soham and Sathyanarayanan, Shreenidhi and Mukherjee, Aniruddha},
  year   = {2026}
}
```

## 10. Contact

Please open a GitHub issue for questions about the code or the results.
