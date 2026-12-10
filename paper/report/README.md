# Prune Early

Compile main.tex with the included 10x23project.sty and references.bib. The figures directory contains the report assets. For a local build, run `tectonic main.tex`; on Overleaf, select main.tex.

## Reproduce the paired equal-compute comparison

Check out project revision `8e00307ebf3b3956c06c71bdc03ea03c7df545f4` with the experiment data available. Run `python paper/analysis/equal_compute.py` from the project root using the project Python environment. The keep=1 row in `paper/outputs/num_candidates/equal_compute.csv` reports `vs_judge` and its bootstrap bounds. The script is bundled under the same path as the [pinned repository file](https://github.com/sohamkumar1703/prune-early/blob/8e00307ebf3b3956c06c71bdc03ea03c7df545f4/paper/analysis/equal_compute.py). Its SHA-256 is `8f5fdb1c340390eff5679a3a4399d24ebcca8c366535f33e4b2d49b7e3271ff3`.

The bundle also includes an independent check. From the report source directory, run `python analysis/crosscheck_equal_compute.py "/path/to/prune-early"` with NumPy and pandas. Its expected output is in `analysis/result.txt`. Both analyses use the original experiment data in the project checkout. The independent check also reports where seeds 0–7 rank among all eight-seed subsets for gain over random.

## Pinned inputs and preview timing

The pinned selection check in `paper/analysis/held_out_check.py` reads the released GeoPhys Physics-IQ score matrix and asserts that the greedy search recovers the frozen trio. Table 1 uses official Physics-IQ Verified scores.

The preview table uses all eight fixed center-camera seeds for quality. The working analysis used seeds 0–3 for intermediate timing, as specified in the preview test rule. The pinned repository script includes seeds 0–7 in that timing average. To reproduce the report from the pinned checkout and original logs, apply the included `analysis/table5_timing.patch` from the repository root, then run `python paper/analysis/preview_results.py` with the project environment.

## Reproduce the Figure 2 and failure-analysis updates

From this source directory, pass the original project checkout as the first argument to each script.

- `python analysis/selection_checks.py "/path/to/prune-early"` computes the independent full-clip GeoPhys++ rank comparison and the failure counts in the physics-category table from the saved center-camera scores. It requires NumPy and pandas.
- `python analysis/plot_compute.py "/path/to/prune-early" figures/compute_fixed.pdf` renders Figure 2 from the matched eight-seed data. It also requires Matplotlib.
- The 24B greedy-search trace is in `get_started/6_freeze_the_judge.ipynb`. The later held-out comparison with the 11-signal logistic ranker uses `paper/outputs/best_judge/options.csv`.

- Run `python analysis/score_components.py "/path/to/prune-early"` in the Physics-IQ project environment to reproduce the sampled-set component table. It uses the official scorer and frozen judge, checks the full scores against all 1,056 saved center-camera runs, and bootstraps 66 physical experiments.

## Data revisions used in the report

- https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified/tree/b65f567dd8446a4076c7f72446335b3c217a8464
- https://huggingface.co/datasets/CInterno/GeoPhys-features/tree/6037c120791d6369170bb5034e622b19faf36f45/videos
- https://github.com/ChristianInterno/GeoPhys/blob/de81c3320c4896ffc1658a5fd3231696863d8d14/data/magi_v2v_16_per_seed_24fps.csv
- https://huggingface.co/datasets/deepkyu/cosmos3-physicsiq-verified-v2v-prompt-upsampling/tree/9e62b70f490817a8132f331cf6de027c023f3cae

## Wan moving-area diagnostic (Q4)

Use the 192 complete rows of `paper/outputs/wan22/wan22_5b/per_video_scores.csv` in their saved order. The matching `first_second_grids.npy` holds 16 candidate grids per scenario, stored as fractions scaled to bytes. Drop frame zero. For each seed, count grid cells exceeding 10% moving pixels in any remaining frame. Choose the first seed with the largest count and subtract the scenario mean quality from its quality. The average difference across scenarios is −5.37 points.
