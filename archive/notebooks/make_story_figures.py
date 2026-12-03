"""Make the pictures and short clips used in the notebooks and in STORY.md. Runs on the Mac, in the physiq conda env.

    python notebooks/make_story_figures.py            # everything
    python notebooks/make_story_figures.py 03 05      # only figures whose name starts like this

Everything comes from our own saved results and the videos in data/, so nothing is drawn by hand. The DINOv2 path in
02_path is cached in outputs/step2. Scenario 0002 (ball and block fall) runs through the whole story on purpose.
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

P = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(P), str(P / "external" / "GeoPhys")]
from geophys.ensemble import fuse
from prune_early.early_signals import HEIGHT, WIDTH, _KERNEL

FIGURES = P / "notebooks" / "figures"
BENCHMARK = P / "data" / "physics-IQ-benchmark-verified"
REAL = BENCHMARK / "split-videos" / "testing" / "24FPS"
MAGI = P / "data" / "geophys-candidates" / "videos" / "candidates"
OURS = P / "data" / "videos" / "distill_4.5B"
STEP5 = P / "outputs" / "magi_4.5B" / "distill_4.5B"
SCENARIO = "0002_perspective-center_trimmed-ball-and-block-fall"

BLUE, ORANGE, AQUA, GRAY, INK, MUTED, SURFACE = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a85", "#0b0b0b", "#52514e", "#fcfcfb"
JUDGE, GEOPHYS, BEST, RANDOM = BLUE, ORANGE, AQUA, GRAY
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 10,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": "#d8d7d2", "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
FONT = matplotlib.font_manager.findfont("DejaVu Sans")
RGB = lambda color: tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))

table = pd.read_csv(P / "external" / "GeoPhys" / "data" / "magi_v2v_16_per_seed_24fps.csv", index_col=0)
true = table.to_numpy()
rows = np.arange(len(true))
row = list(table.index).index(SCENARIO)
members = np.load(P / "outputs" / "signals_24B" / "geophys_members_by_time.npz")["members"]
config = json.load(open(P / "external" / "GeoPhys" / "configs" / "geophys_plusplus_physicsiq.json"))
judge_by_time = np.load(P / "outputs" / "frozen_judge_checks" / "judge_by_time.npy")      # times x scenarios x candidates, higher is better
JUDGE_TIMES = [1, 2, 2.5, 3, 4, 5]
MEMBER_TIMES = [1, 1.5, 2, 2.5, 3, 4, 5]
geophys = fuse(list(members[-1]), config["fusion"])                         # lower is better


def read_video(path, every=1, size=None, start=0, stop=None):
    capture, frames, i = cv2.VideoCapture(str(path)), [], 0
    while True:
        ok, frame = capture.read()
        if not ok or (stop and i >= stop):
            break
        if i >= start and (i - start) % every == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if size else frame)
        i += 1
    capture.release()
    return frames


def candidate(n, scenario=SCENARIO):
    return MAGI / scenario / f"candidate_{n:03d}.mp4"


def ours(scenario, seed):
    return next(OURS.glob(f"gpu*/120f/{scenario}/candidate_{seed:03d}.mp4"))


def real(scenario):
    number, view = scenario.split("_")[:2]
    return next(REAL.glob(f"{number}_*_{view}_take-1_*.mp4"))


def label(image, text, xy=(6, 5), size=12, color="#ffffff", back=(0, 0, 0)):
    """Write on a numpy frame, on a small dark plate so it reads over any video."""
    picture = Image.fromarray(image)
    draw = ImageDraw.Draw(picture)
    font = ImageFont.truetype(FONT, size)
    box = draw.textbbox(xy, text, font=font)
    draw.rectangle((box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 3), fill=back)
    draw.text(xy, text, font=font, fill=color)
    return np.array(picture)


def banner(frame, text, height=30, color=INK):
    plate = np.full((height, frame.shape[1], 3), RGB(color), np.uint8)
    return np.vstack([label(plate, text, (10, 7), 13, "#ffffff", RGB(color)), frame])


def grid(tiles, columns, gap=3):
    height, width = tiles[0].shape[:2]
    lines = []
    for i in range(0, len(tiles), columns):
        line = tiles[i:i + columns]
        spaced = []
        for k, tile in enumerate(line):
            spaced += [tile] + ([np.full((height, gap, 3), 255, np.uint8)] if k < len(line) - 1 else [])
        lines += [np.hstack(spaced), np.full((gap, lines[0].shape[1] if lines else sum(t.shape[1] for t in spaced), 3), 255, np.uint8)]
    return np.vstack(lines[:-1])


def save_gif(name, frames, ms=125, colors=96):
    images = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=colors) for f in frames]
    images[0].save(FIGURES / f"{name}.gif", save_all=True, append_images=images[1:], duration=ms, loop=0, optimize=True)
    print(f"{name}.gif {(FIGURES / f'{name}.gif').stat().st_size / 1e6:.1f} MB, {len(frames)} frames")


def save_chart(name):
    plt.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close()
    print(f"{name}.png")


def motion_masks(frames):
    """Physics-IQ's motion mask recipe, as in prune_early.early_signals.motion_grid, but keeping the full-size masks."""
    grays = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (5, 5), 0) for f in frames]
    background = grays[0].astype("float")
    masks = [np.zeros(grays[0].shape, bool)]
    for gray in grays[1:]:
        cv2.accumulateWeighted(gray, background, 0.3)
        mask = cv2.threshold(cv2.absdiff(gray, cv2.convertScaleAbs(background)), 10, 255, cv2.THRESH_BINARY)[1]
        masks.append(cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL), cv2.MORPH_CLOSE, _KERNEL) > 0)
    return masks


# ------------------------------------------------------------------------------------------------------- pictures --
def story_map():
    steps = [("00", "Meet the test", "What the model must\nimagine, and how\nit is scored"),
             ("01", "Keep score", "Reproduce a\npublished result"),
             ("02 · 02b", "Study the experts", "GeoPhys++ reads\nfinished videos;\nsurprise does not help"),
             ("03 · 03b", "Judge at 1 s?", "Can anyone judge at\n1 s? Pixel motion can,\nwithout peeking"),
             ("04", "Lock it in", "Freeze the judge\nbefore new videos"),
             ("05", "The real test", "Our own MAGI-1 videos:\njudge, GeoPhys++,\nrandom")]
    figure, axis = plt.subplots(figsize=(13, 2.5))
    axis.set(xlim=(0, 6), ylim=(0, 1)); axis.axis("off")
    for i, (number, title, text) in enumerate(steps):
        axis.add_patch(plt.Rectangle((i + .03, .06), .86, .88, facecolor="#eef3fb" if i < 5 else "#d6e6fa", edgecolor=BLUE, linewidth=1))
        axis.text(i + .46, .84, number, ha="center", weight="bold", color=BLUE, size=11)
        axis.text(i + .46, .67, title, ha="center", weight="bold", size=9.5)
        axis.text(i + .46, .47, text, ha="center", va="top", color=MUTED, size=8.3)
        if i < 5:
            axis.annotate("", (i + 1.03, .5), (i + .89, .5), arrowprops=dict(arrowstyle="-|>", color=MUTED))
    save_chart("story_map")


def the_task():
    size = (360, 202)
    past = read_video(next((BENCHMARK / "split-videos" / "conditioning" / "30FPS").glob("0002_*")), size=size)
    past = [past[int(i)] for i in np.arange(max(0, len(past) - 60), len(past), 2.5)]          # last 2 s at 12 frames a second
    future, generated = read_video(real(SCENARIO), every=2, size=size), read_video(candidate(15), every=2, size=size)
    frames = [banner(grid([label(f, "real"), label(f, "real")], 2), "The model is SHOWN the real past", color="#256abf") for f in past]
    frames += [banner(grid([label(a, "what really happened"), label(b, "what MAGI-1 imagined")], 2),
                      f"The model must IMAGINE the next 5 s   ({i / 12:.1f} s)", color="#c2501f") for i, (a, b) in enumerate(zip(future, generated))]
    save_gif("00_the_task", frames + frames[-1:] * 12, ms=83)


def motion_score():
    size = (WIDTH, HEIGHT)
    take1 = read_video(real(SCENARIO), size=size)
    take2 = read_video(next(REAL.glob("*perspective-center_take-2_trimmed-ball-and-block-fall*")), size=size)
    masks1, masks2 = motion_masks(take1), motion_masks(take2)
    frames = []
    seen1, seen2 = np.zeros((HEIGHT, WIDTH), bool), np.zeros((HEIGHT, WIDTH), bool)
    for i in range(min(len(take1), len(take2))):
        seen1, seen2 = seen1 | masks1[i], seen2 | masks2[i]                   # everywhere that has moved so far
        if i % 2:
            continue
        a, b = seen1, seen2
        overlap = np.full(a.shape + (3,), 245, np.uint8)
        overlap[a] = RGB(BLUE); overlap[b] = RGB(ORANGE); overlap[a & b] = (15, 15, 15)
        share = (a & b).sum() / max((a | b).sum(), 1)
        frames.append(banner(grid([cv2.resize(label(take1[i], "take 1"), (320, 180)), cv2.resize(label(take2[i], "take 2"), (320, 180)),
                                   cv2.resize(overlap, (320, 180), interpolation=cv2.INTER_NEAREST)], 3),
                             f"Moved so far. Blue: take 1 only. Orange: take 2 only. Black: both. Overlap: {share:.0%}"))
    save_gif("00_motion_score", frames + frames[-1:] * 10, ms=83)


def sixteen_attempts():
    order = np.argsort(-true[row])
    videos = [read_video(candidate(int(n)), every=3, size=(160, 90)) for n in order]
    frames = [grid([label(v[t], f"{true[row, n]:.0f}", size=11) for v, n in zip(videos, order)], 4) for t in range(len(videos[0]))]
    save_gif("01_sixteen_attempts", [banner(f, "Same input, 16 seeds. Number = true score, best first") for f in frames], colors=64)


def best_of_n():
    values = {"Keep the first video": true[:, 0].mean(), "Random pick": true.mean(), "GeoPhys++ picks 1 of 16": true[rows, geophys.argmin(1)].mean(),
              "Perfect pick (oracle)": true.max(1).mean()}
    figure, axis = plt.subplots(figsize=(7, 2.2))
    bars = axis.barh(list(values)[::-1], list(values.values())[::-1], color=[BEST, GEOPHYS, RANDOM, RANDOM], height=.62)
    axis.bar_label(bars, fmt="%.1f", padding=4)
    axis.set(xlim=(0, 85), xlabel="Physics-IQ score, averaged over 198 scenarios (MAGI-1 24B)")
    axis.set_title("A good checker is worth a lot, but it pays for 16 full videos", loc="left", size=11, weight="bold")
    save_chart("01_best_of_n")


def geophys_path():
    cache = P / "outputs" / "step2" / "path_points_0002.npz"
    if not cache.exists():
        import torch
        from geophys.backbones import load_frames, prep_frames
        from transformers import AutoModel
        model = AutoModel.from_pretrained("facebook/dinov2-large").eval()
        mean, std = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
        points = []
        for n in range(16):
            pixels = torch.from_numpy(prep_frames(load_frames(str(candidate(n))), "hf")).permute(0, 3, 1, 2).float() / 255
            with torch.inference_mode():
                points.append(model((pixels - mean) / std, output_hidden_states=True).hidden_states[12][:, 1:].mean(1).numpy())
        np.savez(cache, points=np.stack(points))
    points = np.load(cache)["points"].astype(float)
    centre = points.reshape(-1, points.shape[-1]).mean(0)
    directions = np.linalg.svd(points.reshape(-1, points.shape[-1]) - centre, full_matrices=False)[2][:2]
    xy = (points - centre) @ directions.T
    best, worst = int(true[row].argmax()), int(true[row].argmin())
    videos = {n: read_video(candidate(n), every=2, size=(320, 180)) for n in (best, worst)}
    frames = []
    for t in range(0, 60, 2):
        figure, axes = plt.subplots(2, 2, figsize=(7.4, 5.2), gridspec_kw=dict(height_ratios=[1, 1.5]))
        for k, (n, name, color) in enumerate([(best, "best", BEST), (worst, "worst", ORANGE)]):
            axes[0, k].imshow(videos[n][t]); axes[0, k].axis("off")
            axes[0, k].set_title(f"{name} attempt, score {true[row, n]:.0f}", size=10)
            for other in range(16):
                axes[1, k].plot(*xy[other].T, color="#e3e2dd", lw=.7)
            axes[1, k].plot(*xy[n, :t + 1].T, color=color, lw=2)
            axes[1, k].scatter(*xy[n, t], color=color, s=60, zorder=3, edgecolor=SURFACE, linewidth=2)
            axes[1, k].set(xticks=[], yticks=[], xlabel="each frame is one point; the line is the video's path")
        figure.suptitle(f"GeoPhys reads the shape of the path   ({t / 12:.1f} s)", size=11, weight="bold")
        figure.tight_layout(); figure.canvas.draw()
        frames.append(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
        plt.close(figure)
    save_gif("02_path", frames + frames[-1:] * 8, ms=167)


def many_judges():
    picks = sorted(true[rows, np.nanargmin(m, 1)].mean() for m in members[-1])
    figure, axis = plt.subplots(figsize=(7.5, 2))
    axis.scatter(picks, np.zeros(28) + np.random.default_rng(0).uniform(-.1, .1, 28), color="#d1cfc8", edgecolor=MUTED, s=42, label="One judge alone (28 of them)", zorder=3)
    axis.axvline(true.mean(), color=RANDOM, ls="--", lw=1.5, label="Random pick")
    axis.axvline(true[rows, geophys.argmin(1)].mean(), color=GEOPHYS, lw=2.5, label="All 28 voting (GeoPhys++)")
    axis.set(yticks=[], ylim=(-.3, .3), xlabel="Physics-IQ score of the chosen video")
    axis.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(.5, 1.42))
    axis.spines["left"].set_visible(False)
    save_chart("02_many_judges")


def what_vjepa_sees():
    frames = read_video(candidate(15), every=3)
    height, width = frames[0].shape[:2]
    left = (width - height) // 2
    output = []
    for frame in frames:
        full = frame.copy()
        cv2.rectangle(full, (left, 0), (left + height - 1, height - 1), RGB(ORANGE), max(4, width // 200))
        output.append(banner(np.hstack([cv2.resize(full, (480, 270)), np.full((270, 6, 3), 255, np.uint8), cv2.resize(frame[:, left:left + height], (270, 270))]),
                             "Left: the full video. Right: all V-JEPA 2 gets, a centre crop at 8 frames a second"))
    save_gif("02b_what_vjepa_sees", output, colors=64)


def surprise_weight():
    # From the 198-scenario test in notebook 02b, section 7b (mean pick score at each weight)
    weights = [-1, -.5, -.25, -.1, 0, .1, .25, .5, 1]
    scores = [55.78, 58.61, 60.66, 63.33, 65.51, 64.73, 63.05, 61.89, 58.43]
    figure, axis = plt.subplots(figsize=(6.5, 2.8))
    axis.plot(range(9), scores, "-o", color=GEOPHYS, lw=2, ms=7)
    axis.annotate("GeoPhys++ alone: 65.5", (4, 65.51), (4.3, 66.1), color=INK)
    axis.set_xticks(range(9), [str(w) for w in weights])
    axis.set(xlabel="How much surprise we add to GeoPhys++", ylabel="Score of the pick", ylim=(54, 67.5))
    axis.set_title("Adding surprise makes the pick worse, in both directions", loc="left", size=11, weight="bold")
    save_chart("02b_surprise_weight")


def pruning():
    verdict = judge_by_time[0, row]
    keep = np.argsort(-verdict)[:4]
    videos = [read_video(candidate(n), every=3, size=(160, 90)) for n in range(16)]
    frames = []
    for t in range(len(videos[0])):
        tiles = []
        for n, video in enumerate(videos):
            tile = video[t]
            if t >= 8 and n not in keep:
                tile = (np.stack([cv2.cvtColor(video[8], cv2.COLOR_RGB2GRAY)] * 3, -1) * .32 + 40).astype(np.uint8)
            tiles.append(label(tile, f"{true[row, n]:.0f}" if t >= len(videos[0]) - 1 else f"#{n}", size=10))
        text = f"16 attempts generate together   ({t / 8:.1f} s)" if t < 8 else f"Judged at 1 s: stop 12, finish these 4   ({t / 8:.1f} s)"
        frames.append(banner(grid(tiles, 4), text, color="#256abf" if t < 8 else INK))
        if t == 8:
            frames += frames[-1:] * 8
    kept = ", ".join(f"{true[row, n]:.0f}" for n in keep)
    ending = banner(frames[-1][30:], f"Kept scores: {kept}. The best attempt ({true[row].max():.0f}) was stopped: the judge is not perfect")
    save_gif("03_pruning", frames + [ending] * 20, colors=64)


def by_time():
    judge_line = [true[rows, s.argmax(1)].mean() for s in judge_by_time]
    geophys_line = [true[rows, fuse(list(m), config["fusion"]).argmin(1)].mean() for m in members]
    figure, axis = plt.subplots(figsize=(7, 3.3))
    axis.plot(JUDGE_TIMES, judge_line, "-o", color=JUDGE, lw=2, ms=7, label="Our pixel-motion judge")
    axis.plot(MEMBER_TIMES, geophys_line, "-o", color=GEOPHYS, lw=2, ms=7, label="GeoPhys++")
    axis.axhline(true.mean(), color=RANDOM, ls="--", lw=1.5, label="Random pick")
    axis.set(xlabel="Seconds of video the judge may see (MAGI-1 24B, tuning data)", ylabel="Score of the pick", xticks=[1, 2, 3, 4, 5])
    axis.legend(frameon=False, loc="upper left")
    axis.set_title("Ours leads early, GeoPhys++ wins at the end", loc="left", size=11, weight="bold")
    save_chart("04_by_time")


def consensus():
    saved = np.load(P / "outputs" / "signals_24B" / "motion_grids.npz")
    moved = saved["attempts"][row][:, :24].mean(1)
    order = np.argsort(-judge_by_time[0, row])
    figure = plt.figure(figsize=(10, 4.4))
    outer = figure.add_gridspec(4, 7)
    big = figure.add_subplot(outer[:3, :3])
    big.imshow(moved.mean(0), cmap="Blues", vmin=0)
    big.set_title("Where the 16 attempts move", size=10, weight="bold"); big.axis("off")
    for k, n in enumerate(order):
        axis = figure.add_subplot(outer[k // 4, 3 + k % 4])
        axis.imshow(moved[n], cmap="Blues", vmin=0, vmax=max(moved.max() * .8, 1e-6))
        axis.set_title(f"no. {k + 1}  (#{n})", size=8, weight="bold" if k < 4 else "normal")
        axis.set(xticks=[], yticks=[])
        for spine in axis.spines.values():
            spine.set_visible(True); spine.set_color(BLUE if k < 4 else "#d8d7d2"); spine.set_linewidth(2 if k < 4 else .7)
    figure.text(.03, .1, "Small maps: where each attempt moved in its first\nsecond, in the judge's order. It keeps attempts that\nmatch the shared pattern over a larger area.\nBlue frames are the 4 it keeps.", color=MUTED, size=9)
    save_chart("03b_consensus")


def consensus_clip():
    order = np.argsort(-judge_by_time[0, row])
    size = (WIDTH, HEIGHT)
    pair = [read_video(candidate(int(n)), size=size, stop=24) for n in (order[0], order[-1])]
    masks = [motion_masks(v) for v in pair]
    output, seen = [], [np.zeros((HEIGHT, WIDTH), bool) for _ in pair]
    for t in range(24):
        tiles = []
        for k, (video, mask, name) in enumerate(zip(pair, masks, ("judge's first choice", "judge's last choice"))):
            seen[k] = seen[k] | mask[t]
            tile = video[t].copy()
            tile[seen[k]] = (tile[seen[k]] * .35 + np.array(RGB(AQUA)) * .65).astype(np.uint8)
            tiles.append(label(cv2.resize(tile, (360, 202)), name))
        output.append(banner(grid(tiles, 2), f"Green = everywhere the judge has seen motion so far   ({t / 24:.1f} s)"))
    save_gif("03b_consensus_clip", output + output[-1:] * 6, ms=125)


def leak():
    figure, axis = plt.subplots(figsize=(8, 2))
    axis.set(xlim=(-.1, 5.2), ylim=(0, 2)); axis.axis("off")
    axis.barh(1.45, 1, left=0, height=.34, color=BLUE)
    axis.barh(1.45, 4, left=1, height=.34, color="#e6e5e0")
    axis.text(.5, 1.45, "first second", ha="center", va="center", color="#ffffff", size=9, weight="bold")
    axis.text(3, 1.45, "not generated yet", ha="center", va="center", color=MUTED, size=9)
    axis.barh(.75, 1, left=0, height=.28, color=AQUA)
    axis.text(1.1, .75, "Honest signal: reads only the first second", va="center", size=9)
    axis.barh(.25, 5, left=0, height=.28, color=ORANGE)
    axis.text(2.5, .25, "Leaky signal: divides by the speed of the whole video", ha="center", va="center", size=9, color="#ffffff", weight="bold")
    save_chart("03b_leak")


def locked():
    steps = [("Old videos\n(MAGI-1 24B)", "choose the signals", BLUE), ("Fingerprint\nthe files", "git commit proves the date", INK), ("New videos\n(never seen)", "apply it unchanged", ORANGE)]
    figure, axis = plt.subplots(figsize=(8, 1.7))
    axis.set(xlim=(0, 3), ylim=(0, 1)); axis.axis("off")
    for i, (title, text, color) in enumerate(steps):
        axis.add_patch(plt.Rectangle((i + .05, .1), .8, .8, facecolor=SURFACE, edgecolor=color, linewidth=2))
        axis.text(i + .45, .62, title, ha="center", va="center", weight="bold", size=10)
        axis.text(i + .45, .22, text, ha="center", va="center", color=MUTED, size=8.5)
        if i < 2:
            axis.annotate("", (i + 1.05, .5), (i + .85, .5), arrowprops=dict(arrowstyle="-|>", color=MUTED))
    save_chart("04_locked")


def pilot_tables():
    scores = pd.read_csv(STEP5 / "per_video_scores.csv", index_col=0)
    judge = pd.read_csv(STEP5 / "judge_scores.csv", index_col=0).loc[scores.index]
    geophys_ours = pd.read_csv(STEP5 / "geophys_scores.csv", index_col=0).loc[scores.index]
    return scores, judge, geophys_ours


def our_videos():
    scores, judge, geophys_ours = pilot_tables()
    tiles_by_row, size = [], (220, 124)
    for scenario in [s for s in scores.index if "center" in s]:
        values = scores.loc[scenario].to_numpy()
        picks = [("judge (saw 1 s)", int(judge.loc[scenario].to_numpy().argmax())), ("GeoPhys++ (saw 5 s)", int(geophys_ours.loc[scenario].to_numpy().argmin())),
                 ("worst attempt", int(values.argmin()))]
        videos = [("real video", read_video(real(scenario), every=3, size=size))]
        videos += [(f"{name}: {values[seed]:.0f}", read_video(ours(scenario, seed), every=3, size=size)) for name, seed in picks]
        tiles_by_row.append(videos)
    frames = []
    for t in range(40):
        tiles = [label(video[min(t, len(video) - 1)], name, size=10) for line in tiles_by_row for name, video in line]
        frames.append(banner(grid(tiles, 4), f"Our own MAGI-1 videos, pilot, center cameras. Number = true score   ({t / 8:.1f} s)"))
    save_gif("05_our_videos", frames + frames[-1:] * 8, colors=64)


def pilot_results():
    scores, judge, geophys_ours = pilot_tables()
    values, n = scores.to_numpy(), np.arange(len(scores))
    picks = {"Random pick": values.mean(1), "Judge (1 s)": values[n, judge.to_numpy().argmax(1)], "GeoPhys++ (5 s)": values[n, geophys_ours.to_numpy().argmin(1)]}
    names = [f"{s[:4]} {s.split('_')[1].split('-')[1]}: {s.split('_trimmed-')[1].replace('-', ' ')}" for s in scores.index]
    figure, axis = plt.subplots(figsize=(8, 3.9))
    y = n[::-1]
    axis.hlines(y, values.min(1), values.max(1), color="#d8d7d2", lw=5, label="Worst to best attempt", zorder=1)
    for (name, data), color, mark in zip(picks.items(), (RANDOM, JUDGE, GEOPHYS), ("|", "o", "D")):
        axis.scatter(data, y, color=color, marker=mark, s=70, label=f"{name}: {data.mean():.1f}", zorder=3, edgecolor=SURFACE if mark != "|" else None, linewidth=1 if mark != "|" else 2.5)
    axis.set_yticks(y, names, size=8.5)
    axis.set(xlabel="Physics-IQ score")
    axis.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(.45, 1.2))
    save_chart("05_pilot_results")


def time_saved():
    timing = pd.concat(pd.read_csv(f) for f in OURS.glob("gpu*/timing.csv"))
    timing = timing[timing.num_frames == 120]
    first = timing.seconds_when_each_chunk_ready.astype(str).str.split("/").str[0].astype(float).median() / 60
    full = timing.seconds_total.median() / 60
    figure, axis = plt.subplots(figsize=(7.5, 2))
    bars = [("Finish all 8", 8 * first, 8 * (full - first)), ("Stop at 1 s, finish 2", 8 * first, 2 * (full - first))]
    for i, (name, a, b) in enumerate(bars[::-1]):
        axis.barh(i, a, color=BLUE, height=.55, label="First second, all 8" if i == 0 else None)
        axis.barh(i, b, left=a + 2, color="#b7d3f6", height=.55, label="Rest of the videos kept" if i == 0 else None)
        axis.text(a + b + 6, i, f"{a + b:.0f} min", va="center")
    axis.set_yticks([0, 1], [b[0] for b in bars[::-1]])
    axis.set(xlabel="GPU minutes per scenario (calculated; resuming is not built yet)")
    axis.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(.45, 1.28))
    print(f"first second {first:.1f} min, full {full:.1f} min, share {first / full:.0%}")
    save_chart("05_time_saved")


ALL = {"story_map": story_map, "00_the_task": the_task, "00_motion_score": motion_score, "01_sixteen_attempts": sixteen_attempts, "01_best_of_n": best_of_n,
       "02_path": geophys_path, "02_many_judges": many_judges, "02b_what_vjepa_sees": what_vjepa_sees, "02b_surprise_weight": surprise_weight,
       "03_pruning": pruning, "03b_consensus": consensus, "03b_consensus_clip": consensus_clip, "03b_leak": leak, "04_locked": locked, "04_by_time": by_time,
       "05_our_videos": our_videos, "05_pilot_results": pilot_results, "05_time_saved": time_saved}
for name, make in ALL.items():
    if len(sys.argv) == 1 or any(name.startswith(a) for a in sys.argv[1:]):
        make()
