"""The Proprio baseline (Hassan et al., arXiv:2605.28230). MAGI-1 4.5B-distill scores the first second of its own
candidates. Run through paper/generation/run_proprio.sh. The official code is not released, so this follows the paper.

For each candidate, the generated first second is noised at 4 of MAGI-1's own noise levels with 4 noise draws, and
MAGI-1 predicts the velocity back. The error of that prediction, overall and on moving regions, is saved.
paper/analysis/proprio_results.py turns it into a score. --check first verifies that this reproduces MAGI-1's own
velocity on one scenario.

Writes <out>/<scenario>/candidate_<seed>.npz and <out>/proprio_timing.csv.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import inference.infra.distributed.parallel_state as mpu
from inference.common import MagiConfig, set_random_seed
from inference.infra.distributed import dist_init
from inference.model.dit import get_dit
from inference.pipeline import video_generate
from inference.pipeline.prompt_process import get_txt_embeddings
from inference.pipeline.video_generate import SampleTransport, extract_feature_for_inference, find_dit_model
from inference.pipeline.video_process import encode_prefix_video, ffmpeg_v2v, process_prefix_video

STEPS = (19, 26, 32, 38)            # 4 levels linearly spaced over 30-60% of the 64 steps (paper, Appendix E)
DRAWS = 4                           # noise draws per level (paper, Appendix E)
CHECK_STEPS = (19, 32)              # steps at which --check compares our forward with MAGI-1's own


def numbers(text):
    """'0-3,7' -> [0, 1, 2, 3, 7]"""
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def new_transport(model, prefix, caption_embs, emb_masks):
    """A fresh MAGI-1 sampler for one scenario, with the prefix (chunk 0) already in its kv cache."""
    inputs = extract_feature_for_inference(model, prefix, caption_embs, emb_masks)
    transport = SampleTransport(model=model, transport_inputs=[inputs], device=f"cuda:{torch.cuda.current_device()}")
    offset = prefix.size(2) // transport.chunk_width
    assert offset == 1 and prefix.size(2) == transport.chunk_width, "expected a 24-frame prefix = exactly chunk 0"
    transport.extract_prefix_video_feature(0, inputs.prefix_video, inputs.y, offset,
                                           dict(chunk_width=transport.chunk_width, fwd_extra_1st_chunk=False,
                                                num_steps=inputs.num_steps))
    return transport


@torch.no_grad()
def chunk1_velocity(transport, x, step):
    """MAGI-1's velocity for chunk 1 at input x [1, C, 6, H, W] and denoising step `step`, built the way
    SampleTransport.forward_velocity builds it when chunk 1 is the earliest chunk of its window (always true for
    chunk 1, since chunk 0 is the clean prefix). Chunk 1 attends only to chunks 0 and 1, so later chunks do not matter."""
    inputs, width = transport.transport_inputs[0], transport.chunk_width
    offset = inputs.prefix_video.size(2) // width
    per_stage = inputs.num_steps // transport.window_size
    denoise_idx = step % per_stage
    x_chunk = torch.cat([x, x], 0).to(transport.xs[0].dtype)
    y_chunk = inputs.y[:, offset:offset + 1]
    mask_chunk = inputs.emb_masks[:, offset:offset + 1]
    kwargs = dict(chunk_width=width, fwd_extra_1st_chunk=False, num_steps=inputs.num_steps,
                  slice_point=offset, range_num=offset + 1, denoising_range_num=1)
    t = transport.ts[0][step].reshape(1, 1).repeat(x_chunk.size(0), 1)
    kv_range = transport.generate_kvrange_for_denoising_video(0, offset, 1, [step])
    x_chunk, t = transport.try_pad_prefix_video(0, x_chunk, t, prefix_video_start=offset * width)
    kwargs["distill_nearly_clean_chunk"] = t[0, 0].item() > transport.engine_config.distill_nearly_clean_chunk_threshold
    kwargs["distill_interval"] = transport.time_interval[0][denoise_idx]
    velocity = find_dit_model(transport.model).forward_dispatcher(
        x=x_chunk, timestep=t, y=y_chunk.flatten(start_dim=0, end_dim=1).unsqueeze(1),
        mask=mask_chunk.flatten(start_dim=0, end_dim=1).unsqueeze(1), kv_range=kv_range,
        inference_params=transport.inference_params[0], **kwargs)
    return velocity[0:1].float()


def first_second_latent(path, config):
    """The candidate's first 24 frames, read and encoded exactly as MAGI-1 reads and encodes a prefix video."""
    rc = config.runtime_config
    frames = ffmpeg_v2v(str(path), fps=rc.fps, w=rc.video_size_w, h=rc.video_size_h, prefix_frame=24)
    assert frames.shape[0] == 24, f"{path}: {frames.shape[0]} frames"
    z = encode_prefix_video(frames, rc.fps, rc.vae_pretrained, rc.scale_factor,
                            parallel_group=mpu.get_tp_group(with_context_parallel=True))
    assert z.shape[2] == rc.chunk_width, z.shape
    return z.float()


def motion_mask(z):
    """[1, 6, H, W]: channel-mean absolute change between consecutive latent frames, frame 0 copying frame 1, / max."""
    change = (z[:, :, 1:] - z[:, :, :-1]).abs().mean(1)
    mask = torch.cat([change[:, :1], change], 1)
    return mask / (mask.max() + 1e-8)


def residuals(transport, z, noises):
    """Global and motion-weighted mean squared flow residual, [levels, draws] each."""
    mask = motion_mask(z)
    out_global, out_motion = torch.zeros(len(STEPS), DRAWS), torch.zeros(len(STEPS), DRAWS)
    for i, step in enumerate(STEPS):
        t = transport.ts[0][step].item()
        for k in range(DRAWS):
            e = noises[i][k]
            v = chunk1_velocity(transport, t * z + (1 - t) * e, step)
            r2 = ((v - (z - e)) ** 2).mean(1)                                    # [1, 6, H, W]
            out_global[i, k] = r2.mean().item()
            out_motion[i, k] = ((mask * r2).sum() / (mask.sum() + 1e-8)).item()
    return out_global, out_motion


def scenario_noises(scenario, z):
    """The same 4 x 4 noise draws for every candidate of a scenario."""
    gen = torch.Generator(device=z.device).manual_seed(15_000_000 + int(scenario[:4]))
    return [[torch.randn(z.shape, generator=gen, device=z.device) for _ in range(DRAWS)] for _ in STEPS]


def check(model, config, row, args):
    """Record chunk 1's input and velocity during a normal generation (0002 seed 0) and compare with our forward."""
    recorded = {}

    def recording(self, infer_idx, cur_denoise_step):
        (per_stage, _, denoise_idx), (offset, start, end, t_start, t_end) = \
            self.generate_denoise_status_and_sequences(infer_idx, cur_denoise_step)
        done = self.chunk_denoise_count[infer_idx][offset]
        if start <= offset < end and done in CHECK_STEPS and done not in recorded:
            x, v = self.x_chunks[infer_idx], self.velocities[infer_idx]
            if start > offset and denoise_idx == 0:
                x, v = x[:, :, self.chunk_width:], v[:, :, self.chunk_width:]
            width = slice((offset - start) * self.chunk_width, (offset - start + 1) * self.chunk_width)
            recorded[done] = (x[:1, :, width].float().clone(), v[:1, :, width].float().clone())
        return original(self, infer_idx, cur_denoise_step)

    original = video_generate.SampleTransport.integrate_velocity
    video_generate.SampleTransport.integrate_velocity = recording
    prefix = process_prefix_video(str(Path(args.inputs) / row["prefix"]), config)
    caption_embs, emb_masks = get_txt_embeddings(row["prompt"], config)
    set_random_seed(0)
    clean = None
    for chunk in video_generate.generate_per_chunk(model=model, prefix_video=prefix, caption_embs=caption_embs,
                                                   emb_masks=emb_masks):
        clean = chunk.float()                  # chunk 1's finished latent; chunk 1 is complete, stop here
        break
    video_generate.SampleTransport.integrate_velocity = original
    torch.cuda.empty_cache()

    transport = new_transport(model, prefix, caption_embs, emb_masks)
    lines = ["Check, scenario 0002 seed 0"]
    for step in CHECK_STEPS:
        x, v = recorded[step]
        ours = chunk1_velocity(transport, x, step)
        rel = ((ours - v).norm() / v.norm()).item()
        lines.append(f"step {step}: our velocity vs MAGI-1's own, relative difference {rel:.5f} "
                     f"({'PASS' if rel < 0.01 else 'FAIL'}, must be below 0.01)")
    video = next(Path(args.videos).glob(f"gpu*/120f/{row['scenario_id']}/candidate_000.mp4"))
    z = first_second_latent(video, config)
    lines.append(f"encoded first second of the main-run mp4 vs the true chunk-1 latent: relative difference "
                 f"{((z - clean).norm() / clean.norm()).item():.4f} (mp4 compression and VAE round trip; for information)")
    noises = scenario_noises(row["scenario_id"], z)
    torch.cuda.synchronize(); tic = time.time()
    g_mp4, m_mp4 = residuals(transport, z, noises)
    torch.cuda.synchronize(); seconds = time.time() - tic
    g_true, m_true = residuals(transport, clean, noises)
    lines.append(f"score from the mp4 latent:  global {g_mp4.mean():.5f}  motion {m_mp4.mean():.5f}")
    lines.append(f"score from the true latent: global {g_true.mean():.5f}  motion {m_true.mean():.5f}")
    lines.append(f"one candidate takes {seconds:.1f} s for {len(STEPS) * DRAWS} forwards (plus encoding)")
    text = "\n".join(lines) + "\n"
    (Path(args.out) / "check.txt").write_text(text)
    print(text, flush=True)


parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--inputs", required=True, help="folder with prompts.csv and prefix/ (generation/make_inputs.py)")
parser.add_argument("--videos", required=True, help="the main run's folder, <videos>/gpu*/120f/<scenario>/candidate_*.mp4")
parser.add_argument("--out", required=True)
parser.add_argument("--scenarios", default="0002", help="scenario numbers, e.g. 0002 or 2,14,26")
parser.add_argument("--seeds", default="0-7")
parser.add_argument("--check", action="store_true", help="only the check on 0002 seed 0 (generates chunk 1 once)")
args = parser.parse_args()

config = MagiConfig.from_json(args.config)
dist_init(config)
assert torch.distributed.get_world_size() == 1, "one GPU per run"
model = get_dit(config)
model.runtime_config.num_frames = config.runtime_config.num_frames = 120     # as in the main run
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
inputs = pd.read_csv(Path(args.inputs) / "prompts.csv")

if args.check:
    check(model, config, inputs[inputs.scenario_id.str[:4] == "0002"].iloc[0], args)
    raise SystemExit

wanted = {f"{n:04d}" for n in numbers(args.scenarios)}
timing_path = out / "proprio_timing.csv"
for _, row in inputs[inputs.scenario_id.str[:4].isin(wanted)].iterrows():
    folder = out / row["scenario_id"]
    todo = [s for s in numbers(args.seeds) if not (folder / f"candidate_{s:03d}.npz").exists()]
    if not todo:
        continue
    folder.mkdir(parents=True, exist_ok=True)
    prefix = process_prefix_video(str(Path(args.inputs) / row["prefix"]), config)
    caption_embs, emb_masks = get_txt_embeddings(row["prompt"], config)
    transport = new_transport(model, prefix, caption_embs, emb_masks)
    noises = None
    for seed in todo:
        torch.cuda.synchronize(); tic = time.time()
        z = first_second_latent(next(Path(args.videos).glob(f"gpu*/120f/{row['scenario_id']}/candidate_{seed:03d}.mp4")), config)
        noises = noises or scenario_noises(row["scenario_id"], z)
        g, m = residuals(transport, z, noises)
        torch.cuda.synchronize(); seconds = time.time() - tic
        np.savez(folder / f"candidate_{seed:03d}.npz", global_=g.numpy(), motion=m.numpy(),
                 t=np.array([transport.ts[0][s].item() for s in STEPS]), steps=np.array(STEPS))
        new = not timing_path.exists()
        with open(timing_path, "a") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["scenario_id", "seed", "seconds"])
            writer.writerow([row["scenario_id"], seed, round(seconds, 2)])
        print(f"{row['scenario_id']} seed {seed}: global {g.mean():.5f} motion {m.mean():.5f} ({seconds:.0f} s)", flush=True)
    del transport
    torch.cuda.empty_cache()
