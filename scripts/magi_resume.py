"""Pause a MAGI-1 run after its first chunks and resume it later, so a kept candidate does not start over.

MAGI-1's own generate_per_chunk() runs a video from start to finish and keeps its progress only in memory.
This module runs the same denoising steps, in the same order, one at a time, so the run can stop between
two steps and continue from there:

    run = Run(model, prefix, caption_embs, emb_masks, seed)
    for latent in run.chunks(stop_after=1):          # the first 1-second chunk
        frames = post_chunk_process(latent, config)
    torch.save(run.state(), "seed_3.pt")             # about 90 MB, then free the GPU
    del run

    run = Run.resume(model, prefix, caption_embs, emb_masks, torch.load("seed_3.pt"))
    for latent in run.chunks(replay=True):           # the first chunk again (no recompute), then every later one
        ...

What is saved and why that is enough:
  - The latents of the whole video (xs): the finished chunk, the chunks that are partly denoised, and the
    noise of the chunks not started yet.
  - How many denoising steps each chunk has had, and the index of the next step.
  - Not the attention cache (KV cache). After the pause, every step reads the cache only for the prefix
    video and for chunks that it rewrites first, so the cache is rebuilt from the prefix on resume. The
    prefix part does not depend on the seed and takes one forward pass.
The finished chunks of the first part are kept in the state too, so chunks(replay=True) returns the whole video.

The resumed video is meant to be identical to an uninterrupted run with the same seed. paper/generation/
stop_test.py --resume checks this by comparing the files with the main run's videos.
Tested with MAGI-1 at commit 0fcefde, 4.5B-distill, one GPU (pipeline parallel size 1).
"""
import hashlib
from collections import Counter

import torch

from inference.common import set_random_seed
from inference.pipeline.video_generate import SampleTransport, extract_feature_for_inference

STATE_VERSION = 1


def inputs_fingerprint(prefix, caption_embs, emb_masks):
    """A short hash of the inputs, so a saved run is never resumed with a different prompt or prefix."""
    h = hashlib.md5()
    for t in (prefix, caption_embs, emb_masks):
        if t is not None:
            h.update(t.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Run:
    """One MAGI-1 generation that can be stepped, paused and resumed."""

    def __init__(self, model, prefix, caption_embs, emb_masks, seed):
        set_random_seed(seed)                       # the same seed gives the same starting noise
        device = f"cuda:{torch.cuda.current_device()}"
        inputs = extract_feature_for_inference(model, prefix, caption_embs, emb_masks)
        self.transport = SampleTransport(model=model, transport_inputs=[inputs], device=device)
        self.seed = seed
        self.fingerprint = inputs_fingerprint(prefix, caption_embs, emb_masks)
        self.next_step = 0                           # index of the next denoising step
        self.total_steps = self.transport.total_forward_step(0)
        self.finished = []                           # latents of the chunks already returned, on the CPU

    @property
    def done(self):
        return self.next_step >= self.total_steps

    def chunks(self, stop_after=None, replay=False):
        """Continue the run and yield each finished chunk's latents (pass them to post_chunk_process).
        With stop_after=n, pause after n new chunks. The run can then be saved, or continued with chunks().
        With replay=True, first yield the chunks finished before the pause, so the caller gets the whole video."""
        t, new = self.transport, 0
        if replay:
            for latent in list(self.finished):
                yield latent.to(t.device)
        while not self.done:
            step = self.next_step
            # the same two calls, in the same order, as SampleTransport.walk() in MAGI-1
            t.forward_velocity(0, step)
            latent, _ = t.integrate_velocity(0, step)
            self.next_step += 1
            if latent is not None:
                self.finished.append(latent.detach().cpu().clone())
                yield latent
                new += 1
                if stop_after is not None and new >= stop_after:
                    return

    def state(self):
        """Everything needed to resume, on the CPU."""
        t = self.transport
        return {"version": STATE_VERSION, "seed": self.seed, "fingerprint": self.fingerprint,
                "next_step": self.next_step, "xs": t.xs[0].detach().cpu().clone(),
                "chunk_denoise_count": dict(t.chunk_denoise_count[0]), "finished": list(self.finished)}

    @classmethod
    def resume(cls, model, prefix, caption_embs, emb_masks, state):
        """Rebuild a paused run from state() with the same model and inputs."""
        if state.get("version") != STATE_VERSION:
            raise ValueError("this state was saved by another version of magi_resume.py")
        run = cls(model, prefix, caption_embs, emb_masks, state["seed"])
        if run.fingerprint != state["fingerprint"]:
            raise ValueError("this state belongs to another prompt or prefix video")
        t = run.transport
        t.xs[0].copy_(state["xs"].to(t.xs[0].device))
        t.chunk_denoise_count[0] = Counter(state["chunk_denoise_count"])
        run.next_step = state["next_step"]
        run.finished = list(state["finished"])
        if run.next_step > 0:
            run._rebuild_prefix_cache()
        return run

    def _rebuild_prefix_cache(self):
        """Fill the attention cache for the prefix video, as MAGI-1 does at the first step of a run."""
        t = self.transport
        inputs = t.transport_inputs[0]
        if inputs.prefix_video is None:
            return
        offset = inputs.prefix_video.size(2) // t.chunk_width
        if offset > 0:
            kwargs = dict(chunk_width=t.chunk_width, fwd_extra_1st_chunk=False, num_steps=inputs.num_steps)
            t.extract_prefix_video_feature(0, inputs.prefix_video, inputs.y, offset, kwargs)
