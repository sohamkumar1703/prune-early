"""The TRAJAN baseline. Average Jaccard of reconstructed point tracks for the first generated second of each video.
Run through paper/generation/run_trajan.sh, in the `trajan` environment. The preprocessing is taken unchanged from
TAPNet's trajan_demo notebook.

    python generation/trajan_score.py 24b      # MAGI-1 24B, 198 scenarios x 16
    python generation/trajan_score.py 45b      # MAGI-1 4.5B center, 66 scenarios x 16
    python generation/trajan_score.py test     # time one video

Adds rows to outputs/trajan/trajan_<set>.csv. Videos already scored are skipped.
"""
import csv
import os
import dataclasses  # noqa: F401  (used by the notebook's preprocessor)
import json
import sys
import time
from pathlib import Path

import cv2
import einops
import jax
import numpy as np

P = Path(__file__).resolve().parents[1]
TAPNET = P.parent / "external" / "tapnet"
sys.path.insert(0, str(TAPNET))
from tapnet.models import tapir_model           # noqa: E402
from tapnet.trajan import track_autoencoder      # noqa: E402
from tapnet.utils import model_utils, transforms  # noqa: E402

SIZE, N_POINTS, N_SUPPORT, N_TARGET, CHUNK = 256, 4096, 2048, 2048, 32
CALL = int(os.environ.get("CALL", 32))   # points per jitted call; tracks are per point, so this only changes speed
OUT = Path(os.environ.get("OUT_DIR", P / "outputs" / "trajan"))

# compute_tapvid_metrics only (the rest of that file needs TensorFlow), taken verbatim from tapnet
_src = (TAPNET / "tapnet/tapvid/evaluation_datasets.py").read_text().split("\n")
_metric = "\n".join(_src[47:194])
assert _metric.startswith("def compute_tapvid_metrics(")
from typing import Mapping  # noqa: E402,F401
evaluation_datasets = type("m", (), {})()
_ns = {"np": np, "Mapping": Mapping}
exec(_metric, _ns)
evaluation_datasets.compute_tapvid_metrics = _ns["compute_tapvid_metrics"]

notebook = json.load(open(TAPNET / "colabs" / "trajan_demo.ipynb"))
cell = next("".join(c["source"]) for c in notebook["cells"] if "class ProcessTracksForTrackAutoencoder" in "".join(c["source"]))
exec(cell)   # defines ProcessTracksForTrackAutoencoder

ckpt = np.load(TAPNET / "checkpoints" / "bootstapir_checkpoint_v2.npy", allow_pickle=True).item()
tapir = tapir_model.ParameterizedTAPIR(ckpt["params"], ckpt["state"], tapir_kwargs=dict(
    bilinear_interp_with_depthwise_conv=False, pyramid_level=1, extra_convs=True, softmax_temperature=10.0))


def recover_tree(flat):
    tree = {}
    for key, value in flat.items():
        node = tree
        for part in key.split("/")[:-1]:
            node = node.setdefault(part, {})
        node[key.split("/")[-1]] = value
    return tree


trajan_params = recover_tree(dict(np.load(TAPNET / "checkpoints" / "track_autoencoder_ckpt.npz", allow_pickle=False)))
model = track_autoencoder.TrackAutoEncoder(decoder_scan_chunk_size=32)
forward = jax.jit(lambda params, inputs: model.apply({"params": params}, inputs))
preprocessor = ProcessTracksForTrackAutoencoder(num_support_tracks=N_SUPPORT, num_target_tracks=N_TARGET,  # noqa: F821
                                                video_key="video", before_boundary=True)


@jax.jit
def track_chunk(frames, feature_grids, query_points):
    out = tapir(video=frames, query_points=query_points[None], is_training=False, query_chunk_size=CHUNK,
                feature_grids=feature_grids)
    return out["tracks"][0], model_utils.postprocess_occlusions(out["occlusion"], out["expected_dist"])[0]


def first_second(path):
    cap = cv2.VideoCapture(str(path))
    n = int(round(cap.get(cv2.CAP_PROP_FPS) or 24))
    frames = []
    while len(frames) < n:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    return np.stack(frames)


def score(path):
    video = first_second(path)
    np.random.seed(0)
    frames = model_utils.preprocess_frames(video[None])
    grids = tapir.get_feature_grids(frames, is_training=False)
    queries = np.concatenate([np.random.randint(0, len(video), (N_POINTS, 1)), np.random.randint(0, SIZE, (N_POINTS, 1)),
                              np.random.randint(0, SIZE, (N_POINTS, 1))], -1).astype(np.float32)
    parts = [track_chunk(frames, grids, queries[i:i + CALL]) for i in range(0, N_POINTS, CALL)]
    tracks = np.concatenate([np.asarray(t) for t, _ in parts])
    visibles = np.concatenate([np.asarray(v) for _, v in parts])
    batch = {"video": video,
             "tracks": einops.rearrange(transforms.convert_grid_coordinates(tracks + 0.5, (SIZE, SIZE), (1, 1)), "q t c -> t q c"),
             "visible": einops.rearrange(visibles, "q t -> t q")}
    batch = preprocessor.random_map(batch)
    batch.pop("tracks", None)
    outputs = forward(trajan_params, batch)
    rec_tracks = transforms.convert_grid_coordinates(outputs.tracks[0], (1, 1), (SIZE, SIZE))
    target = transforms.convert_grid_coordinates(batch["target_points"][0], (1, 1), (SIZE, SIZE))
    rec_visible = model_utils.postprocess_occlusions(outputs.visible_logits, outputs.certain_logits)
    n = len(video)
    metrics = evaluation_datasets.compute_tapvid_metrics(
        query_points=np.zeros((rec_visible.shape[0], batch["target_tracks_visible"].shape[1], 1)),
        gt_occluded=1 - batch["target_tracks_visible"][..., :n, 0], gt_tracks=target[None, ..., :n, :],
        pred_occluded=rec_visible[..., :n, 0], pred_tracks=rec_tracks[..., :n, :],
        query_mode="strided", get_trackwise_metrics=False)
    return float(np.mean([metrics[f"jaccard_{d}"] for d in (1, 2, 4, 8, 16)])), float(metrics["occlusion_accuracy"].mean())


def videos_for(which):
    if which == "24b":
        root = Path(os.environ.get("ROOT_24B", P / "data/geophys-candidates/videos/candidates"))
        found = sorted(root.glob("*/candidate_*.mp4"))
        assert len(found) == 198 * 16, len(found)
    else:
        roots = os.environ.get("ROOTS_45B", str(P / "data/videos/distill_4.5B_16seeds")).split(":")
        found = sorted({p for r in roots for p in Path(r).glob("*/120f/*/candidate_*.mp4")
                        if "perspective-center" in p.parent.name and int(p.stem.split("_")[1]) < 16},
                       key=lambda p: (p.parent.name, p.stem))
        assert len(found) == 66 * 16, len(found)
    return [(p.parent.name, int(p.stem.split("_")[1]), p) for p in found]


if __name__ == "__main__":
    which = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    todo = videos_for("45b" if which == "test" else which)
    if which == "test":
        for _ in range(2):
            start = time.time()
            print(score(todo[0][2]), f"{time.time() - start:.1f} s", flush=True)
        sys.exit()
    shard = int(sys.argv[sys.argv.index("--shard") + 1]) if "--shard" in sys.argv else 0
    of = int(sys.argv[sys.argv.index("--of") + 1]) if "--of" in sys.argv else 1
    todo = todo[shard::of]
    out = OUT / (f"trajan_{which}.csv" if of == 1 else f"trajan_{which}_shard{shard}of{of}.csv")
    done = set()
    if out.exists():
        done = {(r["scenario"], int(r["seed"])) for r in csv.DictReader(open(out))}
    else:
        out.write_text("scenario,seed,aj,occlusion_accuracy\n")
    todo = [t for t in todo if (t[0], t[1]) not in done]
    print(f"{len(todo)} videos to score", flush=True)
    start = time.time()
    for i, (scenario, seed, path) in enumerate(todo):
        aj, oa = score(path)
        with open(out, "a") as f:
            f.write(f"{scenario},{seed},{aj:.6f},{oa:.6f}\n")
        if i % 25 == 0:
            print(f"{i + 1}/{len(todo)}  {(time.time() - start) / (i + 1):.1f} s/video", flush=True)
