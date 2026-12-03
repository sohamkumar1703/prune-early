"""Causal speed-normalised per-patch signals at 1 s: each patch's steps are divided by its mean
speed over the FIRST second only (GeoPhys's released 'spd' divides by the whole-video mean)."""
import sys
import numpy as np, pandas as pd

P = ""
sys.path.insert(0, P + "external/GeoPhys")
from geophys import members as gm
from geophys.signals import token_signals, token_reduce
from geophys.ensemble import z_mad

STORES = P + "data/geophys-features/readout"
SC = list(pd.read_csv(P + "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv").scenario_id)
idx = {s: i for i, s in enumerate(SC)}
frames = 12
pool = {}
for backbone in ("dinov2", "dinov3", "cornet", "vonenet"):
    for prep in ("direct", "hf"):
        tables = {}
        for half in ("v2v", "v2v16"):
            store = gm.open_store(half, backbone, prep, STORES)
            steps = store.tokens("raw")
            if steps is None:
                break
            sq = np.array(steps[0][:, 0, :, :frames - 1], np.float32)
            dot = np.array(steps[1][:, 0, :, :frames - 2], np.float32)
            sq[sq == 0] = np.nan
            dot[np.isnan(sq[..., :-1])] = np.nan
            mu = np.nanmean(np.sqrt(np.clip(sq, 0, None)), -1, keepdims=True) + 1e-8   # first second only
            sq, dot = sq / mu ** 2, dot / mu ** 2
            for sig, per in token_signals(sq, dot).items():
                for summ, vals in token_reduce(per).items():
                    t = tables.setdefault(f"{backbone} {prep} patch-spdc {sig} {summ}", np.full((198, 16), np.nan))
                    for e in store.meta["index"]:
                        t[idx[e["scen"]], e["cand"]] = vals[e["vi"]]
        for n, t in tables.items():
            if np.isfinite(t).mean() > 0.9:
                pool[n] = np.nan_to_num(z_mad(t))
        print(backbone, prep, len(pool), flush=True)
np.savez(sys.argv[1], **{k.replace(" ", "__"): v for k, v in pool.items()})
print("saved", len(pool))
