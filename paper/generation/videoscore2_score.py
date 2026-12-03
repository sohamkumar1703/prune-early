"""VideoScore2 baseline, part 2. Scores the first-second clips made by paper/analysis/videoscore2_extract.py.
Run through paper/generation/run_videoscore2.sh, in the `vs2` environment.

The prompt template and score reading follow the official VideoScore2 inference script. Differences, fixed in
outputs/videoscore2/test_rule.txt: bfloat16, greedy decoding, and 8 frames given directly (1 second at 8 fps).

Writes <out>/<set>_shard<k>.csv (one row per clip, a stopped run resumes) and <out>/<set>_shard<k>.jsonl.
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

parser = argparse.ArgumentParser()
parser.add_argument("--clips", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--sets", default="magi45,magi24b")
parser.add_argument("--shard", type=int, default=0)
parser.add_argument("--of", type=int, default=1)
parser.add_argument("--repo", required=True, help="the cloned TIGER-AI-Lab/VideoScore2 folder")
parser.add_argument("--limit", type=int, default=0, help="only this many clips per set (smoke test)")
args = parser.parse_args()

sys.path.insert(0, args.repo)
import vs2_inference as official                                  # noqa: E402  (its helper functions)

source = (Path(args.repo) / "vs2_inference.py").read_text()
TEMPLATE = Template(re.search(r'VS2_QUERY_TEMPLATE = Template\("""(.*?)"""\)', source, re.DOTALL).group(1))
LABELS = {"visual": "visual quality:", "align": "text-to-video alignment:", "physics": "physical/common-sense consistency:"}
FPS = 8.0

MODEL = "TIGER-Lab/VideoScore2"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda").eval()
processor = AutoProcessor.from_pretrained(MODEL)
tokenizer = processor.tokenizer
digit_ids = [tokenizer.encode(str(s), add_special_tokens=False) for s in range(1, 6)]
assert all(len(d) == 1 for d in digit_ids), digit_ids
digit_ids = [d[0] for d in digit_ids]


def score_clip(frames, prompt):
    messages = [{"role": "user", "content": [{"type": "video"},
                                             {"type": "text", "text": TEMPLATE.substitute(t2v_prompt=prompt)}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    video = torch.from_numpy(frames).permute(0, 3, 1, 2)          # [8, 3, 252, 448]
    inputs = processor(text=[text], videos=[video], fps=FPS, padding=True, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=1024, do_sample=False, output_scores=True,
                             return_dict_in_generate=True)
    gen_ids = out.sequences[0, inputs["input_ids"].shape[1]:].tolist()
    answer = processor.batch_decode(out.sequences[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)[0]
    row = {"n_tokens": len(gen_ids)}
    # The answer ends "(1) visual quality – ...: 3 / (2) text-to-video alignment – ...: 3 / (3) physical/...: 3".
    # Find each score digit after </think>, then the generated token that produced it (by decoded length).
    after = answer.rfind("</think>") + 1
    ends = [len(tokenizer.decode(gen_ids[:i + 1], skip_special_tokens=True, clean_up_tokenization_spaces=False))
            for i in range(len(gen_ids))]
    for key, label in LABELS.items():
        found = re.compile(re.escape(label.rstrip(":")) + r"[^\n]*?:\s*([1-5])", re.IGNORECASE).search(answer, after)
        index = -1
        if found:
            index = next(i for i, e in enumerate(ends) if e > found.start(1))
            if gen_ids[index] not in digit_ids:
                index = -1
        hard = int(found.group(1)) if found else None
        row[key] = hard
        row[f"{key}_soft"] = official.ll_based_soft_score_normed(hard, index, out.scores, tokenizer) if index >= 0 else None
        if index >= 0:
            p = torch.softmax(out.scores[index][0].float(), -1)[digit_ids].cpu().numpy()
            row[f"{key}_expected"] = float((np.arange(1, 6) * p).sum() / p.sum())
        else:
            row[f"{key}_expected"] = None
    return row, answer


out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)
for name in args.sets.split(","):
    index = pd.read_csv(Path(args.clips) / f"{name}.csv")
    frames = np.load(Path(args.clips) / f"{name}.npz")["frames"]
    assert len(frames) == len(index)
    mine = [i for i in range(len(index)) if i % args.of == args.shard]
    if args.limit:
        mine = mine[:args.limit]
    table, texts = out_dir / f"{name}_shard{args.shard}.csv", out_dir / f"{name}_shard{args.shard}.jsonl"
    done = set(pd.read_csv(table)["clip"]) if table.exists() else set()
    print(f"{name}: {len(mine)} clips in this shard, {len(done)} done already", flush=True)
    for i in mine:
        if i in done:
            continue
        start = time.time()
        row, answer = score_clip(frames[i], index.prompt[i])
        row = {"clip": i, "scenario_id": index.scenario_id[i], "run": index.run[i], **row,
               "seconds": round(time.time() - start, 1)}
        new = not table.exists()
        with open(table, "a") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
        with open(texts, "a") as f:
            f.write(json.dumps({"clip": i, "text": answer}) + "\n")
        print(f"{name} {i} {row['scenario_id'][:4]} run {row['run']}: physics {row['physics_expected']} "
              f"({row['n_tokens']} tokens, {row['seconds']} s)", flush=True)
