"""Results of the real stopping test (paper/generation/run_stop_test.sh). The GPU time actually spent when 7 of 8
runs are stopped after their first second, the judge included, against finishing all 8.

    python analysis/stop_test_results.py outputs/stop_test                 # kept seed restarted
    python analysis/stop_test_results.py outputs/stop_test_resume          # kept seed resumed (RESUME=1)

All times are wall clock on one GPU, from stop_test.csv. The "all 8 finished" baseline is 8 times the kept seed's
full run. In a restart run that full run is timed in the same session, and its first second is paid twice, so
"with resume" subtracts the repeated first second. A resume run never times a full run, so its baseline is the
restart run's full time for the same scenario (outputs/stop_test), or the main-run mean if there is none.
Writes <folder>/stop_test_results.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
folder = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "outputs/stop_test")
found = sorted(folder.rglob("stop_test.csv"))
if not found:
    sys.exit(f"no stop_test.csv under {folder}. Run paper/generation/run_stop_test.sh first.")
rows = pd.concat([pd.read_csv(p) for p in found], ignore_index=True)
main = ROOT / "outputs/magi_4.5B/distill_4.5B_main"
judge_main = pd.read_csv(main / "judge_scores.csv", index_col=0)
true = pd.read_csv(main / "per_video_scores.csv", index_col=0)
MAIN_FULL = 39.9 * 60
restart_full = {}
for p in sorted((ROOT / "outputs/stop_test").rglob("stop_test.csv")):
    restart_full.update(pd.read_csv(p).set_index("scenario_id").kept_full_seconds.dropna().to_dict())

lines, table = [], []
for _, r in rows.iterrows():
    seeds = [int(s) for s in str(r.seeds).split("/")]
    first = np.array([float(x) for x in str(r.first_second_seconds).split("/")])
    judge, kept = r.judge_seconds_wall, int(r.kept_seed)
    resumed = r.get("mode") == "resume"
    if resumed:                                           # the kept seed continued from its state at 1 s
        full = restart_full.get(r.scenario_id, MAIN_FULL)
        spent = resume = first.sum() + judge + r.kept_resume_seconds
    else:                                                 # the kept seed ran again from the start
        full = r.kept_full_seconds
        spent = first.sum() + judge + full
        resume = spent - r.kept_first_chunk_seconds
    all8 = len(seeds) * full
    main_pick = int(judge_main.loc[r.scenario_id, [str(s) for s in seeds]].astype(float).values.argmax()) \
        if r.scenario_id in judge_main.index else None
    score = true.loc[r.scenario_id, str(kept)] if r.scenario_id in true.index else np.nan
    table.append(dict(scenario=r.scenario_id[:4], all8=all8, spent=spent, resume=resume, judge=judge,
                      first_mean=first.mean(), full=full))
    lines.append(f"{r.scenario_id}: kept seed {kept} (main-run judge picked {main_pick}), Physics-IQ {score:.1f}, "
                 f"same video as the main run: {r.same_as_main_run}")
    lines.append(f"    8 first seconds {first.sum() / 60:6.1f} min (each {first.mean() / 60:.1f}), judge {judge:.1f} s, "
                 + (f"kept run resumed in {r.kept_resume_seconds / 60:.1f} min (full run {full / 60:.1f})" if resumed
                    else f"kept run restarted, {full / 60:.1f} min"))
    lines.append(f"    spent {spent / 60:6.1f} min, all 8 finished {all8 / 60:6.1f} min, saved {1 - spent / all8:.1%} "
                 f"(with resume {1 - resume / all8:.1%}, against the main-run mean {1 - spent / (len(seeds) * MAIN_FULL):.1%})")

t = pd.DataFrame(table)
lines += ["",
          f"All {len(t)} scenarios, {t.spent.sum() / 3600:.2f} A100-hours spent against {t.all8.sum() / 3600:.2f} for all 8 finished.",
          f"Observed saving {1 - t.spent.sum() / t.all8.sum():.1%}, "
          + ("resuming the kept run from its state at 1 s." if "mode" in rows and (rows["mode"] == "resume").all()
             else "finishing the kept run from the start."),
          f"With resume (first second of the kept run not repeated) {1 - t.resume.sum() / t.all8.sum():.1%}. Report projects 48%.",
          f"Judge {t.judge.mean():.1f} s per scenario on average, {t.judge.sum() / t.spent.sum():.3%} of the time spent.",
          f"First second {t.first_mean.mean() / 60:.1f} min and full run {t.full.mean() / 60:.1f} min on average "
          f"(main-run logs, 18.0 and 39.9 min)."]
(folder / "stop_test_results.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
