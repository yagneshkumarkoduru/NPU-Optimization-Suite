"""Summarize run_task.py outputs into one JSON + Markdown table.

  python compiler_tvm/summarize.py --runs results/aws/<run1>/tvm results/aws/<run2>/tvm --out results/tvm_head_to_head

Latencies are the final interleaved re-measurements (median over rounds). MetaSchedule
numbers are given per seed and as the mean over seeds; "best seed" is reported too.
Ratios > 1 mean ours is faster. bert_qkvo and r50_c3 were used during development
(pilot) and are flagged; the held-out geomean excludes them.
"""
import argparse
import glob
import json
import math
import pathlib
import statistics

DEV_TASKS = {"bert_qkvo_128x768x768", "r50_c3_3x3_28x128"}


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for d in args.runs:
        for f in sorted(glob.glob(str(pathlib.Path(d) / "*.json"))):
            r = json.load(open(f))
            ev = r["final_eval"]
            seeds = sorted(r["metaschedule"])
            ms_final = [ev[f"ms_{s}_final"]["median_s"] for s in seeds if f"ms_{s}_final" in ev]
            ms_64 = [ev[f"ms_{s}_trials_64"]["median_s"] for s in seeds if f"ms_{s}_trials_64" in ev]
            ms_1000 = [ev[f"ms_{s}_trials_1000"]["median_s"] for s in seeds if f"ms_{s}_trials_1000" in ev]
            ms_tune = [r["metaschedule"][s]["tune_s"] for s in seeds]
            ms_trials = [r["metaschedule"][s]["trials_run"] for s in seeds]
            ours = ev["ours"]["median_s"]
            correct = all(v["correct"] for v in ev.values())
            row = {"task": r["task"], "group": r["group"], "dev_task": r["task"] in DEV_TASKS,
                   "gflop": r["flops"] / 1e9, "ours_ms": ours * 1e3, "ours_gflops": ev["ours"]["gflops"],
                   "ours_tune_s": r["ours"]["tune_s"], "ours_trials": len(r["ours"]["trials"]),
                   "ms_final_ms_per_seed": [x * 1e3 for x in ms_final],
                   "ms_final_ms_mean": statistics.fmean(ms_final) * 1e3 if ms_final else None,
                   "ms_final_ms_best": min(ms_final) * 1e3 if ms_final else None,
                   "ms_64_ms_mean": statistics.fmean(ms_64) * 1e3 if ms_64 else None,
                   "ms_1000_ms_mean": statistics.fmean(ms_1000) * 1e3 if ms_1000 else None,
                   "ms_tune_s_mean": statistics.fmean(ms_tune), "ms_trials": ms_trials,
                   "all_outputs_correct": correct, "source": f}
            row["speedup_vs_ms_mean"] = row["ms_final_ms_mean"] / row["ours_ms"] if ms_final else None
            row["speedup_vs_ms_best_seed"] = row["ms_final_ms_best"] / row["ours_ms"] if ms_final else None
            row["speedup_vs_ms_64"] = row["ms_64_ms_mean"] / row["ours_ms"] if ms_64 else None
            row["tuning_time_ratio"] = row["ms_tune_s_mean"] / row["ours_tune_s"]
            if "ours_v2" in ev:
                row["ours_v2_ms"] = ev["ours_v2"]["median_s"] * 1e3
                row["ours_v2_tune_s"] = r["ours_versions"]["v2"]["tune_s"]
                row["v2_speedup_vs_ms_mean"] = row["ms_final_ms_mean"] / row["ours_v2_ms"]
                row["v2_speedup_vs_ms_best_seed"] = row["ms_final_ms_best"] / row["ours_v2_ms"]
                row["v2_speedup_vs_ms_64"] = row["ms_64_ms_mean"] / row["ours_v2_ms"]
            rows.append(row)
    held = [r for r in rows if not r["dev_task"]]
    summ = {
        "tasks": len(rows), "held_out_tasks": len(held),
        "geomean_speedup_vs_ms_mean_all": gmean([r["speedup_vs_ms_mean"] for r in rows]),
        "geomean_speedup_vs_ms_mean_held_out": gmean([r["speedup_vs_ms_mean"] for r in held]),
        "geomean_speedup_vs_ms_best_seed_held_out": gmean([r["speedup_vs_ms_best_seed"] for r in held]),
        "geomean_speedup_vs_ms_64_held_out": gmean([r["speedup_vs_ms_64"] for r in held]),
        "geomean_tuning_time_ratio": gmean([r["tuning_time_ratio"] for r in rows]),
        "wins_vs_ms_mean_held_out": sum(1 for r in held if r["speedup_vs_ms_mean"] and r["speedup_vs_ms_mean"] > 1.0),
        "wins_vs_ms_best_seed_held_out": sum(1 for r in held if r["speedup_vs_ms_best_seed"]
                                             and r["speedup_vs_ms_best_seed"] > 1.0),
        "all_correct": all(r["all_outputs_correct"] for r in rows),
    }
    v2 = [r for r in held if "ours_v2_ms" in r]
    if v2:
        summ.update({
            "v2_geomean_speedup_vs_ms_mean_held_out": gmean([r["v2_speedup_vs_ms_mean"] for r in v2]),
            "v2_geomean_speedup_vs_ms_best_seed_held_out": gmean([r["v2_speedup_vs_ms_best_seed"] for r in v2]),
            "v2_geomean_speedup_vs_ms_64_held_out": gmean([r["v2_speedup_vs_ms_64"] for r in v2]),
            "v2_wins_vs_ms_mean_held_out": sum(r["v2_speedup_vs_ms_mean"] > 1.0 for r in v2),
            "v2_geomean_tuning_time_ratio": gmean([r["ms_tune_s_mean"] / r["ours_v2_tune_s"] for r in v2])})
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"label": "MEASURED", "summary": summ, "rows": rows}, indent=1))
    lines = ["| Task | Ours ms (tune s) | MetaSchedule final ms, mean of seeds [best] (tune s) | MS 64 trials ms | Ours speedup vs MS mean [best seed] |",
             "|---|---|---|---|---|"]
    for r in rows:
        tag = " (dev)" if r["dev_task"] else ""
        lines.append(f"| {r['task']}{tag} | {r['ours_ms']:.4f} ({r['ours_tune_s']:.0f}) | "
                     f"{r['ms_final_ms_mean']:.4f} [{r['ms_final_ms_best']:.4f}] ({r['ms_tune_s_mean']:.0f}) | "
                     f"{r['ms_64_ms_mean']:.4f} | {r['speedup_vs_ms_mean']:.3f}x [{r['speedup_vs_ms_best_seed']:.3f}x] |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
