"""Summarize the analytic v1/v2/v3 runs against tuned MetaSchedule (sets 1-3).

  python compiler_tvm/summarize_v3.py --runs results/aws/<run>/tvm ... --out results/tvm_head_to_head/<name> \
      [--dev-tasks task1,task2]

Works for both run kinds produced by run_task.py:
  * full runs (MetaSchedule tuned in the same run, final_eval has "ours", "ours_v2", "ours_v3"),
  * reuse runs (MS_TRIALS=0: stored MetaSchedule databases re-measured next to v2/v3).
Latencies are the final interleaved re-measurements (median over rounds) taken in one
process. Ratios > 1 mean the analytic schedule is faster than MetaSchedule.
Tasks listed in --dev-tasks were looked at while developing the version being evaluated
and are excluded from the held-out geomean (they are still listed).
"""
import argparse
import glob
import json
import math
import pathlib
import statistics


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def gsd(xs):
    """Geometric standard deviation factor of a list of positive ratios."""
    xs = [x for x in xs if x and x > 0]
    if len(xs) < 2:
        return None
    lg = [math.log(x) for x in xs]
    return math.exp(statistics.stdev(lg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev-tasks", default="")
    args = ap.parse_args()
    dev = {t for t in args.dev_tasks.split(",") if t}
    rows = []
    for d in args.runs:
        for f in sorted(glob.glob(str(pathlib.Path(d) / "*.json"))):
            r = json.load(open(f))
            ev = r.get("final_eval")
            if not ev:
                continue
            seeds = sorted(r.get("metaschedule", {}))
            ms_final = [ev[f"ms_{s}_final"]["median_s"] for s in seeds if f"ms_{s}_final" in ev]
            if not ms_final:
                continue
            ms_mean = statistics.fmean(ms_final)
            ms_best = min(ms_final)
            row = {"task": r["task"], "group": r.get("group"), "dev_task": r["task"] in dev,
                   "ms_final_ms_per_seed": [x * 1e3 for x in ms_final],
                   "ms_final_ms_mean": ms_mean * 1e3, "ms_final_ms_best": ms_best * 1e3,
                   "all_outputs_correct": all(v.get("correct", False) for v in ev.values()),
                   "source": f.replace("\\", "/")}
            ms_tune = [r["metaschedule"][s].get("tune_s") for s in seeds if r["metaschedule"][s].get("tune_s")]
            row["ms_tune_s_mean"] = statistics.fmean(ms_tune) if ms_tune else None
            for s in seeds:
                k = f"ms_{s}_trials_64"
                if k in ev:
                    row.setdefault("ms_64_ms", []).append(ev[k]["median_s"] * 1e3)
            for key, ver in (("ours", "v1"), ("ours_v2", "v2"), ("ours_v3", "v3")):
                if key not in ev:
                    continue
                lat = ev[key]["median_s"]
                tune = None
                if ver in r.get("ours_versions", {}):
                    tune = r["ours_versions"][ver].get("tune_s")
                elif ver == "v1" and "ours" in r:
                    tune = r["ours"].get("tune_s")
                row[f"{ver}_ms"] = lat * 1e3
                row[f"{ver}_tune_s"] = tune
                row[f"{ver}_vs_ms_mean"] = ms_mean / lat
                row[f"{ver}_vs_ms_best"] = ms_best / lat
                if row.get("ms_64_ms"):
                    row[f"{ver}_vs_ms_64"] = statistics.fmean(row["ms_64_ms"]) / (lat * 1e3)
                if tune and row["ms_tune_s_mean"]:
                    row[f"{ver}_tuning_time_ratio"] = row["ms_tune_s_mean"] / tune
            rows.append(row)
    held = [r for r in rows if not r["dev_task"]]
    summ = {"tasks": len(rows), "held_out_tasks": len(held), "dev_tasks": sorted(dev),
            "all_correct": all(r["all_outputs_correct"] for r in rows)}
    for ver in ("v1", "v2", "v3"):
        for name, sel in (("held_out", held), ("all", rows)):
            xs = [r[f"{ver}_vs_ms_mean"] for r in sel if f"{ver}_vs_ms_mean" in r]
            if not xs:
                continue
            summ[f"{ver}_{name}_n"] = len(xs)
            summ[f"{ver}_{name}_geomean_vs_ms_mean"] = gmean(xs)
            summ[f"{ver}_{name}_gsd_vs_ms_mean"] = gsd(xs)
            summ[f"{ver}_{name}_geomean_vs_ms_best_seed"] = gmean(
                [r[f"{ver}_vs_ms_best"] for r in sel if f"{ver}_vs_ms_best" in r])
            summ[f"{ver}_{name}_wins_vs_ms_mean"] = sum(x > 1.0 for x in xs)
            summ[f"{ver}_{name}_min_vs_ms_mean"] = min(xs)
            v64 = [r[f"{ver}_vs_ms_64"] for r in sel if f"{ver}_vs_ms_64" in r]
            if v64:
                summ[f"{ver}_{name}_geomean_vs_ms_64"] = gmean(v64)
            tt = [r[f"{ver}_tuning_time_ratio"] for r in sel if f"{ver}_tuning_time_ratio" in r]
            if tt:
                summ[f"{ver}_{name}_geomean_tuning_time_ratio"] = gmean(tt)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"label": "MEASURED", "summary": summ, "rows": rows}, indent=1))
    vers = [v for v in ("v1", "v2", "v3") if any(f"{v}_ms" in r for r in rows)]
    head = "| Task | MS-2000 final ms, mean of 3 seeds [best] | " + " | ".join(
        f"{v} ms (ratio vs MS mean)" for v in vers) + " |"
    lines = [head, "|" + "---|" * (2 + len(vers))]
    for r in rows:
        tag = " (dev)" if r["dev_task"] else ""
        cells = []
        for v in vers:
            cells.append(f"{r[f'{v}_ms']:.4f} ({r[f'{v}_vs_ms_mean']:.3f}x)" if f"{v}_ms" in r else "-")
        lines.append(f"| {r['task']}{tag} | {r['ms_final_ms_mean']:.4f} [{r['ms_final_ms_best']:.4f}] | "
                     + " | ".join(cells) + " |")
    lines.append("")
    for v in vers:
        if f"{v}_held_out_geomean_vs_ms_mean" in summ:
            lines.append(f"- {v}, held out (n={summ[f'{v}_held_out_n']}): geomean {summ[f'{v}_held_out_geomean_vs_ms_mean']:.3f}x "
                         f"vs MS mean, {summ[f'{v}_held_out_geomean_vs_ms_best_seed']:.3f}x vs best MS seed, "
                         f"wins {summ[f'{v}_held_out_wins_vs_ms_mean']}, worst {summ[f'{v}_held_out_min_vs_ms_mean']:.3f}x")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
