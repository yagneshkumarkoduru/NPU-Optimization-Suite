"""Tuning cost to reach the analytic schedule: how many MetaSchedule trials (and seconds) are needed
to match the latency of analytic v3, and what v3 gives at MetaSchedule's first-batch time.

  python compiler_tvm/time_to_match.py --runs results/aws/<run>/tvm ... --out results/tvm_head_to_head/time_to_match_set3 \
      [--dev-tasks vit_qk_12x197x197x64] [--version v3]

All latencies are the final interleaved re-measurements of run_task.py (same process, same rounds),
taken for MetaSchedule at its trial snapshots 32, 64, ..., 2000. The time of snapshot k is the
elapsed tuning time recorded with trial k in trials.jsonl. "Matched at k" means the MetaSchedule
schedule at snapshot k is at least as fast as the analytic schedule; the true crossing lies between
the previous snapshot and k. Label: MEASURED.
"""
import argparse
import glob
import json
import math
import pathlib
import statistics

SNAPS = [32, 64, 128, 256, 512, 1000, 2000]


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev-tasks", default="")
    ap.add_argument("--version", default="v3")
    a = ap.parse_args()
    dev = set(t for t in a.dev_tasks.split(",") if t)
    key = {"v1": "ours", "v2": "ours_v2", "v3": "ours_v3"}[a.version]
    rows = []
    for d in a.runs:
        for f in sorted(glob.glob(str(pathlib.Path(d) / "*.json"))):
            r = json.load(open(f))
            ev = r.get("final_eval")
            if not ev or key not in ev:
                continue
            ours = ev[key]["median_s"]
            tune = r["ours_versions"][a.version]["tune_s"] if a.version in r.get("ours_versions", {}) else r["ours"]["tune_s"]
            for s in sorted(r["metaschedule"]):
                tl = pathlib.Path(f).parent / "ms" / r["task"] / s / "trials.jsonl"
                tt = {}
                if tl.exists():
                    for ln in open(tl):
                        x = json.loads(ln)
                        tt[x["trial"]] = x["t"]
                match_k = match_t = None
                kmax = r["metaschedule"][s].get("trials_run") or 2000
                for k in [k for k in SNAPS if k <= kmax]:
                    e = ev.get(f"ms_{s}_trials_{k}")
                    if e and e["median_s"] <= ours:
                        match_k, match_t = k, tt.get(k)
                        break
                ms64 = ev.get(f"ms_{s}_trials_64", {}).get("median_s")
                rows.append({"task": r["task"], "seed": s, "dev_task": r["task"] in dev, "ours_ms": ours * 1e3,
                             "ours_tune_s": tune, "ms_final_ms": ev[f"ms_{s}_final"]["median_s"] * 1e3,
                             "ms_tune_s": r["metaschedule"][s]["tune_s"], "ms_first_batch_s": r["metaschedule"][s]["first_batch_s"],
                             "ms64_ms": ms64 * 1e3 if ms64 else None,
                             "ours_speedup_vs_ms64": (ms64 / ours) if ms64 else None,
                             "ms_trials_run": kmax, "match_trials": match_k, "match_time_s": match_t,
                             "match_time_ratio": (match_t / tune) if match_t else None})
    held = [x for x in rows if not x["dev_task"]]
    matched = [x for x in held if x["match_trials"]]
    summ = {"version": a.version, "task_seed_runs": len(held), "tasks": len({x["task"] for x in held}),
            "ms_matched_within_trials_run": len(matched),
            "ms_not_matched_within_trials_run": len(held) - len(matched),
            "median_match_trials": statistics.median([x["match_trials"] for x in matched]) if matched else None,
            "median_match_time_s": statistics.median([x["match_time_s"] for x in matched if x["match_time_s"]]) if matched else None,
            "median_ours_tune_s": statistics.median([x["ours_tune_s"] for x in held]),
            "geomean_match_time_ratio_over_matched": gmean([x["match_time_ratio"] for x in matched if x["match_time_ratio"]]) if matched else None,
            "geomean_ours_speedup_vs_ms_first_batch": gmean([x["ours_speedup_vs_ms64"] for x in held if x["ours_speedup_vs_ms64"]]),
            "median_ms_first_batch_s": statistics.median([x["ms_first_batch_s"] for x in held])}
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"label": "MEASURED", "summary": summ, "rows": rows}, indent=1))
    L = ["| Task | MS seed | Ours ms (tune s) | MS @64 trials ms | MS final ms | MS matches ours at trials (s) |", "|---|---|---|---|---|---|"]
    for x in rows:
        m = f"{x['match_trials']} ({x['match_time_s']:.0f})" if x["match_trials"] and x["match_time_s"] else (f"not within {x['ms_trials_run']}" if not x["match_trials"] else str(x["match_trials"]))
        L.append(f"| {x['task']}{' (dev)' if x['dev_task'] else ''} | {x['seed']} | {x['ours_ms']:.4f} ({x['ours_tune_s']:.0f}) | "
                 f"{x['ms64_ms']:.4f} | {x['ms_final_ms']:.4f} | {m} |")
    L += ["", "```", json.dumps(summ, indent=1), "```"]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
