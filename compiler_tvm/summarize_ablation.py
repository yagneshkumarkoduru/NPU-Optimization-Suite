"""Summarize the analytic-model ablation (v3 vs v3rand, run 20261202-114926-npu-tvm).

  python compiler_tvm/summarize_ablation.py --run results/aws/20261202-114926-npu-tvm \
      --out results/tvm_head_to_head/ablation_v3rand

v3rand keeps the v3 template, padding, packing, trial count and measured local search, but
draws candidates at random and visits them in random order, so the difference isolates the
analytic ranking model. Ratio = v3rand latency / v3 latency (> 1 means the model helps),
per task and search seed, from the final interleaved re-measurement (median of 5 rounds).
"""
import argparse
import glob
import json
import math
import pathlib
import statistics


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    per = {}
    for f in sorted(glob.glob(str(pathlib.Path(args.run) / "ablation_seed*" / "*.json"))):
        r = json.load(open(f))
        ev = r["final_eval"]
        seed = r["settings"]["seed"]
        a = ev["ours_v3"]["median_s"]
        b = ev["ours_v3rand"]["median_s"]
        per.setdefault(r["task"], []).append({
            "seed": seed, "v3_ms": a * 1e3, "v3rand_ms": b * 1e3, "ratio_v3rand_over_v3": b / a,
            "v3_tune_s": r["ours_versions"]["v3"]["tune_s"], "v3rand_tune_s": r["ours_versions"]["v3rand"]["tune_s"],
            "correct": ev["ours_v3"]["correct"] and ev["ours_v3rand"]["correct"]})
    rows = []
    for t, xs in per.items():
        rat = [x["ratio_v3rand_over_v3"] for x in xs]
        rows.append({"task": t, "seeds": len(xs), "geomean_ratio": gmean(rat), "min_ratio": min(rat),
                     "max_ratio": max(rat), "per_seed": xs})
    seed_gm = {}
    for s in sorted({x["seed"] for xs in per.values() for x in xs}):
        seed_gm[s] = gmean([x["ratio_v3rand_over_v3"] for xs in per.values() for x in xs if x["seed"] == s])
    allr = [x["ratio_v3rand_over_v3"] for xs in per.values() for x in xs]
    summ = {"tasks": len(rows), "runs": len(allr),
            "geomean_ratio_v3rand_over_v3": gmean(allr),
            "per_seed_geomean": seed_gm,
            "seed_geomean_std": statistics.stdev(seed_gm.values()) if len(seed_gm) > 1 else None,
            "task_runs_where_model_helps": sum(x > 1.0 for x in allr),
            "task_runs_where_random_better": sum(x < 1.0 for x in allr),
            "all_correct": all(x["correct"] for xs in per.values() for x in xs)}
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"label": "MEASURED", "summary": summ, "rows": rows}, indent=1))
    lines = ["| Task | v3 ms (mean of seeds) | v3rand ms (mean of seeds) | v3rand / v3, geomean [min, max] over seeds |",
             "|---|---|---|---|"]
    for r in rows:
        v3 = statistics.fmean(x["v3_ms"] for x in r["per_seed"])
        vr = statistics.fmean(x["v3rand_ms"] for x in r["per_seed"])
        lines.append(f"| {r['task']} | {v3:.4f} | {vr:.4f} | {r['geomean_ratio']:.3f} [{r['min_ratio']:.3f}, {r['max_ratio']:.3f}] |")
    lines.append("")
    lines.append(f"Geomean v3rand/v3 over {summ['runs']} task-seed runs: {summ['geomean_ratio_v3rand_over_v3']:.3f} "
                 f"(per-seed geomeans {', '.join(f'{v:.3f}' for v in seed_gm.values())}); model better in "
                 f"{summ['task_runs_where_model_helps']}, random better in {summ['task_runs_where_random_better']}.")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
