"""Configuration selection on synthetic validation graphs (G-set is never used here).

Score of a run = cut / ref(graph), ref = best cut found on that graph by any run of
any configuration. Each configuration's score is the mean over graphs and seeds.
The best SB-alone and the best SB+tabu configuration are selected by mean score
(ties broken by mean time to reach ref).

  python benchmarks/sb_validation.py --budget 5 --seeds 0-2
"""
import argparse
import json
import pathlib
import platform
import subprocess
import sys
import statistics
from datetime import datetime, timezone

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import torch  # noqa: E402

from ising_gpu import solve  # noqa: E402
from ising_gpu import configs  # noqa: E402
from ising_gpu.synth import validation_set, validation_set_large  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--configs", nargs="*", default=list(configs.CONFIGS))
    ap.add_argument("--out", default=str(_ROOT / "results" / "gset_validation" / "validation.json"))
    ap.add_argument("--large", action="store_true", help="use the large-graph validation set (n 5000-14000)")
    args = ap.parse_args()
    a, b = map(int, args.seeds.split("-"))
    seeds = list(range(a, b + 1))
    graphs = validation_set_large() if args.large else validation_set()
    torch.zeros(1, device="cuda").sum().item()
    runs = []
    jl = pathlib.Path(args.out).with_suffix(".runs.jsonl")
    jl.parent.mkdir(parents=True, exist_ok=True)
    if jl.exists():  # resumable
        runs = [json.loads(x) for x in jl.read_text().splitlines() if x.strip()]
    done = {(r["graph"], r["config"], r["seed"]) for r in runs}
    for g in graphs:
        for name in args.configs:
            cfg = configs.get(name)
            new = []
            for s in seeds:
                if (g.name, name, 10_000 + s) in done:
                    continue
                r = solve(g, args.budget, 10_000 + s, cfg)
                assert abs(r["verified_cut"] - r["best_cut"]) < 1e-6
                row = {"graph": g.name, "n": g.n, "m": g.m, "config": name, "seed": 10_000 + s,
                       "best_cut": r["verified_cut"], "trajectory": r["trajectory"], "rounds": r["rounds"],
                       "wall_s": r["wall_s"], "free_frac_mean": r.get("free_frac_mean")}
                runs.append(row)
                new.append(row["best_cut"])
                with jl.open("a") as f:
                    f.write(json.dumps(row) + "\n")
            if new:
                print(g.name, name, new, flush=True)
    runs = [r for r in runs if r["config"] in args.configs]
    ref = {}
    for r in runs:
        ref[r["graph"]] = max(ref.get(r["graph"], -1e18), r["best_cut"])
    summary = {}
    for name in args.configs:
        rs = [r for r in runs if r["config"] == name]
        sc = [r["best_cut"] / ref[r["graph"]] for r in rs]
        hits = [r for r in rs if r["best_cut"] >= ref[r["graph"]]]
        tt = [next(t for t, c in r["trajectory"] if c >= ref[r["graph"]]) for r in hits]
        summary[name] = {"mean_score": statistics.fmean(sc), "std_score": statistics.stdev(sc),
                         "hit_rate": len(hits) / len(rs), "mean_time_to_ref_hits": statistics.fmean(tt) if tt else None,
                         "mode": configs.get(name).mode}
    def pick(mode):
        cands = [k for k, v in summary.items() if v["mode"] == mode]
        return max(cands, key=lambda k: (round(summary[k]["mean_score"], 7), summary[k]["hit_rate"]))
    chosen = {k: pick(m) for k, m in (("sb_final", "sb"), ("sbts_final", "sbts"))
              if any(v["mode"] == m for v in summary.values())}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
    except Exception:
        commit = "unknown"
    out = {"description": "Solver configuration selection on synthetic G-set-like graphs (no G-set instance used)",
           "label": "SYNTHETIC (validation graphs) / MEASURED wall clock",
           "command": "python benchmarks/sb_validation.py " + " ".join(sys.argv[1:]),
           "git_commit": commit, "date_utc": datetime.now(timezone.utc).isoformat(),
           "environment": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                           "gpu": torch.cuda.get_device_name(0)},
           "budget_s": args.budget, "seeds": [10_000 + s for s in seeds],
           "graphs": [{"name": g.name, "n": g.n, "m": g.m, "ref_cut": ref[g.name]} for g in graphs],
           "summary": summary, "chosen": chosen,
           "configs": {k: configs.get(k).to_dict() for k in args.configs}, "runs": runs}
    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    for k, v in sorted(summary.items(), key=lambda kv: -kv[1]["mean_score"]):
        print(f"{k:22s} score={v['mean_score']:.6f}+/-{v['std_score']:.6f} hit={v['hit_rate']:.2f} t={v['mean_time_to_ref_hits']}")
    print("chosen", chosen)


if __name__ == "__main__":
    main()
