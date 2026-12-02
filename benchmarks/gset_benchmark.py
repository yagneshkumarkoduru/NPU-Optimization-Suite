"""Equal-wall-clock G-set benchmark for the in-house GPU SB family / SB+tabu hybrid.

Usage:
  set GSET_DIR to the folder holding the official G-set files (G1..G81, Stanford copy)
  python benchmarks/gset_benchmark.py --config sbts_final --seeds 0-9 --ids all --tag main

Budget rule (fixed before any G-set run): 10 s per run for n <= 3000 (G1-G54),
30 s per run for n >= 5000 (G55-G81); override with --budget.
Each run appends one JSON line to results/gset/<tag>/runs.jsonl (resumable). A run
that reaches or exceeds the best-known cut on G55-G81 stores its partition under
results/gset/<tag>/partitions/ for independent verification.
"""
import argparse
import json
import os
import pathlib
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ising_gpu import read_gset, solve  # noqa: E402
from ising_gpu import configs  # noqa: E402
from ising_gpu.gset_bks import BKS, GSET_IDS  # noqa: E402


def parse_range(s):
    if s == "all":
        return GSET_IDS
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = map(int, part.split("-"))
            out += [i for i in range(a, b + 1) if i in BKS]
        else:
            out.append(int(part))
    return out


def budget_for(n):
    return 10.0 if n <= 3000 else 30.0


def foreign_gpu_apps():
    """Other processes holding a CUDA context (the GPU is shared; recorded per instance)."""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                                      text=True, timeout=30)
        return [ln.split(",")[0].strip() for ln in out.splitlines()
                if "python" in ln.lower() and ln.split(",")[0].strip() != str(os.getpid())]
    except Exception:
        return None


def env_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
    except Exception:
        commit = "unknown"
    return {"git_commit": commit, "python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu": platform.processor(), "platform": platform.platform(), "numpy": np.__version__}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ids", default="all")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gset-dir", default=os.environ.get("GSET_DIR"))
    ap.add_argument("--out-root", default=os.environ.get("GSET_OUT_ROOT"),
                    help="folder that receives <tag>/ (default results/gset)")
    ap.add_argument("--label", default=os.environ.get("GSET_LABEL",
                    "MEASURED (real public benchmark, wall clock on local GPU)"))
    args = ap.parse_args()
    if not args.gset_dir:
        sys.exit("set GSET_DIR or pass --gset-dir")
    a, b = map(int, args.seeds.split("-")) if "-" in args.seeds else (int(args.seeds), int(args.seeds))
    seeds = list(range(a, b + 1))
    ids = parse_range(args.ids)
    outdir = (pathlib.Path(args.out_root) if args.out_root else _ROOT / "results" / "gset") / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    runs_path = outdir / f"runs_{args.config}.jsonl"
    done = set()
    if runs_path.exists():
        for ln in runs_path.read_text().splitlines():
            r = json.loads(ln)
            done.add((r["instance"], r["seed"]))
    cfg = configs.get(args.config)
    meta = {"tag": args.tag, "config_name": args.config, "config": cfg.to_dict(),
            "command": "python benchmarks/gset_benchmark.py " + " ".join(sys.argv[1:]),
            "budget_rule": "10 s for n<=3000, 30 s for n>=5000" if args.budget is None else f"{args.budget} s",
            "dataset": "G-set, Stanford copy (web.stanford.edu/~yyye/yyye/Gset/), 71 instances",
            "environment": env_info(), "date_utc": datetime.now(timezone.utc).isoformat(),
            "label": args.label}
    (outdir / f"meta_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(meta, indent=1))
    # warm-up CUDA context once (excluded from all runs, like a solver binary already loaded)
    torch.zeros(1, device="cuda").sum().item()
    for gid in ids:
        g = read_gset(pathlib.Path(args.gset_dir) / f"G{gid}")
        budget = args.budget or budget_for(g.n)
        foreign = foreign_gpu_apps()
        for seed in seeds:
            if (f"G{gid}", seed) in done:
                continue
            res = solve(g, budget, seed, cfg, target=BKS[gid])
            assert abs(res["verified_cut"] - res["best_cut"]) < 1e-6, (res["verified_cut"], res["best_cut"])
            row = {"instance": f"G{gid}", "n": g.n, "m": g.m, "sha1": g.sha1, "seed": seed, "budget_s": budget,
                   "best_cut": res["verified_cut"], "bks": BKS[gid], "gap_pct": 100 * (BKS[gid] - res["verified_cut"]) / BKS[gid],
                   "time_to_bks_s": res["time_to_target_s"], "wall_s": round(res["wall_s"], 3),
                   "rounds": res["rounds"], "foreign_gpu_processes_at_instance_start": foreign,
                   "trajectory": res["trajectory"]}
            with runs_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            if gid >= 55 and res["verified_cut"] >= BKS[gid]:
                pdir = outdir / "partitions"
                pdir.mkdir(exist_ok=True)
                bits = "".join("1" if v > 0 else "0" for v in res["state"])
                (pdir / f"G{gid}_cut{int(res['verified_cut'])}_seed{seed}.txt").write_text(bits + "\n")
            print(f"G{gid} seed={seed} cut={res['verified_cut']:.0f} bks={BKS[gid]} "
                  f"ttt={res['time_to_target_s']} rounds={res['rounds']}", flush=True)


if __name__ == "__main__":
    main()
