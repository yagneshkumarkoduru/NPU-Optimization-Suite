"""Run published MQLib heuristics (Dunning, Gupta, Silberholz, INFORMS J. Comput. 2018;
code github.com/MQLib/MQLib, used unmodified as the baseline) on the G-set at the same
per-instance wall-clock budget as the in-house GPU solver.

MQLib is built from source in WSL (Ubuntu 24.04, g++ 13.3, -O2, the project Makefile).
Each run is single-threaded; runs are executed in parallel worker processes.

  set MQLIB_BIN to the WSL path of the MQLib source folder (holding bin/ and hhdata/) and GSET_DIR_WSL to the WSL path of the G-set folder
  python baselines/mqlib_gset/run_mqlib.py --heuristics BURER2002 --seeds 0-9 --workers 7 --tag main
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
import importlib.util  # noqa: E402

# load the BKS table by path: the ising_gpu package imports torch, which a CPU baseline host need not have
_spec = importlib.util.spec_from_file_location("gset_bks", _ROOT / "ising_gpu" / "gset_bks.py")
_bks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bks)
BKS, GSET_IDS = _bks.BKS, _bks.GSET_IDS

N_OF = {**{i: 800 for i in range(1, 22)}, **{i: 2000 for i in range(22, 43)}, **{i: 1000 for i in range(43, 48)},
        48: 3000, 49: 3000, 50: 3000, **{i: 1000 for i in range(51, 55)}, **{i: 5000 for i in range(55, 60)},
        **{i: 7000 for i in range(60, 65)}, 65: 8000, 66: 9000, 67: 10000, 70: 10000, 72: 10000, 77: 14000,
        81: 20000}


def budget_for(n):
    return 10.0 if n <= 3000 else 30.0


def run_one(binp, gdir, heur, gid, seed, budget):
    # run from the MQLib folder: the hyper-heuristic loads its models from hhdata/
    args = ["-fM", f"{gdir}/G{gid}", "-r", str(budget), "-s", str(seed)]
    args[0:0] = ["-hh"] if heur == "HH" else ["-h", heur]
    if os.environ.get("MQLIB_NATIVE"):  # Linux host: run the binary directly
        out = subprocess.run(["./bin/MQLib"] + args, cwd=binp, capture_output=True, text=True,
                             timeout=budget * 4 + 120).stdout.strip()
    else:  # Windows host: run inside WSL
        out = subprocess.run(["wsl", "--cd", binp, "-e", "./bin/MQLib"] + args, capture_output=True, text=True,
                             timeout=budget * 4 + 120).stdout.strip()
    line = [ln for ln in out.splitlines() if ln.strip()][0]
    # runtime,heuristic,"file",objective,time,[t:obj;t:obj...]
    parts = line.split(",")
    hist = line[line.index("[") + 1: line.rindex("]")]
    traj = []
    for item in hist.split(";"):
        if ":" in item:
            o, t = item.split(":")
            traj.append((float(t), float(o)))
    best = float(parts[3])
    ttt = next((t for t, o in traj if o >= BKS[gid] - 1e-6), None)
    return {"instance": f"G{gid}", "n": N_OF[gid], "seed": seed, "heuristic": parts[1], "budget_s": budget,
            "best_cut": best, "bks": BKS[gid], "gap_pct": 100 * (BKS[gid] - best) / BKS[gid],
            "time_to_bks_s": ttt, "wall_s": float(parts[4]), "trajectory": traj}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heuristics", nargs="+", default=["BURER2002"])
    ap.add_argument("--ids", default="all")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--budget", type=float, default=None)
    args = ap.parse_args()
    binp, gdir = os.environ["MQLIB_BIN"], os.environ["GSET_DIR_WSL"]
    a, b = map(int, args.seeds.split("-"))
    if args.ids == "all":
        ids = GSET_IDS
    elif args.ids == "large":
        ids = [i for i in GSET_IDS if i >= 55]
    else:
        ids = [int(x) for x in args.ids.split(",")]
    out_root = os.environ.get("GSET_OUT_ROOT")
    outdir = (pathlib.Path(out_root) if out_root else _ROOT / "results" / "gset") / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "mqlib_runs.jsonl"
    done = set()
    if path.exists():
        for ln in path.read_text().splitlines():
            r = json.loads(ln)
            done.add((r["heuristic"], r["instance"], r["seed"]))
    meta = {"tag": args.tag, "command": "python baselines/mqlib_gset/run_mqlib.py " + " ".join(sys.argv[1:]),
            "mqlib_commit": os.environ.get("MQLIB_COMMIT", "585496274af5abb0849d0d47e135496b4688680b"),
            "build": os.environ.get("MQLIB_BUILD", "WSL Ubuntu 24.04, g++ 13.3.0, Makefile -O2"),
            "workers": args.workers, "date_utc": datetime.now(timezone.utc).isoformat(),
            "label": os.environ.get("MQLIB_LABEL", "MEASURED (published baseline code, wall clock on local CPU, single-threaded runs)")}
    (outdir / f"mqlib_meta_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(meta, indent=1))
    jobs = []
    # largest budgets first for load balance
    for gid in sorted(ids, key=lambda i: -N_OF[i]):
        for heur in args.heuristics:
            for seed in range(a, b + 1):
                hname = "HH" if heur == "HH" else heur
                if (hname, f"G{gid}", seed) in done:
                    continue
                jobs.append((heur, gid, seed))
    lock = threading.Lock()

    def work(job):
        heur, gid, seed = job
        budget = args.budget or budget_for(N_OF[gid])
        try:
            r = run_one(binp, gdir, heur, gid, seed, budget)
            if heur == "HH":
                r["selected_heuristic"] = r["heuristic"]
                r["heuristic"] = "HH"
        except Exception as e:  # keep going, record failure
            r = {"instance": f"G{gid}", "seed": seed, "heuristic": heur, "error": repr(e)}
        with lock:
            with path.open("a") as f:
                f.write(json.dumps(r) + "\n")
            print(r.get("instance"), r.get("heuristic"), seed, r.get("best_cut"), r.get("error", ""), flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, jobs))


if __name__ == "__main__":
    main()
