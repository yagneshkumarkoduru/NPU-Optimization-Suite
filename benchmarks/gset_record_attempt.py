"""Long single-instance record attempt on a large G-set instance (G55-G81).

This is NOT part of the fair benchmark: it uses the G-set instance as the target by
design (as every record attempt does) and is reported separately. The partition of
the best cut found is written next to the JSON so that it can be verified
independently (one character per vertex, '1' = side 1, vertex order 1..n).

  python benchmarks/gset_record_attempt.py --id 70 --hours 1 --seed 0 --config sbts_final
"""
import argparse
import json
import os
import pathlib
import platform
import subprocess
import sys
from datetime import datetime, timezone

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
import torch  # noqa: E402

from ising_gpu import read_gset, solve, cut_value_np  # noqa: E402
from ising_gpu import configs  # noqa: E402
from ising_gpu.gset_bks import BKS, CERTIFIED_OPTIMAL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="sbts_final")
    ap.add_argument("--gset-dir", default=os.environ.get("GSET_DIR"))
    ap.add_argument("--out-root", default=os.environ.get("GSET_OUT_ROOT"))
    args = ap.parse_args()
    g = read_gset(pathlib.Path(args.gset_dir) / f"G{args.id}")
    cfg = configs.get(args.config)
    res = solve(g, args.hours * 3600.0, args.seed, cfg, target=BKS[args.id])
    cut = cut_value_np(g, res["state"])
    outdir = (pathlib.Path(args.out_root) if args.out_root else _ROOT / "results" / "gset") / "record_attempts"
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"G{args.id}_seed{args.seed}_{args.hours:g}h"
    (outdir / f"{stem}_partition.txt").write_text("".join("1" if v > 0 else "0" for v in res["state"]) + "\n")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
    except Exception:
        commit = "unknown"
    out = {"instance": f"G{args.id}", "n": g.n, "sha1": g.sha1, "seed": args.seed, "hours": args.hours,
           "config": args.config, "config_resolved": cfg.to_dict(), "best_cut_verified": cut, "bks": BKS[args.id],
           "bks_certified_optimal": args.id in CERTIFIED_OPTIMAL, "new_record": cut > BKS[args.id],
           "time_to_bks_s": res["time_to_target_s"], "trajectory": res["trajectory"], "rounds": res["rounds"],
           "command": "python benchmarks/gset_record_attempt.py " + " ".join(sys.argv[1:]), "git_commit": commit,
           "environment": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                           "gpu": torch.cuda.get_device_name(0)},
           "date_utc": datetime.now(timezone.utc).isoformat(), "label": "MEASURED (record attempt, not a fair benchmark)"}
    (outdir / f"{stem}.json").write_text(json.dumps(out, indent=1))
    print(f"G{args.id}: best {cut:.0f} vs BKS {BKS[args.id]} (record: {cut > BKS[args.id]})")


if __name__ == "__main__":
    main()
