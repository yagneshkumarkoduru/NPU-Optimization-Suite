"""Estimated AWS spend of every cloud run of this project, from the launcher ledger.

  python benchmarks/aws_spend.py --out results/ledger/spend_summary

Ledger files (copied unchanged from s3://esfa-shd-runs-969739653654/research/ledger/) are in
results/ledger/<run-id>-{launch,start,end,spot-interruption}.json. Cost of a run =
(end or spot-interruption time - start time + 5 min boot allowance) x hourly price; spot runs use
the price the launcher recorded, on-demand runs the us-east-1 Linux on-demand list price below.
Runs that never started (launch record only) cost nothing. Label: MODEL (estimate, not a bill).
"""
import argparse
import collections
import datetime as dt
import glob
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
ON_DEMAND = {"g4dn.xlarge": 0.526, "c7a.xlarge": 0.20528, "c7a.2xlarge": 0.41055, "c7a.4xlarge": 0.82110}
GROUP = {"npu-gset": "G-set GPU solver", "npu-mqlib": "MQLib baseline", "npu-tvm": "TVM compiler study",
         "npu-link": "Ising link"}


def ts(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = collections.defaultdict(dict)
    for f in glob.glob(str(ROOT / "results" / "ledger" / "*.json")):
        base = pathlib.Path(f).stem
        for ev in ("spot-interruption", "launch", "start", "end", "hardstop"):
            if base.endswith("-" + ev):
                runs[base[: -len(ev) - 1]][ev] = json.load(open(f))
                break
    rows = []
    for rid in sorted(runs):
        r = runs[rid]
        L = r.get("launch", {})
        st = r.get("start", {}).get("utc")
        en = r.get("end", {}).get("utc") or r.get("spot-interruption", {}).get("utc")
        try:
            price = float(L.get("price_per_h"))
        except (TypeError, ValueError):
            price = ON_DEMAND[L["instance_type"]]
        hours = (ts(en) - ts(st)).total_seconds() / 3600 if (st and en) else 0.0
        cost = (hours + 5 / 60) * price if st else 0.0
        rows.append({"run_id": rid, "project": L.get("project"), "instance_type": L.get("instance_type"),
                     "market": L.get("market"), "price_per_h": price, "hours": round(hours, 3),
                     "cost_usd": round(cost, 3), "started": bool(st),
                     "spot_interrupted": "spot-interruption" in r, "commit": L.get("commit"), "reason": L.get("reason")})
    by = collections.defaultdict(lambda: {"runs": 0, "started": 0, "hours": 0.0, "cost_usd": 0.0})
    for x in rows:
        g = by[GROUP.get(x["project"], x["project"])]
        g["runs"] += 1
        g["started"] += x["started"]
        g["hours"] += x["hours"]
        g["cost_usd"] += x["cost_usd"]
    total = sum(x["cost_usd"] for x in rows)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "spend.json").write_text(json.dumps({"label": "MODEL (estimate from ledger and list prices)",
                                                "total_usd": total, "by_group": by, "runs": rows}, indent=1))
    lines = ["| Group | Launched runs | Started | Instance-hours | Estimated USD |", "|---|---|---|---|---|"]
    for k, v in by.items():
        lines.append(f"| {k} | {v['runs']} | {v['started']} | {v['hours']:.1f} | {v['cost_usd']:.2f} |")
    lines.append(f"| Total | {len(rows)} | {sum(x['started'] for x in rows)} | {sum(x['hours'] for x in rows):.1f} | {total:.2f} |")
    (out / "spend.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
