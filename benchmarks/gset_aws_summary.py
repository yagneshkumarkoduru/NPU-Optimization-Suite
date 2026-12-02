"""Equal-wall-clock G-set G55-G81 comparison: in-house GPU solver vs MQLib vs published solvers.

  python benchmarks/gset_aws_summary.py --ours results/aws/<run>/<tag>/runs_<cfg>.jsonl \
      --mqlib results/aws/<run>/mqlib_30s/mqlib_runs.jsonl --budget 30 --out results/gset_aws/summary_30s

Per instance: best-known cut (BKS), ours mean / best over seeds, MQLib heuristic mean / best
over its seeds (best of 16 single-core seeds = the equal-dollar view: 16 cores of a
c7a.4xlarge cost more per hour than one g4dn.xlarge), and published single-run values of
other GPU / Ising solvers with their reported time (reference only: other hardware).
"""
import argparse
import collections
import json
import pathlib
import statistics
import sys

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("gset_bks", _ROOT / "ising_gpu" / "gset_bks.py")
_bks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bks)
BKS = _bks.BKS

# Published values (cut, seconds or None, hardware, source). Verified against the PDF text 2026-12-02.
PUBLISHED = {
    "GPU-SOIM (arXiv 2505.22631, A100)": {55: (10049, 2.00), 60: (13828, 3.42), 64: (8313, 3.40), 65: (5366, 4.20),
                                          66: (6018, 5.29), 67: (6546, 6.34), 77: (9390, 11.79), 81: (13254, 23.37)},
    "MiP-CRIM (arXiv 2606.30333, L40S)": {55: (10173, None), 70: (9531, None)},
    "D-Wave (as reported in arXiv 2606.30333)": {55: (10259, None), 70: (9514, None)},
}


def load(path, key="heuristic"):
    d = collections.defaultdict(list)
    for ln in open(path):
        r = json.loads(ln)
        if "best_cut" not in r:
            continue
        d[(r["instance"], r.get(key, "ours"))].append(r)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", nargs="+", required=True, help="one or more runs_<cfg>.jsonl files (same config)")
    ap.add_argument("--mqlib", nargs="*", default=[])
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ours = collections.defaultdict(list)
    for p in args.ours:
        for ln in open(p):
            r = json.loads(ln)
            if abs(r["budget_s"] - args.budget) < 1e-6:
                ours[r["instance"]].append(r)
    mq = collections.defaultdict(list)
    for p in args.mqlib:
        for ln in open(p):
            r = json.loads(ln)
            if "best_cut" in r and abs(r["budget_s"] - args.budget) < 1e-6:
                mq[(r["instance"], r["heuristic"])].append(r)
    heurs = sorted({h for _, h in mq})
    rows = []
    for gid in sorted(BKS):
        if gid < 55:
            continue
        inst = f"G{gid}"
        o = [r["best_cut"] for r in ours.get(inst, [])]
        if not o:
            continue
        row = {"instance": inst, "bks": BKS[gid], "ours_n": len(o), "ours_mean": statistics.fmean(o),
               "ours_best": max(o), "ours_std": statistics.pstdev(o),
               "ours_gap_mean_pct": 100 * (BKS[gid] - statistics.fmean(o)) / BKS[gid],
               "ours_hits_bks": sum(c >= BKS[gid] for c in o),
               "ours_wall_max_s": max(r["wall_s"] for r in ours[inst])}
        for h in heurs:
            m = [r["best_cut"] for r in mq.get((inst, h), [])]
            if m:
                row[f"{h}_n"] = len(m)
                row[f"{h}_mean"] = statistics.fmean(m)
                row[f"{h}_best"] = max(m)
                row[f"{h}_gap_mean_pct"] = 100 * (BKS[gid] - statistics.fmean(m)) / BKS[gid]
        for name, tab in PUBLISHED.items():
            if gid in tab:
                row[f"pub:{name}"] = tab[gid]
        rows.append(row)
    summ = {"budget_s": args.budget, "instances": len(rows),
            "ours_mean_gap_pct": statistics.fmean(r["ours_gap_mean_pct"] for r in rows)}
    for h in heurs:
        rr = [r for r in rows if f"{h}_mean" in r]
        if not rr:
            continue
        summ[f"{h}_mean_gap_pct"] = statistics.fmean(r[f"{h}_gap_mean_pct"] for r in rr)
        summ[f"ours_mean_beats_{h}_mean"] = sum(r["ours_mean"] > r[f"{h}_mean"] for r in rr)
        summ[f"ours_mean_ties_{h}_mean"] = sum(r["ours_mean"] == r[f"{h}_mean"] for r in rr)
        summ[f"ours_mean_beats_{h}_best_of_all_seeds"] = sum(r["ours_mean"] > r[f"{h}_best"] for r in rr)
        summ[f"ours_worst_seed_beats_{h}_best_of_all_seeds"] = sum(
            min(x["best_cut"] for x in ours[r["instance"]]) > r[f"{h}_best"] for r in rr)
        summ[f"{h}_compared_instances"] = len(rr)
    pubwins = collections.Counter()
    pubn = collections.Counter()
    for r in rows:
        for k in r:
            if k.startswith("pub:"):
                pubn[k] += 1
                pubwins[k] += r["ours_mean"] > r[k][0]
    summ["ours_mean_beats_published"] = {k: f"{pubwins[k]}/{pubn[k]}" for k in pubn}
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"label": "MEASURED (ours, MQLib); published values cited",
                                                  "summary": summ, "rows": rows}, indent=1))
    hdr = "| Instance | BKS | Ours mean (best) | " + " | ".join(f"MQLib {h} mean (best of n)" for h in heurs) + \
          " | Published (cut, s) |"
    lines = [hdr, "|" + "---|" * (4 + len(heurs))]
    for r in rows:
        cells = [r["instance"], str(r["bks"]), f"{r['ours_mean']:.1f} ({r['ours_best']:.0f})"]
        for h in heurs:
            cells.append(f"{r[h + '_mean']:.1f} ({r[h + '_best']:.0f} of {r[h + '_n']})" if f"{h}_mean" in r else "-")
        pubs = [f"{k[4:].split(' (')[0]} {v[0]}" + (f" in {v[1]} s" if v[1] else "") for k, v in r.items()
                if k.startswith("pub:")]
        cells.append("; ".join(pubs) or "-")
        lines.append("| " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
