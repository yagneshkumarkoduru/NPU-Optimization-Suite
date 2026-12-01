"""Aggregate G-set runs (in-house GPU solvers and MQLib baselines) into per-instance tables.

For every solver and instance: best cut over seeds, mean +/- std, every seed's cut,
number of seeds reaching the best-known cut (BKS), median time-to-BKS over the seeds
that reached it, time to reach 99.9% of BKS, and TTS99 estimated from the empirical
time-to-target distribution: TTS99 = min_T T * ln(0.01) / ln(1 - P(T)) for T on the
observed hitting times (independent restarts assumed; P(T) = fraction of seeds hit by T).

  python benchmarks/gset_summarize.py --tag main --solvers sbts=runs_sbts.jsonl sb=runs_sb.jsonl
"""
import argparse
import json
import math
import pathlib
import statistics
import sys
from datetime import datetime, timezone

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
from ising_gpu.gset_bks import BKS, GSET_IDS  # noqa: E402


def first_time(traj, target):
    for t, c in traj:
        if c >= target - 1e-6:
            return t
    return None


def tts99(times, nruns):
    hits = sorted(t for t in times if t is not None)
    best = None
    for i, T in enumerate(hits):
        p = (i + 1) / nruns
        v = T if p >= 0.99 else T * math.log(0.01) / math.log(1 - p)
        best = v if best is None else min(best, v)
    return best


def load(path):
    rows = []
    for ln in pathlib.Path(path).read_text().splitlines():
        r = json.loads(ln)
        if "error" not in r:
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--solvers", nargs="+", required=True, help="label=file.jsonl[:heuristic]")
    args = ap.parse_args()
    d = _ROOT / "results" / "gset" / args.tag
    table = {}
    for spec in args.solvers:
        label, f = spec.split("=", 1)
        heur = None
        if ":" in f:
            f, heur = f.split(":", 1)
        rows = load(d / f)
        if heur:
            rows = [r for r in rows if r.get("heuristic") == heur]
        per = {}
        for r in rows:
            per.setdefault(int(r["instance"][1:]), []).append(r)
        table[label] = {}
        for gid in GSET_IDS:
            rs = sorted(per.get(gid, []), key=lambda r: r["seed"])
            if not rs:
                continue
            cuts = [r["best_cut"] for r in rs]
            bks = BKS[gid]
            t_bks = [first_time(r["trajectory"], bks) for r in rs]
            t_999 = [first_time(r["trajectory"], math.ceil(0.999 * bks)) for r in rs]
            hit = [t for t in t_bks if t is not None]
            table[label][f"G{gid}"] = {
                "n_seeds": len(rs), "budget_s": rs[0]["budget_s"], "bks": bks, "best": max(cuts),
                "mean": statistics.fmean(cuts), "std": statistics.stdev(cuts) if len(cuts) > 1 else 0.0,
                "cuts": cuts, "hits_bks": len(hit), "median_time_to_bks_s": statistics.median(hit) if hit else None,
                "tts99_bks_s": tts99(t_bks, len(rs)),
                "hits_999": sum(t is not None for t in t_999),
                "tts99_999_s": tts99(t_999, len(rs)),
                "best_gap_pct": 100 * (bks - max(cuts)) / bks, "mean_gap_pct": 100 * (bks - statistics.fmean(cuts)) / bks,
            }
    labels = list(table)
    agg = {}
    for lab in labels:
        ent = table[lab].values()
        agg[lab] = {"instances": len(ent), "instances_best_equals_bks": sum(e["best"] >= e["bks"] for e in ent),
                    "instances_best_exceeds_bks": sum(e["best"] > e["bks"] for e in ent),
                    "mean_of_mean_gap_pct": statistics.fmean(e["mean_gap_pct"] for e in ent),
                    "mean_of_best_gap_pct": statistics.fmean(e["best_gap_pct"] for e in ent),
                    "total_seed_hits": sum(e["hits_bks"] for e in ent)}
    # head-to-head on mean cut per instance
    h2h = {}
    for a in labels:
        for b in labels:
            if a >= b:
                continue
            common = [g for g in table[a] if g in table[b]]
            wins = sum(table[a][g]["mean"] > table[b][g]["mean"] + 1e-9 for g in common)
            losses = sum(table[a][g]["mean"] < table[b][g]["mean"] - 1e-9 for g in common)
            h2h[f"{a}_vs_{b}"] = {"instances": len(common), "a_better_mean": wins, "b_better_mean": losses,
                                  "ties": len(common) - wins - losses}
    out = {"description": "G-set equal-wall-clock benchmark summary", "date_utc": datetime.now(timezone.utc).isoformat(),
           "label": "MEASURED (public benchmark, wall clock)", "solvers": args.solvers,
           "aggregate": agg, "head_to_head_mean_cut": h2h, "per_instance": table}
    (d / "summary.json").write_text(json.dumps(out, indent=1))
    lines = ["| Instance | budget | BKS | " + " | ".join(f"{l} best / mean+-std / hits / TTS99(BKS) s" for l in labels) + " |",
             "|" + "---|" * (3 + len(labels))]
    for gid in GSET_IDS:
        key = f"G{gid}"
        cells = []
        for l in labels:
            e = table[l].get(key)
            if e is None:
                cells.append("-")
                continue
            tts = "-" if e["tts99_bks_s"] is None else f"{e['tts99_bks_s']:.2f}"
            cells.append(f"{e['best']:.0f} / {e['mean']:.1f}+-{e['std']:.1f} / {e['hits_bks']}/{e['n_seeds']} / {tts}")
        n = next((table[l][key]["budget_s"] for l in labels if key in table[l]), "")
        lines.append(f"| {key} | {n} s | {BKS[gid]} | " + " | ".join(cells) + " |")
    (d / "summary_table.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"aggregate": agg, "head_to_head": h2h}, indent=1))


if __name__ == "__main__":
    main()
