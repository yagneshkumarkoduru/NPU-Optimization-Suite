"""Seed spread and matched-seed ablation deltas for the G-set G55-G81 test runs.

  python benchmarks/gset_seed_spread.py --out results/gset_aws/seed_spread

Reads the per-run JSONL files committed under results/aws/<run-id>/ and reports, for each
configuration, the mean gap to the best-known cut (BKS) over the 17 instances, computed
per seed (so the spread over seeds is visible), and paired differences against sbts_final2
on the seeds that both configurations ran (seeds 0-4 for the component ablations).
Label: MEASURED (one T4 GPU per run, 30 s or 300 s wall clock per instance and seed).
"""
import argparse
import glob
import json
import pathlib
import statistics

ROOT = pathlib.Path(__file__).resolve().parents[1] / "results" / "aws"
CONFIGS = {
    "sbts_final2_30s": ["20261202-080657-npu-gset/test30/runs_sbts_final2.jsonl",
                        "20261202-080717-npu-gset/test30/runs_sbts_final2.jsonl"],
    "sbts_final2_300s": ["20261202-080737-npu-gset/test300/runs_sbts_final2.jsonl",
                         "20261202-080758-npu-gset/test300/runs_sbts_final2.jsonl",
                         "20261202-080819-npu-gset/test300/runs_sbts_final2.jsonl"],
    "sb_final_dsb_30s": ["20261202-063833-npu-gset/test30/runs_sb_final.jsonl"],
    "abl_no_tabu_30s": ["20261202-115152-npu-gset/ablation30/runs_abl_dsb32k_notabu.jsonl"],
    "abl_cold_restarts_30s": ["20261202-115251-npu-gset/ablation30/runs_abl_final2_cold.jsonl"],
}


def load(paths):
    runs = {}
    for p in paths:
        for f in glob.glob(str(ROOT / p)):
            for line in open(f):
                r = json.loads(line)
                runs[(r["instance"], r["seed"])] = r
    return runs


def per_seed_mean_gap(runs, seeds=None):
    out = {}
    for s in sorted({k[1] for k in runs}):
        if seeds is not None and s not in seeds:
            continue
        g = [r["gap_pct"] for (i, sd), r in runs.items() if sd == s]
        if len(g) == 17:
            out[s] = statistics.fmean(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = {k: load(v) for k, v in CONFIGS.items()}
    res = {"label": "MEASURED", "configs": {}, "paired_vs_sbts_final2_30s": {}}
    for k, runs in data.items():
        ps = per_seed_mean_gap(runs)
        insts = sorted({i for i, _ in runs})
        allg = [r["gap_pct"] for r in runs.values()]
        res["configs"][k] = {
            "runs": len(runs), "instances": len(insts), "seeds": sorted(ps),
            "mean_gap_pct": statistics.fmean(allg),
            "per_seed_mean_gap_pct": ps,
            "std_over_seeds_pct": statistics.stdev(ps.values()) if len(ps) > 1 else None,
            "min_seed_pct": min(ps.values()) if ps else None, "max_seed_pct": max(ps.values()) if ps else None,
            "bks_hits": sum(1 for r in runs.values() if r["best_cut"] >= r["bks"]),
            "max_wall_s": max(r["wall_s"] for r in runs.values()),
        }
    base = data["sbts_final2_30s"]
    for k in ("sb_final_dsb_30s", "abl_no_tabu_30s", "abl_cold_restarts_30s"):
        other = data[k]
        common = sorted(set(base) & set(other))
        seeds = sorted({s for _, s in common})
        diffs_cut = [other[c]["best_cut"] - base[c]["best_cut"] for c in common]
        bseed = per_seed_mean_gap({c: base[c] for c in common})
        oseed = per_seed_mean_gap({c: other[c] for c in common})
        dseed = [oseed[s] - bseed[s] for s in seeds if s in bseed and s in oseed]
        per_inst = {}
        for i in sorted({c[0] for c in common}):
            cs = [c for c in common if c[0] == i]
            per_inst[i] = statistics.fmean(other[c]["best_cut"] - base[c]["best_cut"] for c in cs)
        res["paired_vs_sbts_final2_30s"][k] = {
            "seeds": seeds, "pairs": len(common),
            "sbts_final2_mean_gap_pct_on_these_seeds": statistics.fmean(bseed.values()),
            "other_mean_gap_pct_on_these_seeds": statistics.fmean(oseed.values()),
            "delta_gap_pct_per_seed": dseed,
            "delta_gap_pct_mean": statistics.fmean(dseed),
            "delta_gap_pct_std_over_seeds": statistics.stdev(dseed) if len(dseed) > 1 else None,
            "pairs_other_better": sum(d > 0 for d in diffs_cut),
            "pairs_tied": sum(d == 0 for d in diffs_cut),
            "pairs_other_worse": sum(d < 0 for d in diffs_cut),
            "mean_cut_difference_per_instance": per_inst,
        }
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    lines = ["| Configuration | Runs | Seeds | Mean gap to BKS (%) | Std over seeds (pp) | Seed range (%) | BKS hits |",
             "|---|---|---|---|---|---|---|"]
    for k, c in res["configs"].items():
        sd = f"{c['std_over_seeds_pct']:.3f}" if c["std_over_seeds_pct"] is not None else "-"
        lines.append(f"| {k} | {c['runs']} | {len(c['seeds'])} | {c['mean_gap_pct']:.3f} | {sd} | "
                     f"{c['min_seed_pct']:.3f}-{c['max_seed_pct']:.3f} | {c['bks_hits']} |")
    lines += ["", "| Ablation (paired with sbts_final2 at 30 s) | Seeds | sbts_final2 gap | Ablation gap | Delta (pp), mean +/- std over seeds | Pairs better / tied / worse |",
              "|---|---|---|---|---|---|"]
    for k, p in res["paired_vs_sbts_final2_30s"].items():
        sd = p["delta_gap_pct_std_over_seeds"]
        lines.append(f"| {k} | {p['seeds'][0]}-{p['seeds'][-1]} | {p['sbts_final2_mean_gap_pct_on_these_seeds']:.3f} | "
                     f"{p['other_mean_gap_pct_on_these_seeds']:.3f} | {p['delta_gap_pct_mean']:+.3f} +/- {sd:.3f} | "
                     f"{p['pairs_other_better']} / {p['pairs_tied']} / {p['pairs_other_worse']} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
