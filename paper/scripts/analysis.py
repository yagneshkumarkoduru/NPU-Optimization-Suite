"""Every number, table and figure of the paper, computed from committed result files.

  python paper/scripts/analysis.py          (needs numpy and matplotlib; CPU only, a few seconds)

Inputs (all committed):
  results/aws/<run-id>/.../runs_*.jsonl          per-run G-set records of the GPU solver (MEASURED)
  results/aws/20261202-054749-npu-mqlib/...      MQLib BURER2002 / HH runs (MEASURED)
  results/aws/2026120{2-054124,..}/validation_large.runs.jsonl  synthetic validation runs (MEASURED, SYNTHETIC graphs)
  results/aws/20261202-1{20412,23306}-npu-gset/  amplitude-guided tabu validation (MEASURED, SYNTHETIC graphs)
  results/aws/20261202-11{0041,0105}-npu-gset/   1 h record attempts on G55 / G56 (MEASURED)
  results/gset_published/published_gset_55_81.json  BLS and MOH values (PUBLISHED)
  ising_gpu/gset_bks.py                          best-known cuts
Outputs:
  paper/generated/numbers.json, paper/generated/tables.md
  paper/figures/fig_gap_per_instance.pdf, fig_ramp_validation.pdf, fig_anytime.pdf
"""
import collections
import glob
import importlib.util
import json
import math
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
AWS = ROOT / "results" / "aws"
GEN = ROOT / "paper" / "generated"
FIG = ROOT / "paper" / "figures"

_spec = importlib.util.spec_from_file_location("gset_bks", ROOT / "ising_gpu" / "gset_bks.py")
_bks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bks)
BKS = {f"G{k}": v for k, v in _bks.BKS.items()}

INST = ["G55", "G56", "G57", "G58", "G59", "G60", "G61", "G62", "G63", "G64", "G65", "G66", "G67",
        "G70", "G72", "G77", "G81"]
# structural family, read from the instance files (n, m, degree distribution, weights)
FAMILY = {"G55": "random, 1", "G56": "random, +-1", "G57": "torus, +-1", "G58": "planar, 1", "G59": "planar, +-1",
          "G60": "random, 1", "G61": "random, +-1", "G62": "torus, +-1", "G63": "planar, 1", "G64": "planar, +-1",
          "G65": "torus, +-1", "G66": "torus, +-1", "G67": "torus, +-1", "G70": "sparse random, 1",
          "G72": "torus, +-1", "G77": "torus, +-1", "G81": "torus, +-1"}
NM = {"G55": (5000, 12498), "G56": (5000, 12498), "G57": (5000, 10000), "G58": (5000, 29570), "G59": (5000, 29570),
      "G60": (7000, 17148), "G61": (7000, 17148), "G62": (7000, 14000), "G63": (7000, 41459), "G64": (7000, 41459),
      "G65": (8000, 16000), "G66": (9000, 18000), "G67": (10000, 20000), "G70": (10000, 9999),
      "G72": (10000, 20000), "G77": (14000, 28000), "G81": (20000, 40000)}

RUNS = {
    "final2_30": ["20261202-080657-npu-gset/test30/runs_sbts_final2.jsonl",
                  "20261202-080717-npu-gset/test30/runs_sbts_final2.jsonl"],
    "final2_300": ["20261202-080737-npu-gset/test300/runs_sbts_final2.jsonl",
                   "20261202-080758-npu-gset/test300/runs_sbts_final2.jsonl",
                   "20261202-080819-npu-gset/test300/runs_sbts_final2.jsonl"],
    "dsb4k_30": ["20261202-063833-npu-gset/test30/runs_sb_final.jsonl"],
    "dsb32k_30": ["20261202-115152-npu-gset/ablation30/runs_abl_dsb32k_notabu.jsonl"],
    "cold_30": ["20261202-115251-npu-gset/ablation30/runs_abl_final2_cold.jsonl"],
}
MQ = {"BURER2002_30": ("20261202-054749-npu-mqlib/mqlib_30s/mqlib_runs.jsonl", "BURER2002"),
      "HH_30": ("20261202-054749-npu-mqlib/mqlib_30s/mqlib_runs.jsonl", "HH"),
      "BURER2002_300": ("20261202-054749-npu-mqlib/mqlib_300s/mqlib_runs.jsonl", "BURER2002")}
VAL_RUNS = ["20261202-054124-npu-gset", "20261202-054711-npu-gset", "20261202-055535-npu-gset",
            "20261202-063809-npu-gset"]


def jl(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def gap(cut, inst):
    return 100.0 * (BKS[inst] - cut) / BKS[inst]


def load_runs():
    out = {}
    for k, ps in RUNS.items():
        d = {}
        for p in ps:
            for r in jl(AWS / p):
                d[(r["instance"], r["seed"])] = r
        out[k] = d
    for k, (p, h) in MQ.items():
        d = {}
        for r in jl(AWS / p):
            if r.get("heuristic") == h and "best_cut" in r:
                d[(r["instance"], r["seed"])] = r
        out[k] = d
    return out


def per_inst(d):
    res = collections.defaultdict(list)
    for (i, s), r in d.items():
        res[i].append(r["best_cut"])
    return res


def seed_mean_gaps(d):
    by = collections.defaultdict(list)
    for (i, s), r in d.items():
        by[s].append(gap(r["best_cut"], i))
    return {s: statistics.fmean(v) for s, v in by.items() if len(v) == len(INST)}


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    R = load_runs()
    pub = json.load(open(ROOT / "results" / "gset_published" / "published_gset_55_81.json"))
    num = {"label": "computed by paper/scripts/analysis.py from committed results", "methods": {}}

    # ---- method-level mean gaps with seed spread
    for k, d in R.items():
        sm = seed_mean_gaps(d)
        allg = [gap(r["best_cut"], i) for (i, s), r in d.items()]
        num["methods"][k] = {"runs": len(d), "seeds": len(sm), "mean_gap_pct": statistics.fmean(allg),
                             "std_over_seeds_pp": statistics.stdev(sm.values()) if len(sm) > 1 else None,
                             "bks_hits": sum(1 for (i, s), r in d.items() if r["best_cut"] >= BKS[i])}
    for name in ("BLS", "MOH"):
        g = [gap(v["f_avg"], i) for i, v in pub[name].items() if v["f_avg"] is not None]
        gb = [gap(v["f_best"], i) for i, v in pub[name].items()]
        num["methods"][name + "_avg_published"] = {"instances": len(g), "mean_gap_pct": statistics.fmean(g)}
        num["methods"][name + "_best_published"] = {"instances": len(gb), "mean_gap_pct": statistics.fmean(gb)}
    # BLS without G72 for a like-for-like comparison of our methods on the same 16 instances
    inst16 = [i for i in INST if pub["BLS"][i]["f_avg"] is not None]

    pi = {k: per_inst(d) for k, d in R.items()}
    mean = {k: {i: statistics.fmean(v) for i, v in p.items()} for k, p in pi.items()}
    std = {k: {i: (statistics.stdev(v) if len(v) > 1 else 0.0) for i, v in p.items()} for k, p in pi.items()}

    def wins(a, b_vals, insts):
        w = t = l = 0
        for i in insts:
            x, y = mean[a][i], b_vals[i]
            if abs(x - y) < 1e-9:
                t += 1
            elif x > y:
                w += 1
            else:
                l += 1
        return {"wins": w, "ties": t, "losses": l, "n": len(insts)}

    cmp = {}
    for ours in ("final2_30", "final2_300", "dsb32k_30", "dsb4k_30"):
        cmp[ours] = {
            "vs_BURER2002_mean_same_budget": wins(ours, mean["BURER2002_30" if ours != "final2_300" else "BURER2002_300"], INST),
            "vs_BLS_avg": wins(ours, {i: pub["BLS"][i]["f_avg"] for i in inst16}, inst16),
            "vs_MOH_avg": wins(ours, {i: pub["MOH"][i]["f_avg"] for i in INST}, INST),
            "vs_BLS_best": wins(ours, {i: pub["BLS"][i]["f_best"] for i in INST}, INST),
            "vs_MOH_best": wins(ours, {i: pub["MOH"][i]["f_best"] for i in INST}, INST),
            "mean_gap_on_BLS16": statistics.fmean(gap(mean[ours][i], i) for i in inst16),
        }
    cmp["BLS_avg_mean_gap_on_BLS16"] = statistics.fmean(gap(pub["BLS"][i]["f_avg"], i) for i in inst16)
    cmp["MOH_avg_mean_gap_on_BLS16"] = statistics.fmean(gap(pub["MOH"][i]["f_avg"], i) for i in inst16)
    num["comparisons"] = cmp

    # ---- paired ablations against final2_30 on common (instance, seed) pairs
    abl = {}
    base = R["final2_30"]
    for k in ("dsb4k_30", "dsb32k_30", "cold_30"):
        o = R[k]
        common = sorted(set(base) & set(o))
        seeds = sorted({s for _, s in common})
        bs = seed_mean_gaps({c: base[c] for c in common})
        os_ = seed_mean_gaps({c: o[c] for c in common})
        d = [os_[s] - bs[s] for s in seeds]
        dc = [o[c]["best_cut"] - base[c]["best_cut"] for c in common]
        abl[k] = {"seeds": [seeds[0], seeds[-1]], "pairs": len(common),
                  "final2_gap": statistics.fmean(bs.values()), "other_gap": statistics.fmean(os_.values()),
                  "delta_pp_mean": statistics.fmean(d), "delta_pp_std_over_seeds": statistics.stdev(d),
                  "pairs_other_better": sum(x > 0 for x in dc), "pairs_tied": sum(x == 0 for x in dc),
                  "pairs_other_worse": sum(x < 0 for x in dc)}
    # ramp-length effect alone: dsb4k vs dsb32k (both SB only), seeds 0-4
    a, b = R["dsb4k_30"], R["dsb32k_30"]
    common = sorted(set(a) & set(b))
    sa = seed_mean_gaps({c: a[c] for c in common})
    sb = seed_mean_gaps({c: b[c] for c in common})
    dd = [sa[s] - sb[s] for s in sorted(sa)]
    abl["ramp_4k_to_32k_sb_only"] = {"seeds": [min(sa), max(sa)], "dsb4k_gap": statistics.fmean(sa.values()),
                                     "dsb32k_gap": statistics.fmean(sb.values()), "improvement_pp_mean": statistics.fmean(dd),
                                     "improvement_pp_std_over_seeds": statistics.stdev(dd),
                                     "pairs_32k_better": sum(b[c]["best_cut"] > a[c]["best_cut"] for c in common),
                                     "pairs_tied": sum(b[c]["best_cut"] == a[c]["best_cut"] for c in common),
                                     "pairs_32k_worse": sum(b[c]["best_cut"] < a[c]["best_cut"] for c in common)}
    num["ablations"] = abl

    # ---- per-family gaps
    fam = collections.defaultdict(list)
    for i in INST:
        fam[FAMILY[i].split(",")[0]].append(i)
    num["families"] = {f: {"instances": v, **{k: statistics.fmean(gap(mean[k][i], i) for i in v)
                                               for k in ("final2_30", "final2_300", "dsb4k_30", "dsb32k_30", "BURER2002_30")},
                           "BLS_avg": statistics.fmean(gap(pub["BLS"][i]["f_avg"], i) for i in v if pub["BLS"][i]["f_avg"])
                           if any(pub["BLS"][i]["f_avg"] for i in v) else None,
                           "MOH_avg": statistics.fmean(gap(pub["MOH"][i]["f_avg"], i) for i in v)}
                       for f, v in fam.items()}

    # ---- time structure: rounds and time of last improvement (30 s runs)
    ts = {}
    for k in ("final2_30", "dsb4k_30"):
        rr = list(R[k].values())
        ts[k] = {"median_rounds": statistics.median(r["rounds"] for r in rr),
                 "median_time_first_result_s": statistics.median(r["trajectory"][0][0] for r in rr),
                 "median_time_last_improvement_s": statistics.median(r["trajectory"][-1][0] for r in rr),
                 "max_wall_s": max(r["wall_s"] for r in rr),
                 "runs_wall_over_31s": sum(r["wall_s"] > 31 for r in rr)}
    num["time_structure"] = ts

    # ---- validation: combined score over the four rounds (common reference per graph)
    vr = []
    for r in VAL_RUNS:
        vr += jl(AWS / r / "validation_large.runs.jsonl")
    ref = collections.defaultdict(lambda: -1e18)
    for x in vr:
        ref[x["graph"]] = max(ref[x["graph"]], x["best_cut"])
    vs = collections.defaultdict(list)
    for x in vr:
        vs[x["config"]].append(x["best_cut"] / ref[x["graph"]])
    vsum = {c: {"mean_score": statistics.fmean(v), "runs": len(v)} for c, v in vs.items()}
    num["validation_combined"] = dict(sorted(vsum.items(), key=lambda kv: -kv[1]["mean_score"]))
    # same polish (64 chains, 2e4 tabu moves per round) at every ramp length
    ramp = [(4000, "sbts_cu_dsb4k_64_2e4"), (8000, "sbts_cu_dsb8k_64_2e4"),
            (16000, "sbts_cu_dsb16k_64_2e4"), (32000, "sbts_cu_dsb32k_64_2e4")]
    # per-graph, per-seed run lists for the ramp configurations (for error bars over seeds)
    ramp_pts = []
    for steps, c in ramp:
        xs = [x for x in vr if x["config"] == c]
        by_seed = collections.defaultdict(list)
        for x in xs:
            by_seed[x["seed"]].append(1.0 - x["best_cut"] / ref[x["graph"]])
        sm = [100 * statistics.fmean(v) for v in by_seed.values()]
        ramp_pts.append({"steps": steps, "config": c, "mean_deficit_pct": statistics.fmean(sm),
                         "seed_min": min(sm), "seed_max": max(sm), "runs": len(xs)})
    num["validation_ramp"] = ramp_pts

    # ---- amplitude-guided tabu (negative result)
    amp = {}
    for r in ("20261202-120412-npu-gset", "20261202-123306-npu-gset"):
        rows = jl(AWS / r / "validation_large.runs.jsonl")
        pairs = collections.defaultdict(dict)
        for x in rows:
            base_c = x["config"].replace("_amp", "")
            pairs[(x["graph"], x["seed"], base_c)]["amp" if x["config"].endswith("_amp") else "base"] = x
        dif = [p["amp"]["best_cut"] - p["base"]["best_cut"] for p in pairs.values() if "amp" in p and "base" in p]
        ff = [p["amp"]["free_frac_mean"] for p in pairs.values() if "amp" in p and p["amp"].get("free_frac_mean") is not None]
        amp[r] = {"pairs": len(dif), "amp_better": sum(d > 0 for d in dif), "tied": sum(d == 0 for d in dif),
                  "amp_worse": sum(d < 0 for d in dif), "mean_cut_difference": statistics.fmean(dif),
                  "free_fraction_mean": statistics.fmean(ff) if ff else None,
                  "free_fraction_range": [min(ff), max(ff)] if ff else None}
    num["amplitude_guided_tabu"] = amp

    # ---- record attempts
    rec = {}
    for r in ("20261202-110041-npu-gset", "20261202-110105-npu-gset"):
        for f in glob.glob(str(AWS / r / "record_attempts" / "*.json")):
            d = json.load(open(f))
            rec[d["instance"]] = {"seed": d["seed"], "hours": d["hours"], "best": d["best_cut_verified"],
                                  "bks": d["bks"], "trajectory": d["trajectory"], "run": r}
    num["record_attempts"] = rec

    # ---- per-instance table
    rows = []
    for i in INST:
        rows.append({"inst": i, "family": FAMILY[i], "n": NM[i][0], "m": NM[i][1], "bks": BKS[i],
                     "burer30": mean["BURER2002_30"][i], "burer300": mean["BURER2002_300"][i],
                     "dsb4k": mean["dsb4k_30"][i], "dsb32k": mean["dsb32k_30"][i],
                     "f30": mean["final2_30"][i], "f30_sd": std["final2_30"][i], "f30_best": max(pi["final2_30"][i]),
                     "f300": mean["final2_300"][i], "f300_sd": std["final2_300"][i], "f300_best": max(pi["final2_300"][i]),
                     "bls_avg": pub["BLS"][i]["f_avg"], "bls_best": pub["BLS"][i]["f_best"], "bls_t": pub["BLS"][i]["t_s"],
                     "moh_avg": pub["MOH"][i]["f_avg"], "moh_best": pub["MOH"][i]["f_best"], "moh_t": pub["MOH"][i]["t_s"]})
    num["per_instance"] = rows
    (GEN / "numbers.json").write_text(json.dumps(num, indent=1))

    # ---- markdown tables (also the source of the LaTeX tables, transcribed by hand)
    L = ["## Table 2: per-instance mean best cut (MEASURED unless marked PUBLISHED)", "",
         "| Inst | Family | n | m | BKS | BURER2002 30 s (16) | dSB-4k 30 s (10) | dSB-32k 30 s (5) | Ours 30 s (10) mean +/- sd [best] | Ours 300 s (3) mean +/- sd [best] | BLS avg (PUBLISHED, t s) | MOH avg (PUBLISHED, t s) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        bls = f"{r['bls_avg']:.1f} ({r['bls_t']:.0f})" if r["bls_avg"] else f"n/a ({r['bls_t']:.0f})"
        L.append(f"| {r['inst']} | {r['family']} | {r['n']} | {r['m']} | {r['bks']} | {r['burer30']:.1f} | {r['dsb4k']:.1f} | "
                 f"{r['dsb32k']:.1f} | {r['f30']:.1f} +/- {r['f30_sd']:.1f} [{r['f30_best']:.0f}] | "
                 f"{r['f300']:.1f} +/- {r['f300_sd']:.1f} [{r['f300_best']:.0f}] | {bls} | {r['moh_avg']:.1f} ({r['moh_t']:.0f}) |")
    L += ["", "## Table 1: mean gap to BKS over G55-G81", "", "| Method | Runs | Mean gap (%) | Std over seeds (pp) | BKS hits |", "|---|---|---|---|---|"]
    for k, v in num["methods"].items():
        sd = f"{v['std_over_seeds_pp']:.3f}" if v.get("std_over_seeds_pp") is not None else "-"
        L.append(f"| {k} | {v.get('runs', v.get('instances'))} | {v['mean_gap_pct']:.3f} | {sd} | {v.get('bks_hits', '-')} |")
    L += ["", "## Comparisons (instance means, wins/ties/losses)", "", "```", json.dumps(cmp, indent=1), "```",
          "", "## Ablations", "", "```", json.dumps(abl, indent=1), "```",
          "", "## Families", "", "```", json.dumps(num["families"], indent=1), "```",
          "", "## Time structure", "", "```", json.dumps(ts, indent=1), "```",
          "", "## Validation ramp", "", "```", json.dumps(ramp_pts, indent=1), "```",
          "", "## Amplitude-guided tabu", "", "```", json.dumps(amp, indent=1), "```",
          "", "## Record attempts", "", "```", json.dumps(rec, indent=1), "```"]
    (GEN / "tables.md").write_text("\n".join(L) + "\n")

    # ---- Figure 1: per-instance gap
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    x = np.arange(len(INST))
    series = [("MQLib BURER2002, 30 s (mean of 16)", [gap(mean["BURER2002_30"][i], i) for i in INST], "o", "#9aa0a6"),
              ("dSB 4k steps, 30 s (mean of 10)", [gap(mean["dsb4k_30"][i], i) for i in INST], "v", "#e8a33d"),
              ("BLS average (published)", [gap(pub["BLS"][i]["f_avg"], i) if pub["BLS"][i]["f_avg"] else np.nan for i in INST], "s", "#6a3d9a"),
              ("MOH average (published)", [gap(pub["MOH"][i]["f_avg"], i) for i in INST], "D", "#b15928"),
              ("Ours, 30 s (mean of 10)", [gap(mean["final2_30"][i], i) for i in INST], "^", "#1f78b4"),
              ("Ours, 300 s (mean of 3)", [gap(mean["final2_300"][i], i) for i in INST], "*", "#33a02c")]
    for lab, y, mk, col in series:
        ax.plot(x, y, mk, label=lab, color=col, ms=4.5, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(INST, rotation=0)
    ax.set_ylabel("gap to best-known cut (%)")
    ax.set_yscale("log")
    ax.grid(axis="y", which="both", alpha=0.3)
    ax.legend(ncol=3, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_gap_per_instance.pdf")
    fig.savefig(FIG / "fig_gap_per_instance.png", dpi=200)
    plt.close(fig)

    # ---- Figure 2: validation ramp length
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    st = [p["steps"] for p in ramp_pts]
    m_ = [p["mean_deficit_pct"] for p in ramp_pts]
    lo = [p["mean_deficit_pct"] - p["seed_min"] for p in ramp_pts]
    hi = [p["seed_max"] - p["mean_deficit_pct"] for p in ramp_pts]
    ax.errorbar(st, m_, yerr=[lo, hi], fmt="o-", color="#1f78b4", capsize=2, ms=4)
    ax.set_xscale("log", base=2)
    ax.set_xticks(st)
    ax.set_xticklabels(["4k", "8k", "16k", "32k"])
    ax.set_xlabel("dSB ramp length (steps)")
    ax.set_ylabel("deficit to reference cut (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ramp_validation.pdf")
    fig.savefig(FIG / "fig_ramp_validation.png", dpi=200)
    plt.close(fig)

    # ---- Figure 3: anytime mean gap (best so far) over instances and seeds
    def anytime(d, grid):
        curves = []
        for (i, s), r in d.items():
            tr = r["trajectory"]
            y = []
            for t in grid:
                best = None
                for tt, c in tr:
                    if tt <= t:
                        best = c
                y.append(gap(best, i) if best is not None else np.nan)
            curves.append(y)
        A = np.array(curves, dtype=float)
        ok = ~np.isnan(A).any(axis=0)
        out = np.full(A.shape[1], np.nan)
        out[ok] = A[:, ok].mean(axis=0)
        return out

    g30 = np.linspace(0.5, 30, 120)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot(g30, anytime(R["dsb4k_30"], g30), color="#e8a33d", label="dSB 4k steps")
    ax.plot(g30, anytime(R["dsb32k_30"], g30), color="#33a02c", ls="--", label="dSB 32k steps (no tabu)")
    ax.plot(g30, anytime(R["final2_30"], g30), color="#1f78b4", label="Ours (32k + tabu)")
    ax.plot(g30, anytime(R["BURER2002_30"], g30), color="#9aa0a6", label="BURER2002")
    ax.set_xlabel("wall-clock time (s)")
    ax.set_ylabel("mean gap, best so far (%)")
    ax.set_ylim(0.3, 2.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_anytime.pdf")
    fig.savefig(FIG / "fig_anytime.png", dpi=200)
    plt.close(fig)
    print(json.dumps({k: v for k, v in num.items() if k not in ("per_instance", "validation_combined")}, indent=1))


if __name__ == "__main__":
    main()
