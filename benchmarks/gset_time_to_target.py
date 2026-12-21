"""Quality versus time and energy on G55-G81: our time to reach published quality levels, against the
time the published solvers report.

  python benchmarks/gset_time_to_target.py --out results/gset_aws/time_to_target

For every instance and seed of the frozen solver (30 s and 300 s runs) we read the best-so-far trajectory
and record the first wall-clock time at which the cut reaches each target: the published BLS average,
the published MOH average, and the best-known cut (BKS). Energy is an upper bound for the GPU board only:
time x 70 W (Tesla T4 board power limit); host CPU power is not included.
Published comparison points (PUBLISHED, not re-run):
  BLS, MOH: average time to best per run on one Xeon E5440 core (results/gset_published/).
  Cosm (Zick, Shukla, Marakov, arXiv:2605.30355v4, Table 4 and Supplementary Table S6): TTT99 to the BKS on a
  fully loaded 2x Xeon Gold 6544Y (32 cores), with measured CPU-package energy.
Label: MEASURED (ours), PUBLISHED (others).
"""
import argparse
import collections
import glob
import importlib.util
import json
import pathlib
import statistics

ROOT = pathlib.Path(__file__).resolve().parents[1]
AWS = ROOT / "results" / "aws"
_spec = importlib.util.spec_from_file_location("gset_bks", ROOT / "ising_gpu" / "gset_bks.py")
_b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_b)
BKS = {f"G{k}": v for k, v in _b.BKS.items()}
T4_BOARD_W = 70.0
RUNS = {"30s": ["20261202-080657-npu-gset/test30/runs_sbts_final2.jsonl", "20261202-080717-npu-gset/test30/runs_sbts_final2.jsonl"],
        "300s": ["20261202-080737-npu-gset/test300/runs_sbts_final2.jsonl", "20261202-080758-npu-gset/test300/runs_sbts_final2.jsonl",
                 "20261202-080819-npu-gset/test300/runs_sbts_final2.jsonl"]}
# Cosm, arXiv:2605.30355v4: TTT99 (s) to the BKS and CPU-package energy to target (kJ), 2x Xeon Gold 6544Y
COSM = {"G60": (9.46, 4.99), "G61": (15.05, 7.97), "G64": (205.8, 108.75), "G70": (2.43, 1.24)}
# Best cuts reported for the simulated bifurcation machine (Goto et al., Sci. Adv. 2021), as tabulated in
# arXiv:2605.30355v4, Supplementary Table S5 (long runs; times not given there)
SBM_BEST = {"G60": 14186, "G61": 5796, "G64": 8739, "G70": 9578, "G72": 6982, "G77": 9904, "G81": 13992}


def ttt(traj, target):
    for t, c in traj:
        if c >= target:
            return t
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pub = json.load(open(ROOT / "results" / "gset_published" / "published_gset_55_81.json"))
    runs = {k: [json.loads(l) for p in v for f in glob.glob(str(AWS / p)) for l in open(f)] for k, v in runs_items()}
    rows = []
    for inst in sorted(BKS, key=lambda s: int(s[1:])):
        if int(inst[1:]) < 55:
            continue
        row = {"inst": inst, "bks": BKS[inst]}
        targets = {"BLS_avg": pub["BLS"][inst]["f_avg"], "MOH_avg": pub["MOH"][inst]["f_avg"], "BKS": BKS[inst]}
        for budget, rr in runs.items():
            rs = [r for r in rr if r["instance"] == inst]
            row[f"best_{budget}"] = max(r["best_cut"] for r in rs)
            for tn, tv in targets.items():
                if tv is None:
                    continue
                ts = [ttt(r["trajectory"], tv) for r in rs]
                hit = [t for t in ts if t is not None]
                row[f"{tn}_{budget}_hits"] = f"{len(hit)}/{len(ts)}"
                row[f"{tn}_{budget}_median_s"] = statistics.median(hit) if len(hit) * 2 > len(ts) else None
        row["BLS_t_s"] = pub["BLS"][inst]["t_s"]
        row["MOH_t_s"] = pub["MOH"][inst]["t_s"]
        if inst in COSM:
            row["Cosm_TTT99_BKS_s"], row["Cosm_energy_kJ"] = COSM[inst]
        if inst in SBM_BEST:
            row["SBM_best_published"] = SBM_BEST[inst]
        rows.append(row)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"label": "MEASURED (ours) / PUBLISHED (BLS, MOH, Cosm, SBM)",
                                                  "t4_board_watts_upper_bound": T4_BOARD_W, "rows": rows}, indent=1))

    def fmt(r, tn):
        s30, s300 = r.get(f"{tn}_30s_median_s"), r.get(f"{tn}_300s_median_s")
        if s30 is not None:
            return f"{s30:.0f} s ({r[f'{tn}_30s_hits']} at 30 s)"
        if s300 is not None:
            return f"{s300:.0f} s ({r[f'{tn}_300s_hits']} at 300 s)"
        h = r.get(f"{tn}_300s_hits")
        if not h:
            return "n/a"
        return "not reached in 300 s" if h.startswith("0/") else f"reached by {h} runs in 300 s"

    L = ["| Inst | Ours: time to BLS avg | BLS avg time to best (E5440 core) | Ours: time to MOH avg | MOH avg time to best | Ours: time to BKS | Cosm TTT99 to BKS (2x Xeon Gold, kJ) | Our best cut (300 s) | SBM best (published) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        cosm = f"{r['Cosm_TTT99_BKS_s']} s ({r['Cosm_energy_kJ']} kJ)" if "Cosm_TTT99_BKS_s" in r else "-"
        L.append(f"| {r['inst']} | {fmt(r, 'BLS_avg')} | {r['BLS_t_s']:.0f} s | {fmt(r, 'MOH_avg')} | {r['MOH_t_s']:.0f} s | "
                 f"{fmt(r, 'BKS')} | {cosm} | {r['best_300s']:.0f} | {r.get('SBM_best_published', '-')} |")
    L.append("")
    L.append(f"Energy bound for ours: T4 board power limit {T4_BOARD_W:.0f} W x time (30 s = 2.1 kJ, 300 s = 21 kJ), host excluded.")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def runs_items():
    return RUNS.items()


if __name__ == "__main__":
    main()
