"""Tuning time versus schedule speed on held-out set 3: analytic v3 against cold and warm MetaSchedule.

  python compiler_tvm/pareto_tuning.py --out results/tvm_head_to_head/pareto_set3

Speed is relative to the cold MetaSchedule 2000-trial schedule (mean over its 3 seeds) of the same task,
measured in the same final interleaved re-measurement as the schedule itself; values > 1 are faster.
Each curve point is the geometric mean over the 7 held-out tasks and 3 seeds at a trial snapshot, plotted
at the median elapsed tuning time of that snapshot. vit_qk (a development task for v3) is excluded.
Label: MEASURED. Needs numpy and matplotlib.
"""
import argparse
import glob
import json
import math
import pathlib
import statistics

ROOT = pathlib.Path(__file__).resolve().parents[1]
COLD = ["20261202-112320-npu-tvm", "20261202-112342-npu-tvm", "20261202-112403-npu-tvm"]
WARM = ["20261221-002440-npu-tvm"]
DEV = {"vit_qk_12x197x197x64"}
SNAPS = [32, 64, 128, 256, 512, 1000, 2000]


def load(runs):
    out = {}
    for r in runs:
        for f in glob.glob(str(ROOT / "results" / "aws" / r / "tvm" / "*.json")):
            d = json.load(open(f))
            if "final_eval" in d and d["task"] not in DEV:
                out[d["task"]] = (d, pathlib.Path(f).parent)
    return out


def trial_time(folder, task, seed, k):
    p = folder / "ms" / task / seed / "trials.jsonl"
    for ln in open(p):
        x = json.loads(ln)
        if x["trial"] == k:
            return x["t"]
    return None


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def curve(data, ref):
    pts = []
    for k in SNAPS:
        rel, ts = [], []
        for task, (d, folder) in data.items():
            ev = d["final_eval"]
            for s in d["metaschedule"]:
                e = ev.get(f"ms_{s}_trials_{k}")
                if e is None:
                    continue
                rel.append(ref[task] / e["median_s"])
                t = trial_time(folder, task, s, k)
                if t is not None:
                    ts.append(t)
        if rel and len(rel) == 3 * len(data):
            pts.append({"trials": k, "median_time_s": statistics.median(ts), "geomean_speed_vs_ms2000": gmean(rel)})
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cold, warm = load(COLD), load(WARM)
    ref = {t: statistics.fmean(d["final_eval"][f"ms_{s}_final"]["median_s"] for s in d["metaschedule"])
           for t, (d, _) in cold.items()}
    res = {"label": "MEASURED", "tasks": sorted(cold), "cold": curve(cold, ref), "warm": curve(warm, ref)}
    v3c = [ref[t] / d["final_eval"]["ours_v3"]["median_s"] for t, (d, _) in cold.items()]
    v3w = [ref[t] / d["final_eval"]["ours_v3"]["median_s"] for t, (d, _) in warm.items()]
    res["v3_cold_run"] = {"median_tune_s": statistics.median(d["ours_versions"]["v3"]["tune_s"] for d, _ in cold.values()),
                          "geomean_speed_vs_ms2000": gmean(v3c)}
    res["v3_warm_run"] = {"median_tune_s": statistics.median(d["ours_versions"]["v3"]["tune_s"] for d, _ in warm.values()),
                          "geomean_speed_vs_ms2000": gmean(v3w)}
    wk = json.load(open(ROOT / "results" / "aws" / WARM[0] / "tvm" / "warm_xgb.model.json"))
    res["warm_pretraining"] = {"seconds_on_instance": wk["seconds"], "records": wk["records"], "databases": wk["databases"],
                               "note": "training data = 66 cold MetaSchedule runs of sets 1 and 2 (22 tasks x 3 seeds x "
                                       "2000 trials, about 15 min each on the same instance type)"}
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for name, col in (("cold", "#9aa0a6"), ("warm", "#1f78b4")):
        p = res[name]
        ax.plot([x["median_time_s"] for x in p], [x["geomean_speed_vs_ms2000"] for x in p], "o-", color=col, ms=3,
                label=f"MetaSchedule, {name} XGB model")
    ax.plot([res["v3_cold_run"]["median_tune_s"]], [res["v3_cold_run"]["geomean_speed_vs_ms2000"]], "*", color="#e31a1c", ms=9,
            label="analytic v3 (run with cold MS)")
    ax.plot([res["v3_warm_run"]["median_tune_s"]], [res["v3_warm_run"]["geomean_speed_vs_ms2000"]], "*", color="#fb9a99", ms=9,
            label="analytic v3 (run with warm MS)")
    ax.set_xscale("log")
    ax.set_xlabel("tuning time per task (s)")
    ax.set_ylabel("speed vs cold MS-2000 (geomean)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "pareto_set3.pdf")
    fig.savefig(out / "pareto_set3.png", dpi=200)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
