"""
Multi-instance, multi-seed rerun of the bSBA scaling benchmark (32-256 spins).

Resolves the conflict between two single-instance artifacts:
  * results/bsba_scaling/scaling_results.json (commit f2d811e, produced by the
    pre-fix code whose "gradient" climbed the energy): n=256 quality 1.0106;
  * a later run of the sign-fixed script (benchmarks/bsba_scaling.py), whose
    output was written outside the repository: n=256 quality 0.9637.

Protocol (fixed before running, no tuning on these instances):
  * sizes n in {32, 64, 128, 256}; 10 random Gaussian Ising instances per size
    (instance seeds 0..9, same generator as bsba_scaling.py);
  * 5 solver seeds per instance; each solver seed s uses the restart seed ramp
    1000*s + (0..7) for bSBA and seed s for SA;
  * solvers (CPU, NumPy, single thread, same code paths as bsba_scaling.py):
      - bsba_fixed : sign-fixed bSBA, best of 8 restarts x 150 steps + 1-opt polish
      - bsba_legacy: the pre-fix bSBA (gradient sign as in commit f2d811e), same budget
      - sa_400     : SA, 400 sweeps (the original baseline)
      - sa_matched : SA whose sweep count is set so that its wall clock matches
                     bsba_fixed on the same instance (equal-time comparison)
      - bsb_goto   : standard ballistic SB (Goto et al., Sci. Adv. 2021 schedule:
                     a0=1, a(t) linear 0->1, dt=1.25, c0=0.5*sqrt(N-1)/||J||_F),
                     best of 8 restarts x 150 steps + the same 1-opt polish
  * reference energy per instance = best energy seen by any solver or by a long
    SA run (4000 sweeps, 3 seeds). Gap = (E - E_ref)/|E_ref|.
  * quality ratio = E_solver / E_sa400 (both negative; >1 means solver better).

Every per-run value is written to results/bsba_scaling/multiseed_rerun.json.
"""
import argparse
import json
import pathlib
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[1]


def make_random_ising(n, seed=42):
    rng = np.random.default_rng(seed)
    J = rng.standard_normal((n, n))
    J = (J + J.T) / 2.0
    np.fill_diagonal(J, 0.0)
    return J


def ising_energy(x, J):
    return -0.5 * float(x @ J @ x)


def simulated_annealing(J, n_sweeps=400, seed=42):
    rng = np.random.default_rng(seed)
    n = len(J)
    x = rng.choice([-1, 1], size=n).astype(float)
    E = ising_energy(x, J)
    best_E = E
    T0, T_min = 2.0, 0.01
    for sweep in range(n_sweeps):
        T = T0 * (T_min / T0) ** (sweep / n_sweeps)
        for _ in range(n):
            i = rng.integers(n)
            dE = 2 * x[i] * float(J[i] @ x)
            if dE < 0 or rng.random() < np.exp(-dE / max(T, 1e-10)):
                x[i] *= -1
                E += dE
        if E < best_E:
            best_E = E
    return best_E


def bsba_single(J, n_steps=150, seed=42, legacy_sign=False):
    rng = np.random.default_rng(seed)
    n = len(J)
    x = rng.standard_normal(n)
    v = np.zeros(n)
    dt, c0, xi = 0.1, 0.5, 0.7
    c = c0 / n_steps
    for t in range(1, n_steps + 1):
        grad = (-J @ x) if legacy_sign else (J @ x)
        x += dt * v
        v += dt * (-c * t * x - xi * v + grad)
        wall = np.abs(x) > 1.0
        x[wall] = np.sign(x[wall])
        v[wall] = 0.0
    x_bin = np.sign(x)
    x_bin[x_bin == 0] = 1.0
    return x_bin


def bsb_goto(J, n_steps=150, seed=42):
    """Standard ballistic SB (Goto, Endo, Suzuki et al., Sci. Adv. 7, eabe7953, 2021)."""
    rng = np.random.default_rng(seed)
    n = len(J)
    a0, dt = 1.0, 1.25
    c0 = 0.5 * np.sqrt(n - 1) / np.sqrt(float((J * J).sum()))
    x = 0.02 * (rng.random(n) - 0.5)
    y = 0.02 * (rng.random(n) - 0.5)
    for t in range(n_steps):
        a = a0 * t / n_steps
        y += (-(a0 - a) * x + c0 * (J @ x)) * dt
        x += a0 * y * dt
        wall = np.abs(x) > 1.0
        x[wall] = np.sign(x[wall])
        y[wall] = 0.0
    x_bin = np.sign(x)
    x_bin[x_bin == 0] = 1.0
    return x_bin


def one_opt_polish(x, J, budget=400):
    x = x.copy()
    E = ising_energy(x, J)
    improved = True
    flips = 0
    while improved and flips < budget:
        improved = False
        for i in range(len(x)):
            dE = 2 * x[i] * float(J[i] @ x)
            if dE < 0:
                x[i] *= -1
                E += dE
                improved = True
                flips += 1
    return E


def best_of_restarts(J, seeds, kind):
    best = float("inf")
    for s in seeds:
        if kind == "bsba_fixed":
            xb = bsba_single(J, 150, s, legacy_sign=False)
        elif kind == "bsba_legacy":
            xb = bsba_single(J, 150, s, legacy_sign=True)
        else:
            xb = bsb_goto(J, 150, s)
        best = min(best, one_opt_polish(xb, J, budget=400))
    return best


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def msd(v):
    return {"mean": statistics.fmean(v), "std": statistics.stdev(v) if len(v) > 1 else 0.0,
            "min": min(v), "max": max(v), "n": len(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[32, 64, 128, 256])
    ap.add_argument("--instances", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=str(_ROOT / "results" / "bsba_scaling" / "multiseed_rerun.json"))
    args = ap.parse_args()

    runs = []
    refs = {}
    for n in args.sizes:
        for inst in range(args.instances):
            J = make_random_ising(n, seed=inst)
            inst_runs = []
            for s in range(args.seeds):
                ramp = [1000 * (s + 1) + k for k in range(8)]
                row = {"n": n, "instance_seed": inst, "solver_seed": s}
                for kind in ("bsba_fixed", "bsba_legacy", "bsb_goto"):
                    t0 = time.perf_counter()
                    e = best_of_restarts(J, ramp, kind)
                    row[kind] = {"energy": e, "time_s": time.perf_counter() - t0}
                t0 = time.perf_counter()
                e = simulated_annealing(J, 400, seed=s)
                t_sa = time.perf_counter() - t0
                row["sa_400"] = {"energy": e, "time_s": t_sa}
                sweeps = max(1, int(round(400 * row["bsba_fixed"]["time_s"] / t_sa)))
                t0 = time.perf_counter()
                e = simulated_annealing(J, sweeps, seed=s)
                row["sa_matched"] = {"energy": e, "time_s": time.perf_counter() - t0, "sweeps": sweeps}
                inst_runs.append(row)
            ref = min(min(r[k]["energy"] for k in ("bsba_fixed", "bsba_legacy", "bsb_goto", "sa_400", "sa_matched"))
                      for r in inst_runs)
            for s in range(3):
                ref = min(ref, simulated_annealing(J, 4000, seed=100 + s))
            refs[f"{n}/{inst}"] = ref
            for r in inst_runs:
                r["reference_energy"] = ref
            runs.extend(inst_runs)
            print(f"n={n} inst={inst} ref={ref:.3f} " + " ".join(
                f"{k}={statistics.fmean(r[k]['energy'] for r in inst_runs):.2f}"
                for k in ("bsba_fixed", "bsba_legacy", "bsb_goto", "sa_400", "sa_matched")), flush=True)

    solvers = ("bsba_fixed", "bsba_legacy", "bsb_goto", "sa_400", "sa_matched")
    summary = {}
    for n in args.sizes:
        rs = [r for r in runs if r["n"] == n]
        summary[str(n)] = {}
        for k in solvers:
            q = [r[k]["energy"] / r["sa_400"]["energy"] for r in rs]
            gap = [(r[k]["energy"] - r["reference_energy"]) / abs(r["reference_energy"]) for r in rs]
            hit = [abs(r[k]["energy"] - r["reference_energy"]) < 1e-9 for r in rs]
            tms = [1000 * r[k]["time_s"] for r in rs]
            summary[str(n)][k] = {
                "quality_ratio_vs_sa400": msd(q),
                "gap_to_reference": msd(gap),
                "fraction_reaching_reference": sum(hit) / len(hit),
                "time_ms": msd(tms),
                "fraction_better_than_sa400": sum(r[k]["energy"] < r["sa_400"]["energy"] - 1e-9 for r in rs) / len(rs),
            }
        print(f"\nn={n}")
        for k in solvers:
            s = summary[str(n)][k]
            print(f"  {k:12s} Q={s['quality_ratio_vs_sa400']['mean']:.4f}+/-{s['quality_ratio_vs_sa400']['std']:.4f} "
                  f"gap={100*s['gap_to_reference']['mean']:.2f}% hit={s['fraction_reaching_reference']:.2f} "
                  f"t={s['time_ms']['mean']:.1f}ms better_than_SA400={s['fraction_better_than_sa400']:.2f}")

    out = {
        "description": "Multi-instance multi-seed rerun of the bSBA scaling benchmark (random Gaussian Ising, n=32..256)",
        "label": "SYNTHETIC (random instances) / MEASURED wall clock on CPU",
        "command": "python benchmarks/bsba_scaling_multiseed.py " + " ".join(sys.argv[1:]),
        "git_commit": git_commit(),
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "platform": platform.platform(), "processor": platform.processor()},
        "protocol": {"sizes": args.sizes, "instance_seeds": list(range(args.instances)),
                     "solver_seeds": list(range(args.seeds)), "restarts": 8, "steps": 150,
                     "polish_budget_flips": 400, "reference": "min over all runs + SA 4000 sweeps x 3 seeds"},
        "summary": summary,
        "runs": runs,
    }
    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print("saved", p.relative_to(_ROOT) if p.is_relative_to(_ROOT) else p)


if __name__ == "__main__":
    main()
