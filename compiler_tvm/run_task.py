"""Head-to-head on one CPU: in-house analytic scheduler vs TVM MetaSchedule (tuned).

For every task:
  1. ours: analytic model ranks the template space, the top-k candidates are compiled
     and measured (same evaluator settings as the MetaSchedule local runner:
     number=3, repeat=1, min_repeat_ms=100), then a model-ranked refinement round
     around the two best measured candidates. Tuning time = model + compile + measure.
  2. MetaSchedule (tune_tir, default post-order-apply space, evolutionary search, XGB
     cost model, 64 candidates per round) for --ms-trials trials per seed. A measure
     callback logs every trial (wall time, run_secs) and snapshots the best module at
     trial checkpoints and at ours' tuning time (equal tuning time).
  3. Final evaluation: every selected module is rebuilt, checked against NumPy, and
     timed in interleaved rounds (median of rounds of time_evaluator medians).

  python compiler_tvm/run_task.py --tasks bert_qkvo_128x768x768 --ms-trials 2000 --ms-seeds 0,1,2 --out OUT
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import tvm  # noqa: E402
from tvm.ir.utils import derived_object  # noqa: E402
from tvm.s_tir import meta_schedule as ms  # noqa: E402
from tvm.s_tir.meta_schedule.measure_callback import PyMeasureCallback  # noqa: E402

from compiler_tvm.analytic import MACHINES, Model, apply_schedule, v3_plan  # noqa: E402
from compiler_tvm.workloads import BY_NAME, TASKS, TASKS_V2, TASKS_V3, build_te, reference  # noqa: E402

CHECKPOINTS = (32, 64, 128, 256, 512, 1000, 2000)


def cpu_mcpu():
    info = pathlib.Path("/proc/cpuinfo").read_text() if pathlib.Path("/proc/cpuinfo").exists() else ""
    if "AuthenticAMD" in info and "avx512f" in info:
        return "znver4", "zen4"
    if "GenuineIntel" in info and "amx_tile" in info:
        return "sapphirerapids", "spr"
    return os.environ.get("TVM_MCPU", "znver4"), "zen4"


def make_args(shapes, seed=0):
    rng = np.random.default_rng(seed)
    arrs = [rng.standard_normal(s).astype("float32") for s in shapes[:-1]]
    return arrs


def to_dev(arrs, out_shape, dev):
    return [tvm.runtime.tensor(a, dev) for a in arrs] + [tvm.runtime.tensor(np.zeros(out_shape, "float32"), dev)]


def time_mod(lib, targs, number=3, repeat=1, min_repeat_ms=100):
    f = lib.mod.time_evaluator("main", tvm.cpu(), number=number, repeat=repeat, min_repeat_ms=min_repeat_ms)
    lib(*targs)  # warm-up
    return [float(x) for x in f(*targs).results]


@derived_object
class TrialLog(PyMeasureCallback):
    def __init__(self, t0, eq_time, path):
        self.t0, self.eq_time, self.path = t0, eq_time, path
        self.n = 0
        self.best = float("inf")
        self.best_mod = None
        self.snap = {}
        self.eq_snap = None
        self.first_batch_t = None
        self.f = open(path, "w")

    def apply(self, task_scheduler, task_id, measure_candidates, builder_results, runner_results):
        try:
            self._apply(measure_candidates, builder_results, runner_results)
        except Exception as e:  # never abort tuning because of logging
            self.f.write(json.dumps({"callback_error": repr(e)[:300]}) + "\n")

    def _apply(self, measure_candidates, builder_results, runner_results):
        now = time.perf_counter() - self.t0
        if self.first_batch_t is None:
            self.first_batch_t = now
        if self.eq_snap is None and now > self.eq_time:
            # best among trials that finished before ours' tuning time (None if no batch finished in time)
            self.eq_snap = (self.n, self.best, self.best_mod)
        for cand, br, rr in zip(measure_candidates, builder_results, runner_results):
            self.n += 1
            secs = None
            if rr.error_msg is None and rr.run_secs is not None:
                secs = statistics.mean(float(getattr(x, "value", x)) for x in rr.run_secs)
            if secs is not None and secs < self.best:
                self.best = secs
                self.best_mod = cand.sch.mod
            self.f.write(json.dumps({"trial": self.n, "t": round(now, 3), "run_s": secs,
                                     "err": None if rr.error_msg is None else str(rr.error_msg)[:200]}) + "\n")
            if self.n in CHECKPOINTS:
                self.snap[self.n] = (self.best, self.best_mod)
        self.f.flush()


def run_ours(task, f, shapes, out, pad, target, machine, k, refine, seed, targs, version="v1", search_budget=96):
    t0 = time.perf_counter()
    # "v3rand" = ablation of the analytic model: same template, padding, packing, trial budget and
    # local-search moves as v3, but candidates are drawn uniformly at random and visited in random
    # order instead of being ranked by the model
    ablate = version.endswith("rand")
    version = version[:-4] if ablate else version
    rng = random.Random(1234 + seed)
    spec_m = v3_plan(task.spec, task.kind, machine.lanes)[0] if version == "v3" else task.spec
    model = Model(spec_m, machine)
    if ablate:
        opts = model.axis_options()
        axes = model.saxes + model.raxes
        ranked0, guard = [], 0
        while len(ranked0) < max(1, k // 2) and guard < 100000:
            guard += 1
            c = {a: rng.choice(opts[a]) for a in axes}
            if model.regs_ok(c) and c not in [x for _, x in ranked0]:
                ranked0.append((model.predict(c), c))
        stats = {"mode": "random (model ablation)"}
        ranked = [(p, {**c, "_unroll": u}) for p, c in ranked0 for u in (0, 64)]
    elif version in ("v2", "v3"):  # half as many tile configs, each measured with and without the unroll pragma
        ranked0, stats = model.search(k=max(1, k // 2), seed=seed)
        ranked = [(p, {**c, "_unroll": u}) for p, c in ranked0 for u in (0, 64)]
    else:
        ranked, stats = model.search(k=k, seed=seed)
    trials = []
    best = (float("inf"), None, None)
    tried = set()

    def measure(cfg, pred, stage):
        nonlocal best
        key = tuple(sorted(cfg.items()))
        if key in tried:
            return
        tried.add(key)
        try:
            sch = apply_schedule(f, task.spec, cfg, out, pad, lanes=machine.lanes, version=version, kind=task.kind)
            lib = tvm.compile(sch.mod, target=target)
            secs = statistics.mean(time_mod(lib, targs))
            err = None
        except Exception as e:  # invalid candidate: recorded, not fatal
            secs, err, lib = None, repr(e)[:200], None
        trials.append({"stage": stage, "cfg": {a: (list(v) if isinstance(v, tuple) else v) for a, v in cfg.items()},
                       "pred_s": pred, "run_s": secs,
                       "t": round(time.perf_counter() - t0, 3), "err": err})
        if secs is not None and secs < best[0]:
            best = (secs, cfg, lib)

    for pred, cfg in ranked:
        measure(cfg, pred, "model_topk")
    if version == "v3":
        # short measured local search: neighbours (tile moves and unroll toggle) of the 3 best
        # measured candidates, ordered by the model, 8 per round; stop at search_budget trials
        # or after 3 rounds without a >0.5% improvement
        stale = 0
        while len(trials) < search_budget and stale < 3:
            before = best[0]
            top = sorted((t for t in trials if t["run_s"] is not None), key=lambda t: t["run_s"])[:3]
            pool = {}
            for t in top:
                base = {a: (tuple(v) if isinstance(v, list) else v) for a, v in t["cfg"].items()}
                nbs = model.neighbors(base) + [{**base, "_unroll": 64 if base.get("_unroll", 0) == 0 else 0},
                                               {**base, "_unroll": 16}]
                for nb in nbs:
                    if model.regs_ok(nb) and tuple(sorted(nb.items())) not in tried:
                        pool[tuple(sorted(nb.items()))] = nb
            if not pool:
                break
            if ablate:
                vals = list(pool.values())
                rng.shuffle(vals)
                cands = [(model.predict(nb), nb) for nb in vals[:8]]
            else:
                cands = sorted(((model.predict(nb), nb) for nb in pool.values()), key=lambda x: x[0])[:8]
            for pred, nb in cands:
                measure(nb, pred, "local_search")
            stale = stale + 1 if best[0] > before * 0.995 else 0
        refine = 0
    if refine:
        measured = sorted((t for t in trials if t["run_s"] is not None), key=lambda t: t["run_s"])[:2]
        pool = {}
        for t in measured:
            base = {a: (tuple(v) if isinstance(v, list) else v) for a, v in t["cfg"].items()}
            for nb in model.neighbors(base):
                if model.regs_ok(nb):
                    pool[tuple(sorted(nb.items()))] = nb
        cands = sorted(((model.predict(nb), nb) for nb in pool.values()), key=lambda x: x[0])
        n = 0
        for pred, nb in cands:
            if tuple(sorted(nb.items())) in tried:
                continue
            measure(nb, pred, "refine")
            n += 1
            if n >= refine:
                break
    tune_s = time.perf_counter() - t0
    return {"version": version + ("rand" if ablate else ""), "tune_s": tune_s, "model_stats": stats, "trials": trials, "best_run_s": best[0],
            "best_cfg": {a: (list(v) if isinstance(v, tuple) else v) for a, v in best[1].items()}}, best[2], best[1]


def run_ms(f, target, trials, seed, eq_time, workdir, cost_model="xgb"):
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    log = TrialLog(t0, eq_time, str(workdir / "trials.jsonl"))
    callbacks = list(ms.MeasureCallback.create("default")) + [log]
    db = ms.tir_integration.tune_tir(f, target, str(workdir), max_trials_global=trials, num_trials_per_iter=64,
                                     seed=seed, measure_callbacks=callbacks, cost_model=cost_model)
    tune_s = time.perf_counter() - t0
    log.f.close()
    sch = ms.tir_integration.compile_tir(db, f, target)
    snaps = {f"trials_{n}": {"runner_s": b, "mod": m} for n, (b, m) in log.snap.items()}
    if log.eq_snap is not None and log.eq_snap[2] is not None:
        snaps["equal_time"] = {"runner_s": log.eq_snap[1], "mod": log.eq_snap[2], "trials": log.eq_snap[0]}
    else:  # no batch had finished at ours' tuning time: take the first batch and say so
        snaps["equal_time"] = {"runner_s": log.snap.get(64, (None, None))[0], "mod": log.snap.get(64, (None, None))[1],
                               "trials": 64, "note": f"first batch finished at {log.first_batch_t:.1f}s > ours {eq_time:.1f}s"}
    snaps["final"] = {"runner_s": log.best, "mod": sch.mod}
    return {"tune_s": tune_s, "trials_run": log.n, "first_batch_s": log.first_batch_t,
            "best_runner_s": log.best}, snaps


def final_eval(mods, target, shapes, task, rounds):
    dev = tvm.cpu()
    arrs = make_args(shapes, seed=123)
    ref = reference(task, arrs)
    libs, res = {}, {}
    for name, mod in mods.items():
        lib = tvm.compile(mod, target=target)
        targs = to_dev(arrs, shapes[-1], dev)
        lib(*targs)
        err = float(np.max(np.abs(targs[-1].numpy() - ref)) / (np.max(np.abs(ref)) + 1e-12))
        libs[name] = (lib, targs)
        res[name] = {"rel_err": err, "correct": err < 1e-4, "rounds": []}
    for _ in range(rounds):
        for name, (lib, targs) in libs.items():
            f = lib.mod.time_evaluator("main", dev, number=1, repeat=5, min_repeat_ms=50)
            res[name]["rounds"].append(statistics.median(float(x) for x in f(*targs).results))
    for name in res:
        r = res[name]["rounds"]
        res[name]["median_s"] = statistics.median(r)
        res[name]["gflops"] = task.flops / res[name]["median_s"] / 1e9
    return res


def env_info(mcpu):
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
    except Exception:
        commit = os.environ.get("CODE_COMMIT", "unknown")
    cpu = ""
    if pathlib.Path("/proc/cpuinfo").exists():
        for ln in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if ln.startswith("model name"):
                cpu = ln.split(":", 1)[1].strip()
                break
    return {"git_commit": commit, "python": platform.python_version(), "tvm": tvm.__version__, "numpy": np.__version__,
            "cpu": cpu, "nproc": os.cpu_count(), "mcpu": mcpu, "TVM_NUM_THREADS": os.environ.get("TVM_NUM_THREADS"),
            "instance_type": os.environ.get("INSTANCE_TYPE"), "platform": platform.platform()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--ms-trials", type=int, default=2000)
    ap.add_argument("--ms-seeds", default="0,1,2")
    ap.add_argument("--ours-k", type=int, default=24)
    ap.add_argument("--ours-refine", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--ours-versions", default="v1", help="comma list of template versions (v1, v2, v3, v3rand)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the in-house search (model search sampling, ablation)")
    ap.add_argument("--ms-db-from", default=None, help="folder <task>/seed<k>/ with finished MetaSchedule databases")
    ap.add_argument("--ms-warm-from", default=None,
                    help="folder with finished MetaSchedule databases of OTHER tasks: pretrain the XGB cost model on them")
    ap.add_argument("--ms-warm-max-per-db", type=int, default=400)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    names = [t.name for t in TASKS] if args.tasks == "all" else (
        [t.name for t in TASKS_V2] if args.tasks == "v2" else (
            [t.name for t in TASKS_V3] if args.tasks == "v3" else args.tasks.split(",")))
    seeds = [] if args.ms_seeds in ("", "none") else [int(s) for s in args.ms_seeds.split(",") if s != ""]
    mcpu, mname = cpu_mcpu()
    machine = MACHINES[mname]
    ncores = int(os.environ.get("TVM_NUM_THREADS", os.cpu_count()))
    machine.cores = ncores
    target = tvm.target.Target({"kind": "llvm", "mcpu": mcpu, "num-cores": ncores})
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    warm_path = None
    if args.ms_warm_from:
        from compiler_tvm import warm_cost_model
        warm_path = str(out / "warm_xgb.model")
        if not pathlib.Path(warm_path).exists():
            info = warm_cost_model.pretrain(args.ms_warm_from, target, warm_path, max_per_db=args.ms_warm_max_per_db)
            print(f"warm cost model: {info}", flush=True)
    for name in names:
        task = BY_NAME[name]
        path = out / f"{name}.json"
        if path.exists():
            continue
        f, shapes, oname, pad = build_te(task)
        dev = tvm.cpu()
        targs = to_dev(make_args(shapes), shapes[-1], dev)
        mods, ours_all = {}, {}
        for ver in args.ours_versions.split(","):
            res, _, cfg_best = run_ours(task, f, shapes, oname, pad, target, machine, args.ours_k,
                                        args.ours_refine, args.seed, targs, version=ver)
            ours_all[ver] = res
            key = "ours" if ver == "v1" else f"ours_{ver}"
            mods[key] = apply_schedule(f, task.spec, cfg_best, oname, pad, lanes=machine.lanes,
                                       version=ver[:-4] if ver.endswith("rand") else ver, kind=task.kind).mod
            print(f"[{name}] ours {ver} tune {res['tune_s']:.1f}s best {res['best_run_s'] * 1e3:.4f} ms", flush=True)
        ours = ours_all.get("v1", next(iter(ours_all.values())))
        ref_tune = ours["tune_s"]
        ms_info = {}
        for sd in seeds:
            prior = pathlib.Path(args.ms_db_from) / name / f"seed{sd}" if args.ms_db_from else None
            if prior is not None and (prior / "database_tuning_record.json").exists():
                # reuse a finished MetaSchedule run (same instance type) and re-measure its best schedule here
                db = ms.database.JSONDatabase(str(prior / "database_workload.json"),
                                              str(prior / "database_tuning_record.json"), allow_missing=False)
                sch = ms.tir_integration.compile_tir(db, f, target)
                mods[f"ms_seed{sd}_final"] = sch.mod
                ms_info[f"seed{sd}"] = {"reused_from": str(prior), "tune_s": None, "trials_run": None}
                continue
            if args.ms_trials <= 0:
                continue  # reuse-only mode and no stored database for this task/seed
            cm = "xgb"
            if warm_path is not None:
                from compiler_tvm import warm_cost_model
                cm = warm_cost_model.load(warm_path)  # fresh copy per seed: seeds stay independent
            info, snaps = run_ms(f, target, args.ms_trials, sd, ref_tune, out / "ms" / name / f"seed{sd}", cost_model=cm)
            info["cost_model"] = "warm-xgb" if warm_path is not None else "xgb"
            info["snapshots"] = {k: {kk: vv for kk, vv in v.items() if kk != "mod"} for k, v in snaps.items()}
            ms_info[f"seed{sd}"] = info
            for k, v in snaps.items():
                if v.get("mod") is not None:
                    mods[f"ms_seed{sd}_{k}"] = v["mod"]
            print(f"[{name}] MS seed {sd}: {info['trials_run']} trials in {info['tune_s']:.0f}s, "
                  f"runner best {info['best_runner_s'] * 1e3:.4f} ms", flush=True)
        ev = final_eval(mods, target, shapes, task, args.rounds)
        rec = {"task": name, "group": task.group, "shape": task.shape, "flops": task.flops,
               "machine_model": machine.to_dict(), "ours": ours, "ours_versions": ours_all,
               "metaschedule": ms_info, "final_eval": ev,
               "settings": vars(args), "environment": env_info(mcpu),
               "date_utc": datetime.now(timezone.utc).isoformat(),
               "label": "MEASURED (wall clock on AWS CPU; same PrimFunc, same TVM code generator)"}
        path.write_text(json.dumps(rec, indent=1))
        line = " ".join(f"{k}={v['median_s'] * 1e3:.4f}" for k, v in ev.items())
        print(f"[{name}] final (ms): {line}", flush=True)


if __name__ == "__main__":
    main()
