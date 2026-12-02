"""GPU self-test of the fused CUDA tabu kernel (run on the cloud GPU before any benchmark).

Invariants checked on synthetic graphs after many iterations:
  * the tracked cut equals the cut recomputed from the spins;
  * the tracked gains equal s_i (W s)_i;
  * the chain-best cut equals the cut recomputed from the stored best state, and is
    at least the start cut.
Also reports iterations per second per chain and total, next to the PyTorch BatchedTabu.
Writes a JSON report to --out.
"""
import argparse
import json
import pathlib
import sys
import time

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ising_gpu.graph import DeviceGraph, cut_value_np  # noqa: E402
from ising_gpu.synth import random_graph, torus  # noqa: E402
from ising_gpu.tabu import BatchedTabu  # noqa: E402
from ising_gpu.tabu_cuda import CudaTabu  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rep = {"cases": []}
    ok_all = True
    for g in [torus(100, 50, True, 1), random_graph(5000, 0.001, False, 2), torus(140, 100, True, 3)]:
        dg = DeviceGraph(g)
        gen = torch.Generator(device="cuda")
        gen.manual_seed(0)
        R = 64
        S0 = torch.where(torch.rand((R, g.n), generator=gen, device="cuda") < 0.5, -1, 1).to(torch.int8)
        tmin, tspan = max(3, int(0.01 * g.n)), max(1, int(0.05 * g.n))
        res = {"graph": g.name, "n": g.n, "m": g.m}
        for name, cls, iters in (("cuda", CudaTabu, 200000), ("torch", BatchedTabu, 4096)):
            tb = cls(dg, R, gen)
            tb.load(S0.clone(), tmin, tspan)
            start = tb.best_cut.clone()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            tb.run(iters)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            best = tb.best_cut.cpu().numpy()
            bs = tb.best_s.cpu().numpy().astype(np.float64)
            errs = [abs(cut_value_np(g, bs[r]) - best[r]) for r in range(R)]
            row = {"iters": iters, "seconds": dt, "iters_per_s_per_chain": iters / dt,
                   "chain_iters_per_s": R * iters / dt, "best_mean": float(best.mean()), "best_max": float(best.max()),
                   "best_state_max_err": float(max(errs)), "best_ge_start": bool((best >= start.cpu().numpy()).all())}
            if name == "cuda":
                s = tb.s.cpu().numpy().astype(np.float64)
                cut_now = tb.cut.cpu().numpy()
                cerr = max(abs(cut_value_np(g, s[r]) - cut_now[r]) for r in range(R))
                sf = torch.from_numpy(s).float().cuda()
                h = dg.matmul(sf.T.contiguous()).T
                gerr = float((tb.g.float() - sf * h).abs().max())
                row.update({"cut_track_err": float(cerr), "gain_track_err": gerr})
                ok = cerr == 0 and gerr == 0 and max(errs) == 0 and row["best_ge_start"]
                row["ok"] = ok
                ok_all &= ok
            res[name] = row
            print(g.name, name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        rep["cases"].append(res)
    # frozen-spin mask: frozen spins must keep their start value
    g = torus(100, 50, True, 4)
    dg = DeviceGraph(g)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(1)
    S0 = torch.where(torch.rand((64, g.n), generator=gen, device="cuda") < 0.5, -1, 1).to(torch.int8)
    fz = torch.rand((64, g.n), generator=gen, device="cuda") < 0.7
    tb = CudaTabu(dg, 64, gen)
    tb.load(S0.clone(), 50, 250, frozen=fz)
    tb.run(100000)
    torch.cuda.synchronize()
    moved = bool(((tb.s != S0) & fz).any())
    bmoved = bool(((tb.best_s != S0) & fz).any())
    sf = tb.s.float()
    gerr = float((tb.g.float() - sf * dg.matmul(sf.T.contiguous()).T).abs().max())
    okf = (not moved) and (not bmoved) and gerr == 0
    rep["frozen_mask_test"] = {"frozen_moved": moved, "best_frozen_moved": bmoved, "gain_err": gerr, "ok": okf}
    print("frozen mask test", rep["frozen_mask_test"], flush=True)
    ok_all &= okf
    rep["all_ok"] = ok_all
    rep["gpu"] = torch.cuda.get_device_name(0)
    pathlib.Path(args.out).write_text(json.dumps(rep, indent=1))
    print("ALL_OK" if ok_all else "FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
