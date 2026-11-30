"""Gap between the polyhedral tiling engine's DRAM traffic and an Orojenesis-style
mapping lower bound, on the standard layer shapes of benchmarks/real_workload_benchmark.py.

Orojenesis (Huang, Emer et al., ISCA 2024) bounds off-chip traffic of one einsum as a
function of on-chip buffer capacity by searching every single-level mapping (tile sizes
x loop permutations) and keeping, for each capacity, the minimum backing-store traffic.
Any mapper that uses one buffer level of that capacity cannot do better. This file is an
in-house re-implementation of that bound for GEMM (Orojenesis' code is not used):

  * buffer holds one tile of each tensor: A[Ti,Tk] (1 B), B[Tk,Tj] (1 B), C[Ti,Tj] (4 B);
    capacity constraint Ti*Tk + Tk*Tj + 4*Ti*Tj <= S bytes;
  * tile sizes need not divide the dimensions (ceil trip counts, edge tiles counted at
    their true size), all 6 permutations of the outer (m, n, k) tile loops;
  * a tensor tile is re-fetched each time a loop it depends on advances, unless every
    loop below its innermost relevant loop is irrelevant to it (the standard reuse rule);
  * C: if the k loop sits above an m or n loop, partial sums are written back and read
    again (4 B each way); otherwise C is written exactly once;
  * tile-size candidates per dimension: every integer up to 64, every multiple of 4 up
    to 512, every multiple of 16 up to the dimension, every divisor, and the full
    dimension. (Restricting candidates can only raise the minimum, so the reported
    bound is a valid upper estimate of the exact mapspace minimum; the dense
    candidate grid keeps that slack small; see `grid_check` in the JSON.)

Also reported: the compulsory traffic (every tensor moved once, MK + KN + 4MN bytes),
which is the floor for an unbounded buffer, and the engine's own traffic both from
its closed-form model and re-evaluated under the exact ceil model above.
Label: MODEL (analytical traffic model, no hardware).
"""
import itertools
import json
import pathlib
import platform
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "implementations" / "v1_polyhedral_loop_tiling"))
from polyhedral_tiling_engine import PolyhedralTilingEngine  # noqa: E402

BA, BB, BC = 1, 1, 4
LAYERS = [
    ("ResNet50 L1 conv1 112x112 3x3x3->64", 12544, 64, 147),
    ("ResNet50 L2 conv 56x56 3x3x64->64", 3136, 64, 576),
    ("ResNet50 L3 conv 28x28 3x3x128->128", 784, 128, 1152),
    ("ResNet50 L4 conv 14x14 3x3x256->256", 196, 256, 2304),
    ("ResNet50 L5 conv 7x7 3x3x512->512", 49, 512, 4608),
    ("ResNet50 1x1 proj 56x56 64->256", 3136, 256, 64),
    ("MobileNetV2 PW 112x112 32->16", 12544, 16, 32),
    ("ViT-B attn proj 197 768->768", 197, 768, 768),
    ("GPT-2 FC1 1024 768->3072", 1024, 3072, 768),
    ("Synthetic 1024^3 INT8 GEMM", 1024, 1024, 1024),
]


def candidates(d):
    c = set(range(1, min(d, 64) + 1)) | set(range(4, min(d, 512) + 1, 4)) | set(range(16, d + 1, 16))
    c |= {x for x in range(1, int(d ** 0.5) + 1) if d % x == 0} | {d // x for x in range(1, int(d ** 0.5) + 1) if d % x == 0}
    c.add(d)
    return np.array(sorted(x for x in c if x <= d), dtype=np.int64)


def traffic(M, N, K, Ti, Tj, Tk, perm):
    """Exact DRAM bytes for tile sizes (broadcastable arrays) and outer-loop order perm
    (tuple of 'm','n','k', outermost first)."""
    Nm, Nn, Nk = -(-M // Ti), -(-N // Tj), -(-K // Tk)
    trips = {"m": Nm, "n": Nn, "k": Nk}
    dep = {"A": ("m", "k"), "B": ("k", "n"), "C": ("m", "n")}

    def fetch_mult(t):
        # number of times the whole tensor is streamed = product of trips of loops that are
        # irrelevant to t but sit above t's innermost relevant loop
        inner = max(i for i, L in enumerate(perm) if L in dep[t])
        mult = 1
        for i, L in enumerate(perm[:inner]):
            if L not in dep[t]:
                mult = mult * trips[L]
        return mult

    a = M * K * BA * fetch_mult("A")
    b = K * N * BB * fetch_mult("B")
    kpos, inner_c = perm.index("k"), max(perm.index("m"), perm.index("n"))
    if kpos > inner_c:  # k below both m and n: C completed in place, written once
        c = M * N * BC
    else:  # partial sums spill: Nk writes, Nk-1 reads of each C element
        c = M * N * BC * (2 * Nk - 1)
    return a + b + c


def bound(M, N, K, S):
    ci, cj, ck = candidates(M), candidates(N), candidates(K)
    best = (np.inf, None)
    Ti = ci[:, None, None]
    Tj = cj[None, :, None]
    Tk = ck[None, None, :]
    fp = Ti * Tk * BA + Tk * Tj * BB + Ti * Tj * BC
    ok = fp <= S
    for perm in itertools.permutations("mnk"):
        q = traffic(M, N, K, Ti, Tj, Tk, perm).astype(np.float64)
        q = np.where(ok, q, np.inf)
        idx = np.unravel_index(np.argmin(q), q.shape)
        if q[idx] < best[0]:
            best = (float(q[idx]), {"Ti": int(ci[idx[0]]), "Tj": int(cj[idx[1]]), "Tk": int(ck[idx[2]]),
                                    "perm": "".join(perm), "footprint_B": int(fp[idx])})
    return best


def engine_exact(M, N, K, tiles):
    Ti, Tj, Tk = tiles
    # engine's implied mapping: output-stationary, k innermost; best of the two m/n orders
    return min(traffic(M, N, K, Ti, Tj, Tk, p) for p in (("m", "n", "k"), ("n", "m", "k")))


def main():
    S = 64 * 1024
    eng = PolyhedralTilingEngine(sram_capacity_kb=64)
    rows = []
    for name, M, N, K in LAYERS:
        r = eng.simulate_tiling_benefits(M=M, N=N, K=K)
        tiles = r["optimal_tiles"]
        eng_model = r["tiled_gb"] * 1e9
        eng_exact = float(engine_exact(M, N, K, tiles))
        lb, arg = bound(M, N, K, S)
        compulsory = M * K * BA + K * N * BB + M * N * BC
        rows.append({"layer": name, "M": M, "N": N, "K": K, "engine_tiles": list(tiles),
                     "engine_traffic_closed_form_B": eng_model, "engine_traffic_exact_B": eng_exact,
                     "orojenesis_style_bound_B": lb, "bound_mapping": arg, "compulsory_B": compulsory,
                     "gap_engine_exact_over_bound": eng_exact / lb,
                     "gap_bound_over_compulsory": lb / compulsory})
        print(f"{name:40s} engine {eng_exact/1e6:9.3f} MB (closed form {eng_model/1e6:9.3f}) bound {lb/1e6:9.3f} MB "
              f"gap x{eng_exact/lb:5.3f}  compulsory {compulsory/1e6:8.3f} MB  bound-map {arg}", flush=True)
    # ski-slope sweep for the 1024^3 GEMM and GPT-2 FC1
    sweep = []
    for name, M, N, K in [LAYERS[-1], LAYERS[-2]]:
        for kb in (8, 16, 32, 64, 128, 256, 512, 1024):
            e = PolyhedralTilingEngine(sram_capacity_kb=kb)
            t = e.find_optimal_tile_sizes(M, N, K)[0]
            lb, arg = bound(M, N, K, kb * 1024)
            ex = float(engine_exact(M, N, K, t))
            sweep.append({"layer": name, "sram_kb": kb, "engine_tiles": list(t), "engine_exact_B": ex,
                          "bound_B": lb, "bound_mapping": arg, "gap": ex / lb})
            print(f"  sweep {name[:24]:24s} {kb:5d} KB engine {ex/1e6:9.3f} MB bound {lb/1e6:9.3f} MB gap x{ex/lb:5.3f}", flush=True)
    # grid check: exhaustive integer search on a small GEMM equals the candidate-grid bound
    M = N = K = 96
    full = np.arange(1, 97)
    Ti, Tj, Tk = full[:, None, None], full[None, :, None], full[None, None, :]
    fp = Ti * Tk + Tk * Tj + 4 * Ti * Tj
    ex_min = min(float(np.where(fp <= 4096, traffic(M, N, K, Ti, Tj, Tk, p), np.inf).min())
                 for p in itertools.permutations("mnk"))
    grid_min = bound(M, N, K, 4096)[0]
    gaps = [r["gap_engine_exact_over_bound"] for r in rows]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
    except Exception:
        commit = "unknown"
    out = {"description": "Tiling engine DRAM traffic vs an Orojenesis-style single-level mapping lower bound (GEMM view of each layer)",
           "label": "MODEL (analytical traffic model, no hardware)",
           "command": "python benchmarks/tiling_orojenesis_bound.py", "git_commit": commit,
           "date_utc": datetime.now(timezone.utc).isoformat(),
           "environment": {"python": platform.python_version(), "numpy": np.__version__},
           "sram_bytes": S, "bytes_per_element": {"A": BA, "B": BB, "C": BC},
           "layers": rows,
           "geomean_gap": float(np.exp(np.mean(np.log(gaps)))), "max_gap": max(gaps), "min_gap": min(gaps),
           "buffer_sweep": sweep,
           "grid_check": {"gemm": [96, 96, 96], "sram_bytes": 4096, "exhaustive_integer_min_B": ex_min,
                          "candidate_grid_min_B": grid_min},
           "caveats": [
               "Conv layers are evaluated in their im2col GEMM form, the same form the engine uses; a conv-aware bound "
               "(sliding-window input reuse, as Orojenesis supports) would be lower, so the true gap for conv layers is larger.",
               "Single buffer level, no bypass, no multi-level hierarchy, no fusion; Orojenesis also reports fused bounds.",
               "Not cross-checked against the Orojenesis/Timeloop code; the grid check only validates the candidate grid."]}
    p = _ROOT / "results" / "tiling_bound" / "orojenesis_gap.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(f"geomean gap x{out['geomean_gap']:.3f} (min {out['min_gap']:.3f}, max {out['max_gap']:.3f}); grid check {ex_min} vs {grid_min}")


if __name__ == "__main__":
    main()
