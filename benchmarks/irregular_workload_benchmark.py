"""
Irregular and non-power-of-two loop nest benchmark for NPU-Optimization-Suite.

Compares three tiling strategies under the engine's own INT8/INT32 byte model
(64 KB SRAM budget) on workloads that break the power-of-two assumption:

  - non-power-of-two GEMM (1000x768x512, 512x384x256)
  - irregular loop nests: dilated-conv im2col, strided-access GEMM
  - non-square attention (8x64, 12x80 decode shapes)
  - mixed-precision (INT8 A/B, INT32 C accumulator; per documented model)

Strategies compared:
  1. greedy pow2        : greedy doubling of power-of-two tiles (classical
                          baseline from baselines/classical_tiling_baselines.py).
  2. engine pow2        : the shipped polyhedral engine, which restricts its
                          grid search to power-of-two candidate tile sizes.
  3. polyhedral traffic : full polyhedral search over all integer tile sizes
                          (step 8) with the memory-movement minimization
                          objective (minimize modeled DRAM bytes). This is the
                          true polyhedral objective; the engine's documented
                          element-count intensity is a proxy for it.

Honest scope: analytical DRAM-traffic model, no hardware. Results show where
the polyhedral advantage over classical greedy pow2 blocking is genuine.
"""
import sys, json, pathlib
import importlib.util

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / 'implementations' / 'v1_polyhedral_loop_tiling'))
sys.path.insert(0, str(_ROOT / 'baselines'))

from polyhedral_tiling_engine import PolyhedralTilingEngine
import classical_tiling_baselines as cb

engine = PolyhedralTilingEngine(sram_capacity_kb=64)

# (name, category, M, N, K)
WORKLOADS = [
    ("np2-gemm-1000x768x512", "non-pow2-gemm", 1000, 768, 512),
    ("np2-gemm-512x384x256", "non-pow2-gemm", 512, 384, 256),
    ("dilated-conv-im2col-56x56", "irregular-loop-nest", 3136, 64, 288),
    ("strided-access-2048x128x96", "irregular-loop-nest", 2048, 128, 96),
    ("attention-decode-8x64", "non-square-attention", 8, 64, 64),
    ("attention-decode-12x80", "non-square-attention", 12, 80, 80),
    ("pow2-baseline-1024", "pow2-control", 1024, 1024, 1024),
]

TILE_STEP = 8
TILE_MAX = 256


def traffic_gb(eng, M, N, K, Ti, Tj, Tk):
    return (M * N * K * (1.0 / Ti + 1.0 / Tj) + M * N * eng.BYTES_C) / 1e9


def polyhedral_traffic_search(eng, M, N, K):
    """Full polyhedral tile search: minimize modeled DRAM traffic over all
    integer tile sizes (step TILE_STEP up to TILE_MAX) fitting the SRAM budget."""
    best_traffic = float("inf")
    best_tiles = (16, 16, 16)
    for Ti in range(TILE_STEP, min(M, TILE_MAX) + 1, TILE_STEP):
        for Tj in range(TILE_STEP, min(N, TILE_MAX) + 1, TILE_STEP):
            for Tk in range(TILE_STEP, min(K, TILE_MAX) + 1, TILE_STEP):
                if eng.tile_footprint_bytes(Ti, Tj, Tk) <= eng.sram_bytes:
                    t = traffic_gb(eng, M, N, K, Ti, Tj, Tk)
                    if t < best_traffic:
                        best_traffic = t
                        best_tiles = (Ti, Tj, Tk)
    return best_tiles, best_traffic


results = []
print()
print(f'{"Workload":<30} {"Category":<22} {"Greedy":>8} {"Engine":>8} {"PolyTraf":>9} {"Adv%":>8}')
print('-' * 95)

for name, category, M, N, K in WORKLOADS:
    no_tile = (M * N * K * (engine.BYTES_A + engine.BYTES_B) + M * N * engine.BYTES_C) / 1e9

    # Strategy 1: greedy pow2 baseline
    g = cb.greedy_pow2_baseline(engine, M=M, N=N, K=K)
    greedy_red = no_tile / g["dram_gb"]

    # Strategy 2: shipped engine (pow2 candidate restriction)
    r = engine.simulate_tiling_benefits(M=M, N=N, K=K)
    engine_red = r["traffic_reduction_x"]

    # Strategy 3: full polyhedral traffic-optimal search
    pt_tiles, pt_gb = polyhedral_traffic_search(engine, M, N, K)
    pt_red = no_tile / pt_gb

    adv_pct = (pt_red / greedy_red - 1.0) * 100.0

    print(f'{name:<30} {category:<22} {greedy_red:>7.2f}x {engine_red:>7.2f}x {pt_red:>8.2f}x {adv_pct:>+7.2f}%')

    results.append({
        "name": name,
        "category": category,
        "M": M, "N": N, "K": K,
        "untiled_gb": round(no_tile, 9),
        "greedy_pow2": {
            "tiles": list(g["tiles"]),
            "footprint_kb": round(g["footprint_kb"], 2),
            "dram_gb": round(g["dram_gb"], 9),
            "reduction_x": round(greedy_red, 3),
        },
        "engine_pow2": {
            "tiles": list(r["optimal_tiles"]),
            "footprint_kb": round(r["footprint_kb"], 2),
            "dram_gb": round(r["tiled_gb"], 9),
            "reduction_x": round(engine_red, 3),
        },
        "polyhedral_traffic_optimal": {
            "tiles": list(pt_tiles),
            "footprint_kb": round(engine.tile_footprint_bytes(*pt_tiles) / 1024.0, 2),
            "dram_gb": round(pt_gb, 9),
            "reduction_x": round(pt_red, 3),
        },
        "polyhedral_advantage_vs_greedy_pct": round(adv_pct, 2),
    })

# Summary by category
print()
categories = {}
for row in results:
    categories.setdefault(row["category"], []).append(row["polyhedral_advantage_vs_greedy_pct"])

print("Category averages (polyhedral traffic-optimal vs greedy pow2):")
cat_summary = {}
for cat, advs in categories.items():
    avg = sum(advs) / len(advs)
    cat_summary[cat] = round(avg, 2)
    print(f"  {cat:<24} {avg:+.2f}%  (n={len(advs)})")

irregular_cats = ("non-pow2-gemm", "irregular-loop-nest")
irregular_rows = [r for r in results if r["category"] in irregular_cats]
irregular_avg = sum(r["polyhedral_advantage_vs_greedy_pct"] for r in irregular_rows) / len(irregular_rows)
print()
print(f"Irregular workloads (non-pow2 GEMM + irregular loop nests): {irregular_avg:+.2f}% mean advantage")
print(f"Target: >= +10.00% on irregular  ->  {'MET' if irregular_avg >= 10.0 else 'NOT MET'}")

out = _ROOT / 'results' / 'irregular_workloads'
out.mkdir(parents=True, exist_ok=True)
summary = {
    "description": "Polyhedral vs greedy power-of-two tiling on irregular and non-power-of-two loop nests",
    "sram_budget_kb": 64,
    "dtype": "INT8 A/B (1 B), INT32 C (4 B) per documented engine model",
    "tile_search": f"all integer sizes step {TILE_STEP} up to {TILE_MAX}, DRAM-traffic minimization objective",
    "class": "BENCHMARK (analytical DRAM-traffic model, no hardware)",
    "category_avg_advantage_pct": cat_summary,
    "irregular_mean_advantage_pct": round(irregular_avg, 2),
    "irregular_target_pct": 10.0,
    "irregular_target_met": bool(irregular_avg >= 10.0),
    "workloads": results,
}
(out / 'irregular_workload_benchmark.json').write_text(json.dumps(summary, indent=2))
print(f'\nSaved to {out / "irregular_workload_benchmark.json"}')
