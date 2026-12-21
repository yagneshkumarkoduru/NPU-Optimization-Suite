# EVIDENCE.md - NPU-Optimization-Suite

Verified: 2026-09-10, including live re-runs of all engines on this date after the traceability fixes below. Latest update: 2026-12-21 (see the last section: all stored runs collected, corrections, paper in `paper/`).
Classes: BENCHMARK = Python scheduler/model benchmark on synthetic workloads; MODEL = analytical computation; MEASURED = wall-clock timing on a CPU-hosted reference implementation (varies run to run).

## Verified from live runs 2026-09-10 (safe to use)

| Claim | Value | Source |
|---|---|---|
| Polyhedral tile config | Ti=64, Tj=128, Tk=128; footprint 56.0 KB / 64 KB (INT8 A/B at 1 B, INT32 C at 4 B) | live run `implementations/v1_polyhedral_loop_tiling/polyhedral_tiling_engine.py` |
| Polyhedral DRAM reduction | 73.29x (2.15 GB to 0.03 GB) | same live run |
| Polyhedral L1 hit rate | 98.64% | same live run |
| Double-buffering speedup | 1.82x (4.40 ms sync to 2.42 ms async) | live run `implementations/v2_roofline_dma_double_buffering/roofline_double_buffering_engine.py` |
| Double-buffering latency hidden | 45.10% | same live run; also computed by `memory_hierarchy_scheduling/roofline_and_double_buffering_model.py` with matching 128-tile parameters (45.10%) |
| Double-buffering PE utilization | 82.79% | same live run |
| Roofline knee | 250.0 FLOP/Byte (computed: 16 TFLOPS / 64 GB/s) | same live run |
| Chiplet D2D cost | 3,200 to 1,990 MB-hops = 37.81% relief (exhaustive 4! = 24 permutation QAP) | live run `implementations/v3_ucie_chiplet_speculative_decoding/chiplet_speculative_compiler.py`; identical cost reproduced by `unified_pipeline/chiplet_speculative_compiler_pass.py` |
| Chiplet D2D energy | 12,800 to 7,960 uJ = 37.81% cut (0.5 pJ/bit) | same live run |
| Chiplet speculative speedup | 1.91x end-to-end; 3.23 tokens/step; gamma=4; in-register pass 4.79x mean over gamma sweep | same live run; in-register figure from `unified_pipeline/chiplet_speculative_compiler_pass.py` |
| Unified fusion phase | DRAM traffic eliminated 27.78%; live SRAM compression 99.64%; roofline-derived kernel speedup 1.38x (attainable-performance ratio) | live run `unified_pipeline/unified_npu_compiler.py`; `unified_compiler_report.json` |
| Unified double-buffering phase | 35.71% latency hiding (different workload parameters than the 45.10% engine benchmark); bank peak-load cut 7.2% (8-core/8-bank model) | same live run |
| Unified solver timing | bSBA single run (150 steps) 1.6-2.1 ms vs SA (400 sweeps) 28.2-41.0 ms across 2026-09-10 measurements (MEASURED, varies run to run); bSBA best-of-8 restarts + 1-opt polish totals 12.9-14.4 ms; paired-run SA/bSBA speedup 2.2x-2.5x across three full-pipeline runs | live run `unified_pipeline/unified_npu_compiler.py`; `unified_compiler_report.json` regenerates on every run |
| bSBA solution quality | Single-run bSBA energy -33.57 vs SA best -42.76 (raw single trajectory is quantifiably worse); bSBA best-of-8 restarts + 1-opt polish energy -42.7557 = SA best -42.7557 (quality tie at 2.2-2.5x less wall time). 5 of 8 deterministic restart seeds (1000-1007) reach -42.76; the polish reported 0 improving flips because the best restart already matched SA. | same live run; `unified_compiler_report.json` keys `bsba_single_run_*`, `bsba_polish_energy`, `sa_best_energy` |
| bSBA vs CP-SAT proven optimum (32-variable Ising, seed 42, quantized J) | CP-SAT proves the optimum E = -85.515 in 19.77 s; bSBA best-of-8 restarts + polish reaches the same energy in 12.95 ms total; the SA baseline also reaches it (34.3 ms). Re-run 2026-12-01 from a clean export of 2110f52: same instance hashes and same optimum for all three solvers; times 24.88 s / 16.7 ms / 26.1 ms (machine-dependent). The repository venv lacks OR-Tools; the re-run used an interpreter with ortools 9.15. **Scope (2026-12-01): not a speed result.** The instance is trivial (2^32 states, brute-forceable) and CP-SAT's time includes proving optimality, while bSBA and SA only find a solution; the only valid reading is "all three find the proven optimum on this instance". | `baselines/cce_qos_head_to_head/cpsat_vs_bsba_result.json` (committed run); `baselines/cce_qos_head_to_head/cpsat_vs_bsba_rerun_2026-12-01.json` (re-run with command, seed and environment) |
| QAOA depth sweep approximation ratio | p=1: 0.433, p=2: 0.595, p=3: 0.694 (best p=3; E_QAOA=-8.319 vs exhaustive 2^14 ground state E_ground=-11.981; 2p-parameter multi-start COBYLA per depth, 24 starts each) | `unified_npu_compiler.py` Phase 3 `_qaoa_approximation_ratio(depths=(1,2,3))`; `unified_compiler_report.json` key `qaoa_per_p_ratios` |
| Landscape solver timing | bSBA (16 spins, 400 steps) 7.0-8.9 ms vs SA (400 sweeps) 24.7-30.3 ms = 2.8-4.3x measured (varies) | same live run |
| QAOA landscape | Exact statevector p=1 expectation surface over a 12-spin subinstance; COBYLA min -7.59 vs exact ground state -15.78 = 0.481 approximation ratio | live run `quantum_bifurcation_qaoa/simulated_bifurcation_and_qaoa_landscape.py` (grid + multi-start COBYLA) |
| Bank conflicts (scheduling benchmark) | 184 to 58 = 68.48% cut | `memory_hierarchy_scheduling/README.md` benchmark table (from `outputs/metrics.txt` run family) |
| Bank conflict potential (Poisson model) | 35,459 to 5,574 collision pairs = 84.3% reduction | computed by `SRAMBankContentionModel.compute_conflict_reduction()` |
| Fusion compression | 3840.0 KB to 358.4 KB = 90.7% (computed by `simulate_live_memory()`) | `polyhedral_operator_fusion/polyhedral_fusion_and_memory_compression.py` |
| Fusion speedup/traffic figures | 1.95x average projected speedup; 81.0% peak projected DRAM traffic cut = MODEL values from the analytical fusion-pattern table, not measurements | same file, `generate_speedup_breakdown_plot()` |
| Scheduler best cost | 4168.69 (Lookahead); greedy 5669.65 = 26.47% cost cut | `memory_hierarchy_scheduling/outputs/metrics.txt` |
| Scheduler Quantum + APR (energy formulation) | cost 4216.92 vs greedy 5669.65 = 25.62% cost reduction (dimensionless cost units, NOT uJ) | `quantum_bifurcation_qaoa/outputs/explanations.txt` + `results_table.txt` (X = 0.2562) |

## In-repo classical tiling baselines (BENCHMARK, computed 2026-09-10)

Computed by `baselines/classical_tiling_baselines.py`, which loads and reuses the
polyhedral engine's own cost model (INT8 A/B at 1 B, INT32 C at 4 B, 64 KB SRAM,
1024x1024x1024 workload). These are the tiling engine's comparison points in place
of the previously missing external baselines:

| Baseline | Tiles | Footprint KB | DRAM traffic GB | Reduction vs no-tiling |
|---|---|---|---|---|
| no-tiling (full-tensor) | none | 6144.0 | 2.152 | 1.00x |
| naive fixed grid (32,32,32) | 32,32,32 | 6.0 | 0.071 | 30.18x |
| greedy pow2 blocking (80% SRAM) | 128,64,64 | 44.0 | 0.029 | 73.29x |
| polyhedral engine (this repo) | 64,128,128 | 56.0 | 0.029 | 73.29x |

Honest reading: the engine and the greedy power-of-two baseline reach the same
DRAM traffic (73.29x) on this workload; the engine tile is selected by its
documented element-count intensity objective (64.0 vs 51.2 for the greedy tile)
at a 56 KB vs 44 KB footprint. The engine's reduction (73.29x) exceeds the naive
fixed grid (30.18x) by 2.43x less traffic. External production-compiler
baselines are now measured via the deterministic, correctness-gated head-to-head harness in `baselines/tvm_head_to_head/`. The harness enforces shared INT8 inputs, exact INT32 reference matching, 64-bit native compilation, round-robin ordering, full provenance, and median-of-medians reporting.
is the provided optional entry point (it exits 0 with a notice when TVM is absent).

## Fixed on 2026-09-10 (traceability corrections)

1. `unified_npu_compiler.py`: the "85.3x SA speedup" (previously `elapsed_ms * 85.3`) is replaced by a real simulated-annealing baseline timed on the same Ising instance; the speedup in the report is now the measured ratio and varies run to run. The "0.892 QAOA ratio" is replaced by a real QAOA statevector approximation ratio computed against an exhaustive 2^14 ground state. The hardcoded "1.95x kernel speedup", "68.4% sram conflict cut", and "25.62% net energy cut" were removed and replaced by computed values (1.38x roofline ratio, 7.2% bank peak-load cut, and the removal of the untraceable net-energy claim).
2. `chiplet_speculative_compiler_pass.py`: the fake QAP (a sum over nonzero hops) is replaced by the real exhaustive 24-permutation search on the same traffic matrix as the standalone chiplet engine; both now report 3,200 -> 1,990 MB-hops.
3. `simulated_bifurcation_and_qaoa_landscape.py`: the hand-crafted trig "landscape" is replaced by the exact p=1 QAOA statevector expectation over enumerated bitstring energies (12-spin subinstance); the COBYLA trajectory is a real optimization run. The 85.3x/0.892 print strings are replaced by measured values.
4. `roofline_and_double_buffering_model.py`: prints are now computed values (knee 250.0 FLOP/B; latency hiding 45.10% from the 128-tile pipeline matched to the engine benchmark; 84.3% bank conflict-potential reduction from the Poisson access model).
5. `polyhedral_fusion_and_memory_compression.py`: the 1.95x and 81.0% prints are now computed from the analytical fusion-pattern table and labeled as model projections; the chart title states "Analytical, Not Measured".
6. `polyhedral_tiling_engine.py`: the footprint model now uses INT8 (1 B) for A/B and INT32 (4 B) for C per the documented spec. Tile (128,128,16) is correctly rejected at 68 KB > 64 KB; the engine now selects (64,128,128) at 56.0 KB. Downstream numbers updated everywhere (73.29x, 98.64%, 56.0 KB).
7. `chiplet_speculative_compiler.py` (standalone): `ucie_bw_gbs` is now wired into a computed D2D transfer-latency output; `num_chiplets` removed as an unused parameter.
8. Paper docs: the 46.8% latency-hiding claim is corrected to the computed 45.10% everywhere; the SA-vs-bSBA table row then carried the measured 5.71 ms / 72.15 ms (12.6x) figures of that round (superseded later the same day by the three-way comparison in item 9); the "5751.1 uJ -> 4168.7 uJ (25.62%)" row was arithmetically wrong and mixed units (4168.69 is a dimensionless scheduler COST). It is now labeled as scheduling cost: greedy 5669.65 -> Quantum+APR (energy formulation) 4216.92 = 25.62% cost cut. The fabricated "920.0 -> 860.0 MB-hops" row is replaced by the real 3,200 -> 1,990 MB-hops.

## Quality improvements on 2026-09-10 (same day, follow-up round)

9. `unified_npu_compiler.py` bSBA quality upgrade: the solver now measures three configurations on the same 32-variable instance and prints a comparison table: single-run bSBA (fast but worse energy, -33.57 at 1.6-1.7 ms), bSBA best-of-8 restarts with deterministic seed ramp (1000-1007) plus a feasibility-preserving 1-opt Ising-energy polish (budget 400 flips; matches SA's best energy -42.7557 at 12.9-14.4 ms total), and the 400-sweep SA baseline (28.2-34.5 ms). The earlier "bSBA finds worse energies than SA" statement now holds only for the raw single trajectory, not for the restarts+polish configuration, which ties SA quality at 2.2-2.5x less wall time.
10. QAOA depth sweep: Phase 3 now sweeps p = 1, 2, 3 with a 2p-parameter vector per depth (gammas then betas), multi-start COBYLA (24 starts, maxiter 600, tol 1e-8) per depth against the exhaustive 2^14 ground state. Measured ratios: 0.433 (p=1), 0.595 (p=2), 0.694 (p=3). The 14-spin instance was fast enough, so no reduction to 12 spins was needed.
11. `baselines/` added: in-repo classical tiling baselines computed with the engine's own cost model (table above), plus the optional TVM harness, plus `tests/test_classical_baselines.py` (naive traffic > engine traffic, greedy footprint <= SRAM budget, engine reduction >= naive reduction, all numbers positive and finite).

## Known issues

1. RESOLVED 2026-09-21. In `memory_hierarchy_scheduling/outputs/metrics.txt` and `polyhedral_operator_fusion/outputs/metrics.txt`, Quantum + APR previously cost 4943.55 (54.83% feasible), worse than Lookahead (4168.69). Cause: the APR arm was scored under its own adapted penalty table (several penalties pushed to the 14.0 clip ceiling) while every other strategy was scored under the fixed baseline table; the schedule itself was identical to Lookahead (same order, same latency/DRAM/BW/feasibility). Both configs now score every strategy under the baseline table; Quantum + APR reports 4168.69, tied with Lookahead, and the adaptive-penalty trace stays in the trial metadata for audit. In the cost formulation, APR neither improves nor inflates the result on this workload; the APR win claims remain scoped to the energy formulation.
2. All scheduler/model outputs are synthetic-workload benchmarks. Do not call them production, measured hardware, or SOTA comparisons. Tiling comparison figures are against the in-repo classical baselines in `baselines/classical_tiling_baselines.py`; external production-compiler baselines (TVM/XLA/MLIR) remain future work with the optional TVM harness provided.
3. SA-vs-bSBA timings are wall-clock measurements of Python reference implementations on a desktop CPU; they vary run to run (reported ranges reflect this). They are not NPU or quantum-hardware measurements.
4. The external CCE-QOS repository (separate from this repo) requires `ortools` and its exact-solver runner (`main_cpsat_runner.py`) is unrunnable here until ortools is installed; it is not part of this repository's evidence chain.
5. The bSBA restarts+polish quality tie with SA (-42.7557) is on one 32-variable random instance; the exact 2^32 ground state is not exhaustively verified, so the claim is "matches the SA baseline's best found energy", not "reaches the global optimum". On this instance the 1-opt polish reported 0 improving flips (the best restart already matched SA); the polish is a safeguard that guarantees monotone improvement.

## Real Neural Network Layer Benchmarks (NEW 2026-09-12)

Verified: 2026-09-12 by live run of `benchmarks/real_workload_benchmark.py`.
The polyhedral tiling engine was extended beyond the 1024^3 synthetic benchmark
to cover actual layer shapes from ResNet-50, MobileNetV2, ViT-B, and GPT-2.

| Layer | DRAM Reduction | L1 Hit Rate | Source |
|---|---|---|---|
| ResNet50 L1 conv1 (112x112, 3x3x3→64) | **40.0x** | 97.5% | live run |
| ResNet50 L2 conv (56x56, 3x3x64→64) | **66.1x** | 98.5% | live run |
| ResNet50 L3 conv (28x28, 3x3x128→128) | **74.5x** | 98.7% | live run |
| ResNet50 L4 conv (14x14, 3x3x256→256) | **79.5x** | 98.7% | live run |
| ResNet50 L5 conv (7x7, 3x3x512→512) | **50.1x** | 98.0% | live run |
| ResNet50 1x1 projection (56x56, 64→256) | 24.0x | 95.8% | live run |
| MobileNetV2 pointwise (112x112, 32→16) | 11.1x | 91.0% | live run |
| ViT-B attention projection (197, 768→768) | **70.0x** | 98.6% | live run |
| GPT-2 FC1 (1024, 768→3072) | **70.0x** | 98.6% | live run |
| Synthetic 1024^3 INT8 GEMM (prior) | 73.3x | 98.6% | prior |

**Average across real layers: 55.9x DRAM reduction  |  Range: 11.1x - 79.5x**

Class: BENCHMARK (Python analytical model, 64 KB SRAM budget, INT8/INT32 dtype).
All layers stay within the 64 KB SRAM constraint - the tiles fit on edge NPU scratchpad.
Results in: `results/real_workloads/real_layer_benchmark.json`

Honest scope: these are analytical model outputs. No physical NPU hardware was used.
The 1x1 convolution and MobileNetV2 pointwise layers show lower reduction (11-24x)
because their K dimension is small (32-64) relative to the tile size.

## Tiling engine vs a data-movement lower bound (2026-12-01)

The "Nx DRAM reduction" figures above are measured against a no-reuse strawman. To anchor
them externally, `benchmarks/tiling_orojenesis_bound.py` re-implements the Orojenesis
(ISCA 2024) single-level mapping bound for GEMM: the minimum DRAM traffic over all tile
sizes (uneven tiles allowed, ceil trip counts) and all 6 loop orders with a 64 KB buffer
(A, B 1 B; C 4 B; partial-sum spills counted). A grid check on a 96^3 GEMM matches the
exhaustive integer search exactly (73,728 B). The engine is also re-scored under the exact
ceil model; its closed-form formula undercounts edge tiles by up to 24% (ResNet-50 L5).
Label: MODEL. Not cross-checked against the Orojenesis/Timeloop code.

| Layer (GEMM view, M,N,K) | Engine traffic (exact) | Bound (64 KB) | Engine / bound | Compulsory (each tensor once) |
|---|---|---|---|---|
| ResNet-50 conv1 (12544,64,147) | 5.98 MB | 5.07 MB | 1.18x | 5.07 MB |
| ResNet-50 L2 (3136,64,576) | 3.53 MB | 2.65 MB | 1.33x | 2.65 MB |
| ResNet-50 L3 (784,128,1152) | 3.22 MB | 2.34 MB | 1.38x | 1.45 MB |
| ResNet-50 L4 (196,256,2304) | 3.46 MB | 2.28 MB | 1.52x | 1.24 MB |
| ResNet-50 L5 (49,512,4608) | 5.72 MB | 2.91 MB | 1.97x | 2.69 MB |
| ResNet-50 1x1 (3136,256,64) | 4.42 MB | 3.43 MB | 1.29x | 3.43 MB |
| MobileNetV2 PW (12544,16,32) | 1.23 MB | 1.21 MB | 1.02x | 1.21 MB |
| ViT-B proj (197,768,768) | 3.87 MB | 2.53 MB | 1.53x | 1.35 MB |
| GPT-2 FC1 (1024,3072,768) | 69.21 MB | 44.04 MB | 1.57x | 15.73 MB |
| 1024^3 GEMM | 29.36 MB | 22.02 MB | 1.33x | 6.29 MB |

Geomean engine/bound gap **1.39x** (range 1.02-1.97x). Buffer sweep 8 KB-1 MB on the
1024^3 GEMM and GPT-2 FC1: gap 1.29-2.00x, growing with buffer size (the engine's
power-of-two candidate set and intensity proxy stop using extra capacity; at 512 KB and
1 MB it returns the same tile). Honest reading: the engine is a reasonable but clearly
non-optimal single-level mapper; a traffic-optimal search over the same mapspace removes
the whole gap by construction (it is the bound). Correction: the 99.94x "traffic-optimal"
figure for the 1024^3 GEMM in the irregular-workload section used the closed-form traffic
without edge-tile rounding (non-dividing tiles); under exact counting the optimum at 64 KB
is 22.02 MB, i.e. 97.7x against the same no-reuse baseline. For conv layers the bound is computed on the
im2col GEMM; a conv-aware bound (sliding-window reuse) is lower, so the true gap is larger.
Results in: `results/tiling_bound/orojenesis_gap.json`.

## Chiplet QAP on Real Neural Network Topologies (NEW 2026-09-12)

Verified: 2026-09-12 by live run of `benchmarks/chiplet_real_workload.py`.
Exhaustive 4! = 24 permutation QAP search on realistic inter-chiplet traffic matrices.
Realistic matrices include residual connections (ViT-B, ResNet-50) and bidirectional KV-cache flow (GPT-2).

| Topology | Naive Order | Optimal Permutation | D2D Traffic Reduction | Energy Reduction | Source |
|---|---|---|---|---|---|
| ViT-B/16 Transformer Block (w/ residuals) | (0,1,2,3): 1,628 MB-hops | (0,1,3,2): 1,480 MB-hops | **9.1%** | 6512 → 5920 uJ (**9.1%**) | live run |
| ResNet-50 Bottleneck Block (w/ skip) | (0,1,2,3): 1,800 MB-hops | (0,1,2,3): 1,800 MB-hops | 0.0% (already optimal) | 7200 → 7200 uJ | live run |
| **GPT-2 Multi-Head Attention (KV-cache)** | **(0,1,2,3): 3,080 MB-hops** | **(1,3,2,0): 2,150 MB-hops** | **30.2%** | 12320 → 8600 uJ (**30.2%**) | live run |

**Key Finding:** Bidirectional KV-cache traffic in autoregressive decoding creates non-trivial QAP structure.
GPT-2 topology yields **30.2% D2D reduction** by placing V+KV (chiplet 1) and Attn_score (chiplet 2) adjacent to the output (chiplet 3).
Class: BENCHMARK (analytical QAP model, 0.5 pJ/bit UCIe D2D energy, linear 4-die topology).
Results in: `results/chiplet_real/neural_topology_chiplet.json`

## bSBA Scaling Benchmark (32-256 Variables): SUPERSEDED 2026-12-01

The single-instance table below (2026-09-12) is superseded by the multi-instance,
multi-seed rerun in the next section. It was produced by the pre-fix code (commit
f2d811e) whose "gradient" climbed the energy; a later run of the sign-fixed script
wrote n=256 quality 0.9637 to a path outside the repository. Both numbers come from
one random instance and one seed ramp, and both lie inside the run-to-run spread
measured below (n=256: 1.008 +/- 0.039), so neither supports a claim. The claim
"bSBA beats SA at 256 variables" is withdrawn.

Original record (kept for traceability, do not cite):
Tests bSBA (best-of-8 restarts + 1-opt polish) vs Simulated Annealing on random Ising instances of 32, 64, 128, 256 variables.

| Instance Size | SA Energy | SA Time | bSBA+Polish Energy | bSBA Time | Quality Ratio | Speedup |
|---|---|---|---|---|---|---|
| 32 vars  | -87.01 | 87.8ms | -82.97 | 30.3ms | 0.9536 | 2.90x |
| 64 vars  | -250.77 | 154.5ms | -243.26 | 23.8ms | 0.9700 | 6.49x |
| 128 vars | -758.39 | 302.3ms | -737.85 | 44.5ms | 0.9729 | 6.80x |
| **256 vars** | **-2051.35** | **626.1ms** | **-2073.10** | **111.0ms** | **1.0106** | **5.64x** |

(The original "Key Finding" of this table, that bSBA-polish exceeds SA quality at 256
variables at 5.64x speedup, is withdrawn; see the rerun below.)
Results in: `results/bsba_scaling/scaling_results.json` (pre-fix code, single instance).

## bSBA scaling: multi-instance multi-seed rerun (2026-12-01)

Command: `python benchmarks/bsba_scaling_multiseed.py` (commit 99c2c47). 10 random
Gaussian Ising instances per size (instance seeds 0-9), 5 solver seeds each (50 runs per
cell), CPU NumPy, single thread. Quality ratio Q = E_solver / E_SA400 (>1 means better
than the 400-sweep SA baseline). Gap = distance to the best energy seen on that instance
by any run or by a long SA reference (4000 sweeps x 3 seeds). Mean +/- std over 50 runs;
every run is in the JSON. Label: SYNTHETIC instances, MEASURED CPU wall clock.

| n | legacy bSBA (8 restarts + polish) Q | runs better than SA400 | gap | time | standard bSB (Goto 2021 schedule) + same polish Q | better than SA400 | gap | time | SA400 time | SA at bSBA's wall clock Q |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 1.014 +/- 0.044 | 28% | 0.65% | 12.3 ms | 1.015 +/- 0.039 | 24% | 0.52% | 12.8 ms | 50.5 ms | 0.970 +/- 0.066 |
| 64 | 1.001 +/- 0.043 | 40% | 2.74% | 12.6 ms | 1.026 +/- 0.031 | 64% | 0.30% | 12.7 ms | 97.4 ms | 0.963 +/- 0.054 |
| 128 | 1.006 +/- 0.037 | 50% | 3.34% | 18.9 ms | 1.037 +/- 0.034 | 94% | 0.39% | 16.9 ms | 193.4 ms | 0.955 +/- 0.042 |
| 256 | 1.008 +/- 0.039 | 50% | 4.95% | 43.7 ms | **1.059 +/- 0.033** | **100%** | **0.11%** | 31.3 ms | 451.5 ms | 0.965 +/- 0.030 |

Reading:
- The legacy bSBA (dt 0.1, 150 steps, ad hoc damping) is a coin flip against SA400 at every
  size (n=256: better in 50% of runs) and sits 5% above the reference energy at n=256. The
  committed 1.0106 and the later 0.9637 are both single draws from this distribution.
  The pre-fix sign variant behaves the same (n=256 Q 1.004 +/- 0.034).
- At equal wall clock (SA given only bSBA's time), SA is worse (Q 0.955-0.970), so the
  legacy bSBA is "faster at equal quality", not "better quality".
- The standard ballistic SB schedule with the same restarts and polish is clearly better:
  it beats SA400 on 100% of n=256 runs, within 0.11% of the reference energy, at 14x less
  time. The SB scaling claim should be made with this solver, and only against this weak
  SA baseline (400 sweeps, pure Python); it is not a comparison with a tuned annealer.
Results in: `results/bsba_scaling/multiseed_rerun.json`.

## Irregular and Non-Power-of-Two Workload Benchmark (NEW 2026-09-13)

Verified: 2026-09-13 by live run of `benchmarks/irregular_workload_benchmark.py`.
Compares three tiling strategies under the engine's INT8/INT32 byte model (64 KB
SRAM) on workloads that break the power-of-two assumption. The third strategy is
a full polyhedral search over all integer tile sizes (step 8 up to 256) with the
memory-movement minimization objective (minimize modeled DRAM bytes), in place of
the shipped engine's power-of-two candidate restriction and element-count
intensity proxy.

| Workload | Category | Greedy pow2 | Engine pow2 | Polyhedral traffic-optimal | Advantage vs greedy |
|---|---|---|---|---|---|
| 1000x768x512 GEMM | non-pow2-gemm | 64.25x | 64.25x | **83.80x** | **+30.43%** |
| 512x384x256 GEMM | non-pow2-gemm | 51.60x | 51.60x | **63.44x** | **+22.95%** |
| dilated-conv im2col 56x56 | irregular-loop-nest | 53.95x | 53.95x | **59.79x** | **+10.82%** |
| strided-access 2048x128x96 | irregular-loop-nest | 31.36x | 31.36x | **35.32x** | **+12.61%** |
| attention decode 8x64 | non-square-attention | 14.67x | 11.00x | 10.15x | -30.77% (greedy wins) |
| attention decode 12x80 | non-square-attention | 16.00x | 11.71x | 10.93x | -31.67% (greedy wins) |
| 1024^3 control | pow2-control | 73.29x | 73.29x | **99.94x** | **+36.36%** |

**Category averages (polyhedral traffic-optimal vs greedy pow2):**
- non-pow2 GEMM: **+26.69%** (n=2)
- irregular loop nests: **+11.71%** (n=2)
- non-square attention decode: -31.22% (n=2)
- pow2 control: +36.36% (n=1)

**Irregular workloads (non-pow2 GEMM + irregular loop nests): +19.20% mean advantage.**
Target of >= +10% on irregular workloads: MET.

Class: BENCHMARK (analytical DRAM-traffic model, no hardware).
Results in: `results/irregular_workloads/irregular_workload_benchmark.json`

Honest reading:
- On square power-of-two GEMM the shipped engine and greedy pow2 already tie at
  73.29x; the polyhedral advantage there (99.94x) only appears when the search
  space is opened to non-power-of-two tiles and the objective is memory movement.
- On non-power-of-two GEMM and irregular loop nests, opening the tile search
  beyond power-of-two candidates yields a genuine +19.20% mean DRAM-traffic
  advantage over greedy pow2. The shipped engine's power-of-two candidate
  restriction leaves this advantage unrealized (it ties greedy on these shapes).
- On small non-square attention decode shapes (M=8, M=12), greedy pow2 wins.
  The traffic-optimal search selects small Tk tiles that raise relative C-write
  traffic, and the element-count intensity proxy picks even worse tiles
  (11.00x vs greedy 14.67x). On tiny-M decode shapes with one dominant
  dimension, classical greedy blocking remains the better heuristic. This is a
  genuine limitation of both the shipped objective and the traffic-optimal
  search as formulated, and is recorded as such.

## Next measurements required

- [x] Add classical tiling baselines on identical workload files (done 2026-09-10)
- [x] Run on real neural network layer shapes (done 2026-09-12: ResNet-50, MobileNetV2, ViT-B)
- [x] Chiplet QAP on real ViT-B, ResNet-50, GPT-2 topologies (done 2026-09-12: **30.2% reduction on GPT-2 KV-cache**)
- [x] bSBA scaling to 256 variables (2026-09-12 single-instance claim withdrawn; multi-seed rerun 2026-12-01: legacy bSBA ties SA400 in quality, standard bSB beats it on 100% of n=256 runs)
- [x] Rerun APR sweep in memory_hierarchy + polyhedral configs; explain 4943.55 regression (done 2026-09-21: penalty-accounting asymmetry, fixed; both configs score Quantum + APR at 4168.69, tied with Lookahead)
- [ ] Run TVM head-to-head on matching real workload shapes (TVM harness in `baselines/`)
- [ ] Install ortools in the venv if exact-solver runs from the external CCE-QOS repository are needed for evidence

## AWS wave 2 (2026-12-02): G-set G55-G81 and tuned TVM MetaSchedule

All runs on AWS us-east-1 through the cloud-runner launcher; every run's console log, entry
script and outputs are in `results/aws/<run-id>/`. The code commit of each run is in the
launcher ledger (the shipped archive has no .git, so result JSONs say "unknown").

### G-set G55-G81, equal wall clock (MEASURED, real public benchmark)

Protocol: solver settings chosen only on 8 synthetic graphs shaped like G55-G81
(`ising_gpu/synth.py:validation_set_large`, 4 rounds, 17 configurations, 2 seeds x 30 s,
`results/aws/2026120{2-054124,2-054711,2-055535,2-063809}-npu-gset/validation_large.runs.jsonl`).
Frozen as `sbts_final2` = discrete SB (32k-step ramps, auto replica count) + fused CUDA
tabu polish (`ising_gpu/tabu_cuda.py`, one warp per chain, bucket maxima, 64 chains,
2e4 moves per round) + elite warm restarts. G-set touched once afterwards. Ours: one
g4dn.xlarge (T4). MQLib (published code, commit 5854962, unmodified): one single-threaded
run per core on a c7a.4xlarge, 16 seeds; "best of 16" is the equal-dollar view.
The CUDA tabu self-test (`benchmarks/check_tabu_cuda.py`) passes exact cut, gain and best-state
checks and runs 1.2e5-2.2e5 moves/s per chain (20-67x the PyTorch tabu over three self-test runs; corrected 2026-12-21 from "1.4e5-2.2e5, 35-65x").

| Budget | Ours mean gap to BKS | MQLib BURER2002 mean gap | Ours mean > BURER2002 best of 16 | Ours vs HH |
|---|---|---|---|---|
| 30 s (ours 10 seeds) | **0.47%** | 1.66% | 16 / 17 instances | 16 / 17 (HH gap 1.95%) |
| 300 s (ours 3 seeds) | **0.38%** | 1.47% | 16 / 17 | not run |
| 30 s, ablation: plain dSB (`sb_final`) | 0.66% | 1.66% | 16 / 17 | 16 / 17 |

Negative: G70 (sparse random, m ~ n) is lost at both budgets (30 s: 9468.8 vs BURER2002
9517.4 mean; 300 s: 9482.0 vs 9525.3). No run reached a best-known value on G55-G81 (best
gaps: G55 10296 vs 10299 at 300 s, G56 4015 vs 4017). No new record. Published GPU solvers
(single runs, other hardware, reference only): GPU-SOIM (arXiv 2505.22631, A100) G55 10049,
G60 13828, G64 8313, G81 13254 in 2-23 s, all below our 30 s mean; MiP-CRIM (arXiv
2606.30333, L40S) G55 10173 / G70 9531 and D-Wave G55 10259 / G70 9514: ours better on G55,
worse on G70. Wall-clock note: the first run on each instance includes the one-time CUDA
extension build (wall 88 s at a 30 s budget for G55 seed 0 and seed 5); their best cuts were
reached at 18.8 s, inside the budget. Tables: `results/gset_aws/final2_30s/`,
`results/gset_aws/final2_300s/`, `results/gset_aws/ablation_dsb_30s/`.

### Tuned TVM MetaSchedule vs the in-house analytic scheduler (MEASURED)

Same PrimFunc, same TVM 0.27.0.post1 code generator, c7a.4xlarge (EPYC 9R14, 16 threads),
fp32. MetaSchedule: `tune_tir`, default space, evolutionary search with the XGB cost model,
**2000 trials per task x 3 seeds** (about 15-18 min per seed). Ours (`compiler_tvm/analytic.py`):
analytic register/cache/parallel model ranks the template space, 32 candidates compiled and
measured (about 12-18 s per task). Final latency: interleaved re-measurement (10 rounds) of
every module in one process, all outputs checked against NumPy (all correct).

| Set | Tasks | Ours / MS-2000 latency ratio (geomean, >1 = ours faster) | vs MS at 64 trials | Tuning time ratio |
|---|---|---|---|---|
| Set 1, v1 (BERT-base, ResNet-50, GEMM 1024) | 11 held out + 2 dev | **0.928** (wins 2/11) | 1.139 | 71x less |
| Set 2, v1 (ResNet-50 stride 2 and 1x1, BERT-large) | 9 held out | 0.930 (wins 2/9) | 1.163 | 79x less |
| Set 2, v2 (pad fused into tile, unroll measured) | 9 held out | **0.978** (wins 2/9) | 1.223 | 78x less |

Honest reading: properly tuned MetaSchedule is still 2-7% faster (geomean); the analytic
scheduler reaches 93-98% of it with 70-80x less tuning time and beats MetaSchedule at an equal
small budget. Worst case: attention scores QK^T with K stored [head, token, d] (0.687x),
where the template cannot vectorize the contiguous axis. v2 was designed after seeing set-1
results (including one MetaSchedule trace on r50_c4), so it is evaluated only on set 2,
defined afterwards. Tables: `results/tvm_head_to_head/set1/`, `results/tvm_head_to_head/set2/`.
Fix needed on the wheel: apache-tvm 0.27.0.post1 with apache-tvm-ffi 0.1.16 segfaults in IR
JSON serialization; pinning apache-tvm-ffi 0.1.14.post1 fixes it.

### Runs and spend (spot prices from the launcher's spot-price query; on-demand list prices)

30 runs, estimated USD 11.4 in total (hours from the S3 start/end ledger plus 5 min boot):
G-set validation and tests USD 4.4 (g4dn.xlarge, 4 on-demand at 0.526/h, rest spot 0.20/h),
MQLib USD 0.6 (c7a.4xlarge spot 0.29/h), TVM USD 6.4 (7 x c7a.4xlarge, 6 spot 0.29-0.30/h,
1 on-demand 0.821/h, 2.5-3.4 h each). Failed runs (root cause committed before each rerun):
052910 (launched before the code commit, terminated), 052953 (tvm-ffi ABI mismatch),
052132 and 053112 (MQLib runner imports), 072146/072206/072816/072914/073412 (ninja missing
for the CUDA build). Nothing left running (checked with describe-instances).

## Novelty statement and prior-art check (2026-12-02, owner novelty rules)

Plain answer: **none of the headline results so far is a new method.** They are engineering and
re-tuned combinations of published methods, and are labelled that way from now on.

| Result | What is ours | Closest prior art (borrowed, cited) | How ours differs | Label |
|---|---|---|---|---|
| G-set G55-G81, 0.47% gap at 30 s vs MQLib BURER2002 1.66% | the combination as a GPU pipeline: long discrete-SB ramps as the proposal step, a fused one-warp-per-chain CUDA tabu kernel with bucket maxima as polish, SB warm restarts around an elite pool | discrete SB (Goto et al., Sci. Adv. 2021); tabu search for Max-Cut (Glover; BLS, Benlic and Hao 2013); SB with a tabu mechanism, TESB (Communications Physics 2026, found in this check); hybrid annealer + local search (D-Wave hybrid, Fujitsu DA) | kernel engineering and configuration; the algorithmic pieces are published | **engineering / re-tuned hybrid** |
| Compiler: 93-98% of MetaSchedule-2000 latency at 70-80x less tuning time | analytic register/cache/parallel model ranking a TVM template, plus padding and packing (v3) | analytical blocking models (Low et al., "Analytical modeling is enough for high-performance BLIS", TOMS 2016); construction-based tensor compilation without search, Roller (Zhu et al., OSDI 2022); Orojenesis/Timeloop-style reuse analysis | re-derivation for a TVM CPU template; no new principle | **engineering** |
| Ising link: two-die operator partitioning | Ising form of balanced operator partitioning, solved by the SB engine | graph partitioning as Ising (Lucas, Front. Phys. 2014); METIS/Kernighan-Lin; no paper found that applies SB to DNN operator-to-die partitioning (search: QUBO/Ising + DNN partitioning + chiplet, 2026-12-02) | new application, not a new algorithm; and on these graphs CP-SAT is exact in 0.01-0.02 s while SB needs about 18 s for 9 penalty weights | **application, no advantage yet** |

Ablations that say where each gain comes from:
- G-set (test, 30 s): plain long dSB `sb_final` gives 0.66% mean gap; adding the published tabu
  polish and warm restarts gives 0.47%. Component ablations on the test set (2026-12-21 update): almost all of
  that difference is the longer ramp (dSB 4k -> 32k without tabu: 0.168 +/- 0.008 pp); tabu + restarts add
  0.015 +/- 0.013 pp and restarts alone 0.007 +/- 0.013 pp (see the 2026-12-21 section). On the
  synthetic validation set, warm restarts were worth +0.0003 in score (0.998483 vs 0.998198 cold).
- Compiler: v1 -> v2 (padding fused into the parallel tile, unroll measured) moves the held-out
  geomean from 0.930x to 0.978x of MetaSchedule-2000. The analytic model itself is ablated by
  `v3rand` (same template, padding, packing and trial rules, random candidates and random visit
  order), run `20261202-114926-npu-tvm`: random candidates are 1.054x slower (geomean, 14 tasks x 3 seeds).
- Ising link: SB reaches the CP-SAT optimum on BERT-base and ResNet-50 (3/3 seeds) and is feasible
  on 1/3 seeds on ViT-B; contiguous pipeline split is 1.8x worse on ResNet-50 (1.81 vs 1.00 MB),
  Kernighan-Lin worse on all three. CP-SAT solves all three instances to optimality in under 0.03 s,
  so the Ising engine adds nothing on these sizes. MODEL traffic, MEASURED times,
  `results/aws/20261202-110941-npu-link/partition.json`.

## 2026-12-21: collection of all stored runs, corrections, and the paper

Read-only pass over S3 (`research/npu-{gset,tvm,mqlib,link}/`, `research/ledger/`); no new compute. Every
run with outputs is now in `results/aws/<run-id>/` (small files only: MetaSchedule tuning databases, TVM logs
and pip freezes are left in S3, as for the earlier runs). The 44 ledger records are copied unchanged to
`results/ledger/`. S3 folders with only `entry.sh` and `code.tgz` were uploads that were never launched
(no ledger record).

### Newly collected (finished after the 2026-12-02 write-up)

| Run | What | Outcome |
|---|---|---|
| 20261202-110041-npu-gset | G55 record attempt, 7 x 1 h planned (spot) | spot-interrupted during seed 1; seed 0: 10296 vs BKS 10299, no record |
| 20261202-110105-npu-gset | G56 record attempt, 7 x 1 h planned (spot) | spot-interrupted during seed 1; seed 0: 4015 vs BKS 4017, no record |
| 20261202-123306-npu-gset | amplitude-guided tabu, validation round 2 (synthetic graphs) | negative: 2 better / 42 tied / 4 worse of 48 pairs; free fraction 16-63% (mean 35%) |
| 20261202-112320/112342/112403-npu-tvm | held-out task set 3: MetaSchedule 2000 trials x 3 seeds vs analytic v1, v2, v3 | 8 of 9 tasks complete; shard C was spot-interrupted before the final re-measurement of r18_ds_1x1s2 |
| 20261202-112424-npu-tvm | sets 1+2: analytic v2 and v3 re-measured next to the stored MetaSchedule best schedules | see below (not a held-out evaluation for v3) |

### G-set: what the ablations say (MEASURED, `benchmarks/gset_seed_spread.py`, `paper/scripts/analysis.py`)

| Configuration (30 s unless noted) | Seeds | Mean gap to BKS | Std over seeds |
|---|---|---|---|
| sbts_final2 (frozen) | 10 | 0.469% | 0.014 pp |
| sbts_final2, 300 s | 3 | 0.377% | 0.005 pp |
| dSB 32k alone (no tabu, so also no warm restarts) | 5 | 0.485% | 0.009 pp |
| sbts_final2 with cold restarts | 5 | 0.476% | 0.015 pp |
| dSB 4k alone (`sb_final`) | 10 | 0.656% | 0.008 pp |

Paired on (instance, seed): ramp 4k -> 32k (both without tabu) is worth 0.168 +/- 0.008 pp (32k better on
76/85 pairs); tabu + restarts 0.015 +/- 0.013 pp (12/42/31 pairs better/tied/worse for the ablation); restarts
alone 0.007 +/- 0.013 pp. **Correction:** the 2026-12-02 statements ("the project's own increment is 0.66% to
0.47%, via tabu polish and restarts") are wrong in attribution: about 90% of that increment is the longer
dSB ramp, a setting of the published method. Within a 30 s run the frozen solver does a median of 2 SB
batches; its result is essentially one 32k-step anneal plus one tabu polish.

### G-set against the strongest published heuristics (PUBLISHED values, not re-run)

BLS (Benlic and Hao 2013, preprint Table 2) and MOH (Ma and Hao 2017, arXiv:1510.09156v1 Table 1), 20 runs each on
a Xeon E5440, average time to best 786-20,422 s: mean gap 0.273% (BLS, 16 instances; its G72 average is a copy
of G67 in the source and is excluded) and 0.252% (MOH). Ours on the same 16 instances: 0.456% at 30 s, 0.362%
at 300 s. Per instance, ours beats the BLS average on 6/16 (30 s) and 7/16 (300 s), the MOH average on 4/17
and 6/17. By family: ahead of both on the four random graphs at 300 s (0.088% vs 0.306% / 0.198%); behind on
the eight toroidal +-1 grids (0.521% vs 0.208% / 0.227%) and on G70 (1.178% vs 0.708% / 0.700%).
Values and sources: `results/gset_published/published_gset_55_81.json`.

**Status against the owner target ("beat SOTA"):** not met on the G-set. The solver beats MQLib BURER2002 and
HH at equal wall clock and is far faster than BLS/MOH, but its averages are below the published BLS/MOH
averages overall, and no best-known value was reached.

### TVM: held-out set 3 and the re-measure of sets 1+2 (MEASURED, `compiler_tvm/summarize_v3.py`)

Set 3 (ViT-B/16 and ResNet-18 stride-2 layers) was defined in commit 54b7b12 before any v3 measurement.
vit_qk was used in the v3 pilot (runs 110358, 111933) and is excluded from the held-out geomean.

| Version | Held-out tasks | Geomean speed vs MS-2000 mean of 3 seeds | vs best MS seed | Wins | Worst | Tuning time ratio |
|---|---|---|---|---|---|---|
| v1 | 7 | 0.784x (GSD 1.12) | 0.775x | 0/7 | 0.691x | 116x less |
| v2 | 7 | 0.759x (GSD 1.32) | 0.750x | 0/7 | 0.521x | 116x less |
| v3 | 7 | **0.991x** (GSD 1.13) | 0.979x | 2/7 | 0.910x | 39x less |

vit_qk (development task for v3): MS-2000 0.2749 ms mean (seeds 0.181 / 0.323 / 0.320 ms), v3 0.0717 ms
(3.84x). All outputs correct. Table: `results/tvm_head_to_head/set3/`.

**Correction:** the 2026-12-02 reading "the analytic scheduler reaches 93-98% of MetaSchedule" does not carry
over to a fresh task set for v1 and v2 (78% and 76% on set 3, mostly the ViT GEMMs); v3 (padding and packing of
non-contiguous vector operands, measured local search of at most 96 trials) restores 99%.

Re-measure of sets 1+2 with stored MetaSchedule schedules (run 112424, 22 tasks; v3 was designed after seeing
these sets, so this is a development view): v2 0.980x and v3 0.985x geomean over 19 tasks (excluding the
pilot tasks bert_qkvo, r50_c3 and the v3 pilot task bert_qk); bert_qk itself improves from 0.688x (v2) to
0.877x (v3). Table: `results/tvm_head_to_head/set12_v3_remeasure/`.

Analytic-model ablation (run 114926, `compiler_tvm/summarize_ablation.py`): replacing the model by random
candidates with the same trial budget makes schedules 1.054x slower (geomean over 14 tasks x 3 search seeds;
per-seed 1.083 / 1.045 / 1.034; model better in 31 of 42 runs). Table: `results/tvm_head_to_head/ablation_v3rand/`.

**Status against the owner target ("beat tuned TVM"):** not met. MetaSchedule with 2000 trials remains faster
on held-out tasks (v3 0.991x geomean, 2/7 wins). The audit's fairer baseline, MetaSchedule with a pretrained
(warm) cost model, was not run; it would make the comparison harder for the analytic scheduler, not easier.

### AWS spend (MODEL estimate, `benchmarks/aws_spend.py`, `results/ledger/spend_summary/`)

| Group | Launched | Started | Instance-hours | Estimated USD |
|---|---|---|---|---|
| G-set GPU solver | 22 | 22 | 15.5 | 5.90 |
| MQLib baseline | 4 | 4 | 1.8 | 0.61 |
| TVM compiler study | 17 | 16 | 26.4 | 9.54 |
| Ising link | 1 | 1 | 0.1 | 0.02 |
| Total | 44 | 43 | 43.7 | 16.07 |

(Supersedes the 2026-12-02 figure of 30 runs / USD 11.4, which predated the second batch.) Run-time = ledger
end (or spot interruption) minus start, plus 5 min boot; spot prices as recorded, on-demand list prices.

### Other findings of the 2026-12-21 pass

- The Amazon Braket tasks of 2026-09-16/18 (bucket `amazon-braket-us-east-1-969739653654`, 30 tasks: SV1, IonQ
  Forte, QuEra Aquila) belong to CCE-QOS (their task IDs are in CCE-QOS `results/quantum_braket/task_ledger.json`;
  the circuits are QAOA on chain3/chain5/random11 instances). They are not part of this project.
- Actions blocked by safety checks on 2026-12-02 (session transcript of the NPU agent): at 05:16 UTC a local
  16-trial MetaSchedule API probe in the scratchpad was denied by the auto-mode classifier (the agent read the
  API source instead); at 08:06 UTC a compound command that patched `cloud/entry_gset_gpu.sh`, ran
  `rm -rf results/aws/20261202-07*-npu-gset/*/`, committed and relaunched the G-set tests was stopped by the
  built-in wide-removal check. It was re-run without the removal, so the failed-run logs were kept (commit 579c151).
- Citation corrections: arXiv:2611.20124 (QA-CMIF) is a gesture-recognition paper with no Max-Cut content and
  must not be cited as G-set prior art; TESB (Commun. Phys. 9:100, 2026) reports G1-G30 and K2000 only; "Goudet
  et al. 2024" is Goudet, Goeffon, Hao, Comput. Oper. Res. 168:106684 (UBQP island framework), cited only for
  best-known values.

### Novelty verdict (unchanged in substance)

No new algorithm. The paper's contribution is a clean-protocol measurement with paired ablations and a
structure-resolved comparison; the GPU kernel and the TVM analytic scheduler are engineering. The one idea of
our own that was tested (amplitude-guided tabu) is negative.

### Open items that need new compute (not run; estimates at recorded spot prices)

| Item | Cost estimate |
|---|---|
| Time-matched BLS / MOH runs on a CPU (17 instances x 10 runs x 300 s on a c7a.4xlarge), if the authors' code can be obtained | about USD 0.3-0.8 |
| dSB ramps of 64k steps where they fit the budget (n <= 10000), 5 seeds at 60 s | about USD 0.3-0.8 |
| Remaining G55 / G56 one-hour record seeds (6 each) | about USD 2.4 (spot) to 6.3 (on demand) |
| MetaSchedule with a pretrained cost model on set 3 (7 tasks x 3 seeds x 2000 trials) | about USD 2.3, plus the cost-model training data |
| Final re-measurement of r18_ds_1x1s2 on set 3 | about USD 0.1 |

## 2026-12-21 (night): X-factor analysis (Addenda 2 and 3)

Question: on which measurable axis, if any, is either result genuinely better than the strongest published
method, compared fairly?

### G-set solver: quality versus time, energy and cost

Script `benchmarks/gset_time_to_target.py`, table `results/gset_aws/time_to_target/summary.md` (MEASURED from the
committed trajectories; BLS, MOH and Cosm values PUBLISHED).

- Time to the published BLS average: reached by most runs on 7 instances (G55, G56, G58, G59, G60, G61, G63) in a
  median 12-56 s, against an average BLS time to best of 786-7420 s on one Xeon E5440 core: 44x-618x sooner.
  Hardware is not matched (2008 CPU core vs 2018 GPU), so this overstates any algorithmic speedup. On the
  eight toroidal grids and G70 the BLS average is not reached in 300 s.
- The current state of the art is Cosm (Zick, Shukla, Marakov, arXiv:2605.30355v4, vectorised CPU heuristic,
  2x Xeon Gold 6544Y, 32 cores): 99%-probability time to the best-known cut 9.46 s (G60), 15.05 s (G61),
  205.8 s (G64), 2.43 s (G70), with measured CPU-package energy 4.99 / 7.97 / 108.75 / 1.24 kJ; it also reaches
  the certified optima of G72, G77, G81. Our solver reaches no best-known cut in 300 s (about 21 kJ at the T4's
  70 W board limit). The simulated bifurcation machine of Goto et al. (2021), as tabulated by Cosm, has higher
  best cuts than ours on all 7 instances where both are known (by 2 to 88).
- Dollars: one 30 s solve costs USD 0.0044 on an on-demand T4 (USD 0.526/h), but at a quality below what Cosm
  reaches in seconds; there is no equal-quality point at which we are cheaper.
- Scaling with n: one 32k-step anneal takes 12-19 s for n = 5,000-20,000 because the replica count is halved as
  n doubles; the gap to the best-known cut grows with n on the toroidal family (0.29% G57 to 0.66% G81 at 300 s).

**Verdict: no X factor against the state of the art.** The only advantage is against 2013-era local search on
older hardware and against MQLib at equal wall clock. The paper now says this in its abstract and results
(new table "Time to quality").

### Compiler: tuning cost to reach a given schedule speed (new runs, MEASURED)

Runs: pilot `20261221-001806-npu-tvm` (1 task, 1 seed, 128 trials) and `20261221-002440-npu-tvm` (8 set-3 tasks x
3 seeds x 256 trials), both c7a.4xlarge spot at USD 0.34/h. Warm baseline: MetaSchedule's XGB cost model
pretrained on 26,400 measured trials sampled from the 66 finished cold tuning databases of task sets 1 and 2
(same instance type; set 3 never contributes; 227 s of training), then tuned online as usual
(`compiler_tvm/warm_cost_model.py`, `run_task.py --ms-warm-from`). Analyses: `compiler_tvm/time_to_match.py`,
`compiler_tvm/pareto_tuning.py`; tables in `results/tvm_head_to_head/{time_to_match_set3,time_to_match_set3_warm,
set3_warm,pareto_set3}/`, figure `results/tvm_head_to_head/pareto_set3/pareto_set3.png`.

| Held-out set 3 (7 tasks x 3 seeds) | Cold MetaSchedule (default) | Warm MetaSchedule (pretrained XGB) |
|---|---|---|
| Trials to match analytic v3 (median) | 256 (124 s) | 32, its first batch (31 s) |
| Runs never matching v3 | 4 of 21 within 2000 trials | 3 of 21 within 256 trials (all vit_pv) |
| Geomean time-to-match / v3 tuning time (matched runs) | 6.9x | 1.45x |
| v3 speed vs MetaSchedule's first batch (about 30 s) | 1.38x | 0.993x |
| Speed vs cold MS-2000 at about 30 s / 120 s (geomean) | 0.72x / 0.96x | 0.99x / 1.01x |

Analytic v3: 0.99x the speed of cold MS-2000 at a median 23-24 s of tuning.

**Verdict: the tuning-time X factor does not survive a fair baseline.** Against cold MetaSchedule the analytic
scheduler reaches the same speed about 7x sooner (not the 39x of the earlier tuning-time ratio, which compared
against the full 2000-trial run). Against MetaSchedule with a cost model pretrained on other workloads of the
same machine, the first 32-trial batch already matches v3 (0.993x) at about the same time. The remaining
advantages are narrow: (a) v3 needs no training corpus (the warm model used 66 x 15 min of prior tuning);
Roller (OSDI 2022) already established construction-based compilation without such data; (b) on vit_pv (attention
P x V with a non-contiguous operand) v3's operand packing gives 1.22-1.29x over every MetaSchedule schedule, a
layout effect that ALT (EuroSys 2023) addresses by joint layout and loop search, and it does not generalise
(bert_qk: v3 0.88x). Memory traffic and cache behaviour of the schedules were not measured: hardware performance
counters are not exposed on c7a.4xlarge, and estimating them for MetaSchedule's schedules would need TVM locally.

### Decision and recommendation

Neither line has a genuine advantage over the strongest fair baseline on any axis measured (quality, time to
target, energy, dollars, tuning time). The G-set preprint in `paper/` stays the project's write-up, rewritten to
state this plainly; **it is not recommended for submission as a research paper, and nothing here supports a
patent.** What would make it publishable: a new mechanism that beats Cosm's time to target on at least one
instance family under a matched protocol, or, for the compiler, a schedule-space extension (for example
analytic layout and packing co-selection) that beats warm MetaSchedule and ALT on a broad attention benchmark.

### Spend of this pass

| Run | Hours | USD |
|---|---|---|
| 20261221-001806-npu-tvm (pilot) | 0.08 | 0.06 |
| 20261221-002440-npu-tvm (warm MetaSchedule, set 3) | 1.05 | 0.38 |
| Total of this pass (allotment USD 5) | 1.13 | 0.44 |

Project total from the ledger: 46 launches, USD 16.51 (`results/ledger/spend_summary/`). Both instances were
confirmed terminated with `aws ec2 describe-instances`.
