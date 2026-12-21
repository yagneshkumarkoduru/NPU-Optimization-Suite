# NPU Optimization Suite

[![CI](https://github.com/yagneshkumarkoduru/NPU-Optimization-Suite/actions/workflows/ci.yml/badge.svg)](https://github.com/yagneshkumarkoduru/NPU-Optimization-Suite/actions)
[![Paper](https://img.shields.io/badge/Preprint-G--set%20simulated%20bifurcation-7c3aed.svg)](paper/PAPER.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Author:** Yagnesh Kumar Koduru, Independent Researcher

This repository holds three lines of work on optimisation for neural-network hardware. Their status as of
2026-12-21 (full evidence, protocols and negatives in [`EVIDENCE.md`](EVIDENCE.md)):

| Line | Main result | Label | Status |
|---|---|---|---|
| **G-set Max-Cut with GPU simulated bifurcation** (`ising_gpu/`) - the paper | Frozen dSB-32k + CUDA tabu on one T4: mean gap to best-known **0.469% +/- 0.014** (G55-G81, 10 seeds x 30 s) and **0.377% +/- 0.005** (3 seeds x 300 s); MQLib BURER2002 at the same 30 s: 1.663% +/- 0.030 (16/17 instances to us). Behind the published BLS / MOH averages overall (0.273% / 0.252%); ahead of them only on the random-graph family. No best-known value reached; the 2026 state of the art (Cosm) reaches the best-known cuts of G60, G61, G70 in 2-15 s, which this solver never reaches in 300 s. Ablation: almost all of the gain over standard dSB comes from longer annealing ramps (0.168 +/- 0.008 pp), not from the tabu polish (0.015 +/- 0.013 pp). | MEASURED (BLS/MOH PUBLISHED) | Preprint: [`paper/`](paper/) ([`PAPER.md`](paper/PAPER.md), [`REPRODUCE.md`](paper/REPRODUCE.md)) |
| **Analytic TVM scheduler vs tuned MetaSchedule** (`compiler_tvm/`) | Held-out set 3 (7 tasks): analytic v3 runs at **0.991x** the speed of MetaSchedule-2000 schedules (2/7 wins) after about 24 s of tuning. Cold MetaSchedule needs about 7x longer to match it; MetaSchedule with a cost model pretrained on other tasks matches it in its first 32-trial batch (0.993x at about 31 s). No advantage over a fair baseline. | MEASURED | Engineering result; kept in EVIDENCE.md |
| **Ising formulation of two-die operator partitioning** (`ising_link/`) | SB reaches the CP-SAT optimum on BERT-base and ResNet-50, but CP-SAT is exact in under 0.03 s | MODEL traffic, MEASURED time | Negative for speed; kept in EVIDENCE.md |

Novelty, stated plainly: none of these is a new algorithm, and after the time, energy and tuning-cost analysis of 2026-12-21 none shows an advantage over the strongest fair baseline; the preprint is kept as an honest technical report and is not recommended for submission. Discrete SB (Goto et al., Sci. Adv. 2021), SB with tabu
search (TESB, Commun. Phys. 2026), tabu search for Max-Cut and analytic blocking models (Low et al., TOMS 2016;
Roller, OSDI 2022) are published. What is ours is the clean-protocol measurement, the ablations, and the GPU / TVM
engineering.

The sections below describe the earlier analytical-model components (polyhedral tiling, roofline double-buffering,
chiplet placement). Their numbers are MODEL outputs on synthetic or layer-shape workloads, not hardware measurements.

---

## 1. Suite Overview & Problem Statement

Accelerating deep learning models on domain-specific Neural Processing Units (NPUs) requires joint optimization across physical hardware and compilation layers:
1. **Polyhedral Loop Fusion & Tiling:** Restructuring kernel loop nests to stream data through registers, eliminating off-chip DRAM traffic and maximizing operational intensity within L1 scratchpads.
2. **Memory Hierarchy & Latency Hiding:** Overlapping DMA transfers with arithmetic execution using asynchronous ping-pong double-buffering.
3. **Heterogeneous 2.5D/3D Chiplet Interconnects:** Mapping communicating subgraphs onto physical dies via Universal Chiplet Interconnect Express (UCIe) and amortizing memory bandwidth with tree speculative decoding.

Traditional compilers treat these layers as independent, decoupled optimization passes, introducing severe phase-ordering pathologies. 

The **NPU Optimization Suite** combines these three subsystems into one research compiler pipeline (analytical models and Python reference implementations):

> **Evidence status (2026-09-10):** All headline numbers in this README are traced to exact output files and live re-runs. See [**`EVIDENCE.md`**](EVIDENCE.md) for the verification log. All metrics are computed from the models in this repository; timing-based figures vary run to run.

```text
        Workload Neural Graph (ONNX / TVM TIR)
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│  Polyhedral Loop Tiling & Affine TVM-TIR Emitter            │
│  - 55.9x avg lower DRAM traffic vs no-reuse baseline (analytic; ideal-cache bound 0.21-0.98x)                   │
│  - 98.64% Effective L1 Cache Hit Rate                       │
│  - Mixed-Precision Tile Footprint (56 KB <= 64 KB)          │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│  NPU Roofline & Asynchronous Double-Buffering               │
│  - Operational intensity boundary analysis (I* = 250 FLOP/B)│
│  - 45.10% Memory Latency Hidden via Ping-Pong DMA Buffers    │
│  - 1.82x Throughput Acceleration                            │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│  2.5D UCIe Chiplet Interconnect & Speculative Pass          │
│  - Exhaustive QAP Die-to-Die Routing (37.81% Traffic Relief)│
│  - 37.81% Interconnect Energy Cut (0.5 pJ/bit D2D)          │
│  - 1.91x LLM Speculative Tree Verification Acceleration     │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Implementation Architecture

The suite provides three implementation targets detailed in [`docs/IMPLEMENTATION_VERSIONS.md`](docs/IMPLEMENTATION_VERSIONS.md). The derivations are written up in [`docs/POLYHEDRAL_AND_CHIPLET_COMPILER_THEORY.md`](docs/POLYHEDRAL_AND_CHIPLET_COMPILER_THEORY.md).

### 2.1 Implementation Matrix

| Component | Target Substrate | Core Algorithmic Formulation | Primary Memory Scope | Measured or modeled result | Source Code |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Polyhedral Loop Tiling** | On-Chip Matrix Core | Iteration Space Convex Polyhedra, TVM-TIR | L1 Scratchpad ($64\text{ KB}$) | **11.1x - 79.5x** lower DRAM traffic than the *no-reuse naive* baseline (analytic model; see `results/real_workloads/real_layer_benchmark.json`) | [`implementations/v1_polyhedral_loop_tiling/`](implementations/v1_polyhedral_loop_tiling/) |
| **Roofline DMA Double-Buffering** | Systolic Array + DMA | Williams Roofline & Asynchronous Ping-Pong | L1 / L2 / DRAM Hierarchy | **$1.82\times$ Speedup**, $45.10\%$ Latency Hidden | [`implementations/v2_roofline_dma_double_buffering/`](implementations/v2_roofline_dma_double_buffering/) |
| **UCIe Chiplet Speculative Decoding** | Multi-Die Heterogeneous | QAP Interconnect Placement & Speculative Pass | UCIe D2D ($64\text{ GB/s}$, $<2\text{ ns}$) | **$1.91\times$ LLM Speedup**, $37.81\%$ Energy Cut | [`implementations/v3_ucie_chiplet_speculative_decoding/`](implementations/v3_ucie_chiplet_speculative_decoding/) |

---

## 3. Subsystem Directory Structure

- [**`implementations/`**](implementations/):
  - **`v1_polyhedral_loop_tiling/`**: Polyhedral loop nest optimizer and TVM-TIR code generator.
  - **`v2_roofline_dma_double_buffering/`**: Williams Roofline analyzer and asynchronous ping-pong DMA simulator.
  - **`v3_ucie_chiplet_speculative_decoding/`**: QAP chiplet placement optimizer and LLM speculative decoding pass.

- [**`memory_hierarchy_scheduling/`**](memory_hierarchy_scheduling/):
  - Multi-heuristic scheduling and 8-bank SRAM contention modeling (**26.47% scheduler cost cut**, **68.48% bank conflict cut** in the scheduling benchmark).

- [**`polyhedral_operator_fusion/`**](polyhedral_operator_fusion/):
  - In-register tensor streaming (**90.7% peak live activation compression**, computed by the fusion simulator).

- [**`quantum_bifurcation_qaoa/`**](quantum_bifurcation_qaoa/):
  - Ballistic Simulated Bifurcation Algorithm with a measured Simulated Annealing baseline. Measured on the 32-variable unified-pipeline instance (timings vary run to run, see [**`EVIDENCE.md`**](EVIDENCE.md)): single-run bSBA (150 steps) takes 1.6-2.1 ms but finds a worse energy (-33.6 vs SA's -42.76); bSBA with best-of-8 restarts (deterministic seed ramp) plus a feasibility-preserving 1-opt Ising-energy polish totals 12.9-14.4 ms and ties the SA baseline's best energy (-42.76) while the 400-sweep SA takes 28.2-41.0 ms, i.e. the same solution quality at 2.2-2.5x less wall time across paired runs, against a weak baseline (400-sweep pure-Python SA on one 32-variable instance; see EVIDENCE.md). The QAOA depth sweep (p = 1, 2, 3, 2p-parameter multi-start COBYLA vs exhaustive 2^14 ground state) measures approximation ratios 0.433 / 0.595 / 0.694.

- [**`baselines/`**](baselines/):
  - In-repo classical tiling baselines (no-tiling, naive fixed grid, greedy power-of-two) computed with the tiling engine's own INT8/INT32 cost model, plus an optional external TVM comparison harness.

- [**`unified_pipeline/`**](unified_pipeline/):
  - End-to-end compiler pipeline (`unified_npu_compiler.py`) and chiplet speculative pass.

- [**`tests/`**](tests/):
  - Pytest suite covering SRAM feasibility, roofline bounds, QAP optimality, and solver convergence.

- [**`docs/`**](docs/):
  - [`docs/POLYHEDRAL_AND_CHIPLET_COMPILER_THEORY.md`](docs/POLYHEDRAL_AND_CHIPLET_COMPILER_THEORY.md): derivations of the analytical models.
  - [`docs/IMPLEMENTATION_VERSIONS.md`](docs/IMPLEMENTATION_VERSIONS.md): Implementation matrix and comparisons.
  - [`docs/paper/RESEARCH_PAPER.md`](docs/paper/RESEARCH_PAPER.md), [`docs/paper/NPU_Optimization_Suite_IEEE_Micro.tex`](docs/paper/NPU_Optimization_Suite_IEEE_Micro.tex): superseded 2026-09 drafts about the analytical models, kept for history; the current preprint is [`paper/`](paper/).

---

## 4. Reproduction Commands

```bash
# Polyhedral Loop Tiling & TVM-TIR Emitter
python implementations/v1_polyhedral_loop_tiling/polyhedral_tiling_engine.py

# Williams Roofline & Asynchronous Double-Buffering
python implementations/v2_roofline_dma_double_buffering/roofline_double_buffering_engine.py

# 2.5D UCIe Chiplet Interconnect & Speculative Decoding Pass
python implementations/v3_ucie_chiplet_speculative_decoding/chiplet_speculative_compiler.py

# Master Unified Compiler Pipeline
python unified_pipeline/unified_npu_compiler.py

# In-Repo Classical Tiling Baselines (no-tiling / naive grid / greedy pow2 vs engine)
python baselines/classical_tiling_baselines.py

# Optional external TVM comparison harness (exits 0 with a notice if TVM is absent)
python baselines/tvm_comparison_harness.py

# Irregular and non-power-of-two workload benchmark
python benchmarks/irregular_workload_benchmark.py

# Test suite
python -m pytest -q tests/
```

---

## 5. Key Quantitative Benchmarks

All values computed by the code in this repository (see [`EVIDENCE.md`](EVIDENCE.md)).

### 5.1 Synthetic 1024^3 INT8 GEMM Benchmark

| Metric | Baseline | NPU Suite | Improvement |
|:---|:---:|:---:|:---:|
| **DRAM Transfer Volume (analytic, 1024^3 GEMM)** | 2.15 GB (no-reuse naive) | 0.03 GB (tiled model) | 73.3x vs no-reuse; 4.7x *above* the ideal-cache bound (0.21x) |
| **L1 Hit Rate** | 62.4% | **98.64%** | near-zero thrashing |
| **Memory Latency Hidden** | 0% | **45.10%** | DMA double-buffering |
| **PE Utilization** | 45.4% | **82.79%** | sustained throughput |
| **Cross-Die D2D Traffic** | 3,200 MB-hops | **1,990 MB-hops** | **37.81% cut** |
| **D2D Energy** | 12,800 uJ | **7,960 uJ** | **37.81% cut** |
| **LLM Speculative Speedup** | 1.00x | **1.91x** | speculative decoding |

### 5.2 Real Neural Network Layer Benchmark (NEW 2026-09-12)

DRAM traffic reduction on actual layer shapes from ResNet-50, MobileNetV2, ViT-B, GPT-2.
64 KB SRAM budget, INT8/INT32 dtype. Source: `benchmarks/real_workload_benchmark.py`.

| Layer | DRAM Reduction | L1 Hit Rate |
|:---|:---:|:---:|
| ResNet-50 L1 conv1 (112×112, 3×3×3→64) | **40.0x** | 97.5% |
| ResNet-50 L2 conv (56×56, 3×3×64→64) | **66.1x** | 98.5% |
| ResNet-50 L3 conv (28×28, 3×3×128→128) | **74.5x** | 98.7% |
| ResNet-50 L4 conv (14×14, 3×3×256→256) | **79.5x** | 98.7% |
| ResNet-50 L5 conv (7×7, 3×3×512→512) | **50.1x** | 98.0% |
| ResNet-50 1×1 projection | 24.0x | 95.8% |
| MobileNetV2 pointwise (112×112, 32→16) | 11.1x | 91.0% |
| ViT-B attention projection (197, 768→768) | **70.0x** | 98.6% |
| GPT-2 FC1 (1024, 768→3072) | **70.0x** | 98.6% |
| **Average across 9 real layers** | **55.9x** | **97.5%** |

Layers with large spatial maps and deep K (e.g., ResNet-50 L3-L4) achieve 70-80x.
Compact pointwise convolutions with small K achieve 11-24x - still large absolute savings.
All layers fit within the 64 KB SRAM constraint. Values are analytical model outputs.

### 5.3 Irregular and Non-Power-of-Two Workload Benchmark (NEW 2026-09-13)

Full polyhedral tile search (all integer tile sizes, step 8, DRAM-traffic minimization objective) vs greedy power-of-two blocking and the shipped engine on workloads that break the power-of-two assumption. Source: `benchmarks/irregular_workload_benchmark.py`. 64 KB SRAM budget, INT8/INT32 dtype. Values are analytical model outputs.

| Workload | Greedy pow2 | Polyhedral traffic-optimal | Advantage vs greedy |
|:---|:---:|:---:|:---:|
| 1000x768x512 GEMM | 64.25x | **83.80x** | **+30.43%** |
| 512x384x256 GEMM | 51.60x | **63.44x** | **+22.95%** |
| dilated-conv im2col 56x56 | 53.95x | **59.79x** | **+10.82%** |
| strided-access 2048x128x96 | 31.36x | **35.32x** | **+12.61%** |
| attention decode 8x64 | 14.67x | 10.15x | -30.77% (greedy wins) |
| attention decode 12x80 | 16.00x | 10.93x | -31.67% (greedy wins) |
| 1024^3 control (pow2) | 73.29x | 99.94x (closed form; 97.7x with exact edge-tile counting, see EVIDENCE.md) | +36.36% (closed form) |

**Irregular workloads (non-pow2 GEMM + irregular loop nests): +19.20% mean advantage** over greedy pow2. Target of >= +10% on irregular workloads: MET.

Honest scope: on small non-square attention decode shapes (M=8, M=12), greedy pow2 wins - the traffic-optimal search raises relative C-write traffic there. On square power-of-two GEMM the shipped engine already ties greedy at 73.29x; the polyhedral advantage only appears when the search opens to non-power-of-two tiles. See `EVIDENCE.md` for the full calibration note.

---

## 6. Author & Citation

**Yagnesh Kumar Koduru**  
GitHub: [@yagneshkumarkoduru](https://github.com/yagneshkumarkoduru)  
Portfolio: [yagneshkumarkoduru.vercel.app](https://yagneshkumarkoduru.vercel.app/)  

```bibtex
@misc{koduru2026npu,
  author = {Koduru, Yagnesh Kumar},
  title  = {Anneal Longer, Not More Often: Discrete Simulated Bifurcation on the Large G-set Max-Cut Instances under a Clean Selection Protocol},
  year   = {2026},
  note   = {Preprint, not peer reviewed},
  url    = {https://github.com/yagneshkumarkoduru/NPU-Optimization-Suite}
}
```
