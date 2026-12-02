"""Named solver configurations.

Candidates are compared on synthetic validation graphs only (benchmarks/sb_validation.py,
results/gset_validation/). The winners are frozen into FINAL below before any G-set run.
"""
from __future__ import annotations

import copy

from .hybrid import SolverConfig
from .sb import SBConfig


def _sb(variant, **kw):
    return SolverConfig(mode="sb", sb=SBConfig(variant=variant, steps=kw.pop("steps", 1000), **kw), sb_replicas=0)


def _ts(variant, **kw):
    sbkw = {k: kw.pop(k) for k in list(kw) if k in SBConfig.__dataclass_fields__}
    sb = SBConfig(variant=variant, steps=sbkw.pop("steps", 500), sample_every=sbkw.pop("sample_every", 10), **sbkw)
    return SolverConfig(mode="sbts", sb=sb, sb_replicas=0, **kw)


CONFIGS = {
    # SB family alone (no local search)
    "sb_bsb": _sb("bsb"),  # Goto 2021 schedule (+ stability-capped dt)
    "sb_dsb": _sb("dsb"),
    "sb_bsb_sampled": _sb("bsb", sample_every=10),
    "sb_dsb_sampled": _sb("dsb", sample_every=10),
    "sb_hdsb": _sb("hdsb", gamma=0.02, sample_every=10),
    "sb_sdsb": _sb("sdsb", T0=0.05, sample_every=10),
    "sb_dsb_adaptive": _sb("dsb", sample_every=10, adaptive=True),
    "sb_dsb_long": _sb("dsb", steps=4000, sample_every=10),
    # SB + GPU tabu hybrid (combination of published methods; cf. TESB, Commun. Phys. 2026)
    "sbts_dsb": _ts("dsb"),
    "sbts_bsb": _ts("bsb"),
    "sbts_dsb_cold": _ts("dsb", warm_prob=0.0),
    "sbts_dsb_longts": _ts("dsb", ts_iters_per_round=100000),
    "sbts_dsb_tenure_hi": _ts("dsb", tenure_min_frac=0.02, tenure_span_frac=0.10),
    "sbts_dsb_shortts": _ts("dsb", ts_iters_per_round=5000, ts_chunk=1000),
    # fused CUDA tabu (engineering, tabu_cuda.py); candidates for the large-graph validation
    "sbts_cu_64_2e5": _ts("bsb", tabu_impl="cuda", ts_chains=64, ts_iters_per_round=200000, ts_chunk=20000),
    "sbts_cu_256_2e5": _ts("bsb", tabu_impl="cuda", ts_chains=256, ts_iters_per_round=200000, ts_chunk=20000),
    "sbts_cu_64_1e6": _ts("bsb", tabu_impl="cuda", ts_chains=64, ts_iters_per_round=1000000, ts_chunk=50000),
    "sbts_cu_256_1e6": _ts("bsb", tabu_impl="cuda", ts_chains=256, ts_iters_per_round=1000000, ts_chunk=50000),
    # dSB-seeded variants (long dSB ramps, as in sb_dsb_long) with the fused CUDA tabu as polish
    "sbts_cu_dsb4k_64_2e4": _ts("dsb", steps=4000, tabu_impl="cuda", ts_chains=64, ts_iters_per_round=20000,
                                ts_chunk=20000),
    "sbts_cu_dsb4k_64_2e5": _ts("dsb", steps=4000, tabu_impl="cuda", ts_chains=64, ts_iters_per_round=200000,
                                ts_chunk=50000),
    "sbts_cu_dsb4k_256_2e5": _ts("dsb", steps=4000, tabu_impl="cuda", ts_chains=256, ts_iters_per_round=200000,
                                 ts_chunk=50000),
    "sbts_cu_dsb1k_256_1e6": _ts("dsb", steps=1000, tabu_impl="cuda", ts_chains=256, ts_iters_per_round=1000000,
                                 ts_chunk=50000),
    # variants around the dSB-seeded short-polish candidate (third validation round)
    "sbts_cu_dsb4k_64_5e3": _ts("dsb", steps=4000, tabu_impl="cuda", ts_chains=64, ts_iters_per_round=5000,
                                ts_chunk=5000),
    "sbts_cu_dsb8k_64_2e4": _ts("dsb", steps=8000, tabu_impl="cuda", ts_chains=64, ts_iters_per_round=20000,
                                ts_chunk=20000),
    "sbts_cu_dsb4k_128_2e4": _ts("dsb", steps=4000, tabu_impl="cuda", ts_chains=128, ts_iters_per_round=20000,
                                 ts_chunk=20000),
    "sbts_cu_dsb4k_64_2e4_cold": _ts("dsb", steps=4000, tabu_impl="cuda", ts_chains=64, ts_iters_per_round=20000,
                                     ts_chunk=20000, warm_prob=0.0),
    # fourth validation round: longer dSB ramps (the trend 4k -> 8k improved the validation score)
    "sbts_cu_dsb16k_64_2e4": _ts("dsb", steps=16000, tabu_impl="cuda", ts_chains=64, ts_iters_per_round=20000,
                                 ts_chunk=20000),
    "sbts_cu_dsb16k_64_5e3": _ts("dsb", steps=16000, tabu_impl="cuda", ts_chains=64, ts_iters_per_round=5000,
                                 ts_chunk=5000),
    "sbts_cu_dsb32k_64_2e4": _ts("dsb", steps=32000, tabu_impl="cuda", ts_chains=64, ts_iters_per_round=20000,
                                 ts_chunk=20000),
    # ablations of sbts_final2 (G-set test, 2026-12-02): remove the tabu polish / the elite warm restarts
    "abl_dsb32k_notabu": _sb("dsb", steps=32000, sample_every=10),
    "abl_final2_cold": _ts("dsb", steps=32000, tabu_impl="cuda", ts_chains=64, ts_iters_per_round=20000,
                           ts_chunk=20000, warm_prob=0.0),
    # amplitude-guided tabu (candidate contribution): sbts_final2 with tabu restricted to unsettled spins
    "sbts_final2_amp": _ts("dsb", steps=32000, tabu_impl="cuda", ts_chains=64, ts_iters_per_round=20000,
                           ts_chunk=20000, amp_guided=True),
    # tabu-heavier pair (tabu has a larger share of the budget), with and without amplitude guidance
    "sbts_dsb8k_2e5": _ts("dsb", steps=8000, tabu_impl="cuda", ts_chains=64, ts_iters_per_round=200000,
                          ts_chunk=50000),
    "sbts_dsb8k_2e5_amp": _ts("dsb", steps=8000, tabu_impl="cuda", ts_chains=64, ts_iters_per_round=200000,
                              ts_chunk=50000, amp_guided=True),
}

# Frozen after the validation sweep (see results/gset_validation/validation.json)
FINAL = {"sb_final": "sb_dsb_long", "sbts_final": "sbts_bsb",  # chosen 2026-12-01, validation.json
         # chosen 2026-12-02 on the large synthetic validation set (4 rounds, results/aws/*-npu-gset/
         # validation_large.runs.jsonl, combined score 0.999192 vs 0.997824 for sb_dsb_long); frozen before G-set
         "sbts_final2": "sbts_cu_dsb32k_64_2e4"}


def get(name: str) -> SolverConfig:
    if name in FINAL:
        return copy.deepcopy(CONFIGS[FINAL[name]])
    return copy.deepcopy(CONFIGS[name])
