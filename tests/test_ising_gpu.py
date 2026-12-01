"""Correctness tests for the in-house SB family / tabu hybrid (run on CPU, small graphs)."""
import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ising_gpu import DeviceGraph, SBConfig, SBEngine, BatchedTabu, solve, cut_value_np  # noqa: E402
from ising_gpu.hybrid import SolverConfig  # noqa: E402
from ising_gpu.synth import random_graph, torus  # noqa: E402


def brute_force_maxcut(g):
    best = -1
    for bits in itertools.product([-1.0, 1.0], repeat=g.n - 1):
        s = np.array((1.0,) + bits)
        best = max(best, cut_value_np(g, s))
    return best


def test_cut_formula_matches_verifier():
    g = random_graph(30, 0.3, True, 1)
    dg = DeviceGraph(g, device="cpu")
    S = torch.where(torch.rand(30, 8) > 0.5, 1.0, -1.0)
    c = dg.cuts(S)
    for r in range(8):
        assert abs(float(c[r]) - cut_value_np(g, S[:, r].numpy())) < 1e-4


def test_tabu_gains_stay_consistent():
    g = torus(6, 7, True, 3)
    dg = DeviceGraph(g, device="cpu")
    gen = torch.Generator()
    gen.manual_seed(0)
    tb = BatchedTabu(dg, 4, gen, block=8, use_graph=False)
    S = torch.where(torch.rand(4, g.n, generator=gen) > 0.5, 1.0, -1.0)
    tb.load(S, 3, 5)
    tb.run(400)
    sf = tb.s.float()
    g_true = sf * dg.matmul(sf.T.contiguous()).T
    assert torch.equal(g_true, torch.floor(tb.gn - tb.u + 0.25))
    for r in range(4):
        assert abs(float(tb.cut[r]) - cut_value_np(g, tb.s[r].numpy())) < 1e-6
        assert abs(float(tb.best_cut[r]) - cut_value_np(g, tb.best_s[r].numpy())) < 1e-6


def test_stability_cap_prevents_uniform_collapse():
    # dense unit-weight graph: without the dt cap, dSB/bSB collapse to cut 0
    g = random_graph(200, 0.3, False, 5)
    dg = DeviceGraph(g, device="cpu")
    gen = torch.Generator()
    gen.manual_seed(0)
    eng = SBEngine(dg, 16, SBConfig(variant="bsb", steps=300), use_graph=False)
    _, c = eng.run(gen)
    assert float(c.max()) > 0.5 * g.total_weight


@pytest.mark.parametrize("mode", ["sb", "sbts"])
def test_solver_reaches_exact_optimum_on_small_graph(mode):
    g = random_graph(16, 0.4, True, 11)
    opt = brute_force_maxcut(g)
    cfg = SolverConfig(mode=mode, sb=SBConfig(variant="dsb", steps=200, sample_every=10), sb_replicas=64,
                       ts_chains=8, ts_iters_per_round=400, ts_chunk=200)
    r = solve(g, 1.0, 0, cfg, device="cpu", target=opt)
    assert r["verified_cut"] == r["best_cut"]
    assert r["verified_cut"] == opt
