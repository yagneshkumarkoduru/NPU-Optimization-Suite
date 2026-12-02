"""Time-budgeted solvers with best-so-far trajectories (for time-to-target).

mode="sb"    : SB family alone. Batches of R replicas are restarted until the
               wall-clock budget is spent; best cut over all replicas is kept.
mode="sbts"  : SB + batched GPU tabu search (a combination of published methods: discrete SB,
               Goto et al. 2021; tabu search; close to TESB, Commun. Phys. 2026). Each round runs one SB
               batch (cold start, or warm start around elite solutions), takes the
               top-k SB states, and polishes them with batched tabu search; the best
               tabu states form an elite pool used for warm restarts.

The clock starts before any device work for the instance (graph upload included)
and every trajectory point is taken after a device synchronisation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import numpy as np
import torch

from .graph import Graph, DeviceGraph, cut_value_np
from .sb import SBConfig, SBEngine
from .tabu import BatchedTabu


@dataclass
class SolverConfig:
    mode: str = "sbts"
    sb: SBConfig = field(default_factory=SBConfig)
    sb_replicas: int = 1024
    ts_chains: int = 64
    ts_iters_per_round: int = 20000
    ts_chunk: int = 1000
    tenure_min_frac: float = 0.01
    tenure_span_frac: float = 0.05
    warm_prob: float = 0.5
    warm_noise: float = 0.3
    warm_a_start: float = 0.5
    elite_size: int = 16
    block: int = 64
    tabu_impl: str = "torch"  # "torch" (BatchedTabu) or "cuda" (fused kernel, tabu_cuda.py)
    amp_guided: bool = False  # amplitude-guided tabu: freeze spins the SB run left settled (cuda tabu only)
    amp_min_free: float = 0.02  # if fewer spins than this fraction are unsettled, freeze nothing

    def to_dict(self):
        return asdict(self)


@torch.no_grad()
def settled_mask(engine, dg, sel, min_free):
    """Amplitude-guided tabu (candidate contribution, 2026-12-02): a spin is unsettled in a replica if
    its sign flipped at least once during the sampling phase of the SB ramp or it ended off the
    inelastic wall (|x| < 1). Unsettled spins and their graph neighbours stay free for the tabu
    polish; every other spin is frozen at its SB value. Returns (k, n) bool, True = frozen."""
    unsettled = (engine.flips[:, sel] > 0.5) | (engine.X[:, sel].abs() < 0.999)
    if getattr(dg, "_absW", None) is None:
        W = dg.W
        dg._absW = torch.sparse_csr_tensor(W.crow_indices(), W.col_indices(), W.values().abs(), size=W.shape)
    near = (dg._absW @ unsettled.float()) > 0
    free = unsettled | near
    frac = free.float().mean(0)  # per replica
    frozen = ~free
    frozen[:, frac < min_free] = False  # too few unsettled spins (e.g. ramp cut by the deadline): no freezing
    return frozen.T.contiguous()


def solve(g: Graph, budget_s: float, seed: int, cfg: SolverConfig, device="cuda", target: float | None = None,
          stop_at_target: bool = False):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    dg = DeviceGraph(g, device=device)
    n = g.n
    traj = []  # (time_s, best_cut)
    best = -float("inf")
    best_state = None
    elites = []  # list of (cut, state tensor (n,))
    tabu = None
    rounds = 0
    ttt = None
    free_fracs = []

    def record(c, state):
        nonlocal best, best_state, ttt
        if c > best:
            best = c
            best_state = state.detach().clone()
            el = time.perf_counter() - t0
            traj.append((el, best))
            if target is not None and ttt is None and best >= target - 1e-6:
                ttt = el

    def elapsed():
        return time.perf_counter() - t0

    if cfg.sb_replicas <= 0:
        # auto: R ~ 1e6/n (power of two) maximised replica-steps/s on the synthetic
        # validation graphs (RTX 4060 Laptop; profile 2026-12-01, 64..2048 replicas)
        R = int(2 ** round(np.log2(1.0e6 / n)))
        cfg = SolverConfig(**{**cfg.__dict__, "sb_replicas": int(min(2048, max(64, R)))})
    engine = SBEngine(dg, cfg.sb_replicas, cfg.sb)
    while rounds == 0 or elapsed() < budget_s:  # at least one SB batch, even if setup ate the budget
        rounds += 1
        x0, a_start = None, None
        if cfg.mode == "sbts" and elites and rng.random() < cfg.warm_prob:
            k = len(elites)
            idx = torch.from_numpy(rng.integers(0, k, cfg.sb_replicas)).to(dg.device)
            E = torch.stack([e[1].float() for e in elites], 1)  # (n, k)
            x0 = (1.0 - cfg.warm_noise) * E[:, idx] + cfg.warm_noise * (2 * torch.rand((n, cfg.sb_replicas),
                                                                                    generator=gen, device=dg.device) - 1)
            a_start = cfg.warm_a_start
        S, cuts = engine.run(gen, x0=x0, a_start=a_start, deadline=t0 + budget_s)
        top = torch.topk(cuts, 1).indices[0]
        torch.cuda.synchronize() if dg.device.type == "cuda" else None
        record(float(cuts[top]), S[:, top])
        if cfg.mode == "sb":
            continue
        k = min(cfg.ts_chains, cfg.sb_replicas)
        sel = torch.topk(cuts, k).indices
        if tabu is None:
            if cfg.tabu_impl == "cuda":
                from .tabu_cuda import CudaTabu
                tabu = CudaTabu(dg, k, gen)
            else:
                tabu = BatchedTabu(dg, k, gen, block=cfg.block)
        frozen = None
        if cfg.amp_guided:
            frozen = settled_mask(engine, dg, sel, cfg.amp_min_free)
            free_fracs.append(float(1.0 - frozen.float().mean()))
        tabu.load(S[:, sel].T.contiguous(), max(3, int(cfg.tenure_min_frac * n)),
                  max(1, int(cfg.tenure_span_frac * n)), **({"frozen": frozen} if frozen is not None else {}))
        done = 0
        while done < cfg.ts_iters_per_round and elapsed() < budget_s:
            tabu.run(cfg.ts_chunk)
            done += cfg.ts_chunk
            j = int(torch.argmax(tabu.best_cut))
            record(float(tabu.best_cut[j]), tabu.best_s[j])
            if stop_at_target and ttt is not None:
                break
        # elite pool update
        order = torch.argsort(tabu.best_cut, descending=True)[: cfg.elite_size]
        seen = {round(e[0]) for e in elites}
        for j in order.tolist():
            c = float(tabu.best_cut[j])
            if round(c) in seen:
                continue
            elites.append((c, tabu.best_s[j].clone()))
            seen.add(round(c))
        elites.sort(key=lambda e: -e[0])
        elites = elites[: cfg.elite_size]
        if stop_at_target and ttt is not None:
            break
    total = elapsed()
    s_np = best_state.cpu().numpy()
    verified = cut_value_np(g, s_np)
    return {
        "best_cut": best,
        "verified_cut": verified,
        "time_to_target_s": ttt,
        "trajectory": [(round(a, 4), b) for a, b in traj],
        "rounds": rounds,
        "free_frac_mean": (sum(free_fracs) / len(free_fracs)) if free_fracs else None,
        "wall_s": total,
        "state": s_np,
    }
