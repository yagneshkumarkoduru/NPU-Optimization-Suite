"""Batched simulated-bifurcation (SB) family for Max-Cut on GPU (PyTorch tensors).

All replicas evolve in parallel: X, Y have shape (n, R). Couplings J = -W.

Variants
--------
bsb   ballistic SB (Goto et al., Sci. Adv. 7, eabe7953, 2021): force c0*J x, inelastic walls.
dsb   discrete SB (same paper): force c0*J sign(x).
hdsb  heated dSB: momentum is amplified by (1 + gamma*dt) each step before the walls act,
      after the "heated SB" idea of Kanao & Goto (Commun. Phys. 2022); reimplemented here
      from the published description, not from their code.
sdsb  stochastic dSB (incremental; cf. Kanao and Goto, Commun. Phys. 2022, thermal fluctuation): Gaussian kicks on y with an annealed amplitude
      T(t) = T0 * (1 - t/M), added to dSB.

Engineering additions (switchable; settings chosen on synthetic validation graphs only):
  * stability-capped time step: the symplectic-Euler update is unstable when
    dt^2 (a0 + c0 rho(W)) > 4 (rho = spectral radius). Graphs with all-positive
    weights (G1-G5, G22-G26, ...) have rho ~ mean degree, and with Goto's c0 and
    dt = 1.25 the uniform mode explodes (cut 0). dt is capped at
    dt_safety * 2 / sqrt(a0 + c0 rho).
  * trajectory sampling: the sign state of every replica is scored every
    `sample_every` steps in the final `sample_frac` of the ramp; the best state seen
    per replica is kept (not only the end state).
  * adaptive time step (adaptive=True): per-replica dt is multiplied by 1.1 when the
    sampled cut did not decrease and by 0.7 when it decreased, clipped to
    [0.25, 1] x dt_cap.
  * warm start: x0 can be given (an elite +-1 state mixed with noise) with the pump
    starting at a fraction `a_start` of a0, which turns SB into a restart operator
    around elite solutions.
Steps are issued in blocks captured as CUDA graphs (launch overhead removed).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch

from .graph import DeviceGraph


@dataclass
class SBConfig:
    variant: str = "dsb"
    steps: int = 1000
    dt: float = 1.25
    dt_safety: float = 0.9
    a0: float = 1.0
    c0_scale: float = 0.5
    gamma: float = 0.0  # heating strength (hdsb)
    T0: float = 0.0  # noise amplitude (sdsb)
    sample_every: int = 0  # 0 = only score the end state
    sample_frac: float = 0.3
    adaptive: bool = False
    a_start: float = 0.0  # warm-start pump offset in [0, 1)


def c0_value(dg: DeviceGraph, scale: float = 0.5) -> float:
    # Goto et al. 2021: c0 = 0.5 * sqrt(N-1) / ||J||_F (equivalently 0.5 / (sigma sqrt(N))).
    return scale * math.sqrt(max(dg.n - 1, 1)) / max(dg.fro, 1e-12)


def spectral_radius(dg: DeviceGraph, iters: int = 60) -> float:
    if getattr(dg, "_rho", None) is not None:
        return dg._rho
    g = torch.Generator(device=dg.device)
    g.manual_seed(12345)
    v = torch.randn((dg.n, 1), device=dg.device, generator=g)
    lam = 0.0
    for _ in range(iters):
        w = dg.matmul(v)
        lam = float(w.norm() / v.norm())
        v = w / w.norm()
    dg._rho = lam * 1.02  # small margin for power-iteration underestimate
    return dg._rho


class SBEngine:
    """Reusable batched SB integrator for one graph, replica count and config."""

    def __init__(self, dg: DeviceGraph, R: int, cfg: SBConfig, use_graph: bool = True):
        self.dg, self.R, self.cfg = dg, R, cfg
        n, dev = dg.n, dg.device
        self.c0 = c0_value(dg, cfg.c0_scale)
        rho = spectral_radius(dg)
        self.dt_cap = min(cfg.dt, cfg.dt_safety * 2.0 / math.sqrt(cfg.a0 + self.c0 * rho))
        self.discrete = cfg.variant in ("dsb", "hdsb", "sdsb")
        self.X = torch.zeros((n, R), device=dev)
        self.Y = torch.zeros((n, R), device=dev)
        self.dt = torch.full((1, R), self.dt_cap, device=dev)
        self.best_cut = torch.zeros((R,), device=dev)
        self.best_S = torch.ones((n, R), device=dev)
        self.last_cut = torch.zeros((R,), device=dev)
        # settledness statistics for amplitude-guided tabu (sampling phase only): sign flips of each
        # spin between consecutive samples
        self.flips = torch.zeros((n, R), device=dev)
        self.prevS = torch.zeros((n, R), device=dev)
        self.k = torch.zeros((), dtype=torch.long, device=dev)
        self.pump = torch.zeros((cfg.steps + 1,), device=dev)  # -(a0 - a(t))
        self.noise_amp = torch.zeros((cfg.steps + 1,), device=dev)
        self.block = cfg.sample_every if cfg.sample_every else 10
        self.use_graph = use_graph and dev.type == "cuda"
        self.graph_plain = None
        self.graph_sample = None

    def _schedule(self, a_start: float):
        cfg = self.cfg
        t = torch.arange(cfg.steps + 1, device=self.dg.device, dtype=torch.float32)
        frac = a_start + (1.0 - a_start) * t / cfg.steps
        self.pump.copy_(-(cfg.a0 - cfg.a0 * frac.clamp(max=1.0)))
        self.noise_amp.copy_(cfg.T0 * (1.0 - t / cfg.steps).clamp(min=0.0))

    def _step(self):
        cfg, X, Y, dt = self.cfg, self.X, self.Y, self.dt
        F = X.sign() if self.discrete else X
        p = self.pump.index_select(0, self.k.view(1))  # (1,)
        WF = self.dg.matmul(F)
        # y += dt * (-(a0-a) x + c0 J F),  J = -W
        Y.addcmul_(X, dt * p)
        Y.addcmul_(WF, dt, value=-self.c0)
        if cfg.variant == "hdsb" and cfg.gamma:
            Y.mul_(1.0 + cfg.gamma * dt)
        if cfg.variant == "sdsb" and cfg.T0:
            amp = self.noise_amp.index_select(0, self.k.view(1))
            Y.addcmul_(torch.randn_like(Y), torch.sqrt(dt) * amp)
        X.addcmul_(Y, dt, value=cfg.a0)
        wall = X.abs() > 1.0
        X.clamp_(-1.0, 1.0)
        Y.masked_fill_(wall, 0.0)
        self.k.add_(1)

    def _sample(self):
        S = torch.where(self.X >= 0, 1.0, -1.0)
        # count flips only in the last 10% of the ramp (earlier, almost every spin still moves:
        # validation run 20261202-120412 froze nothing with a 30% window)
        late = (self.k >= int(0.9 * self.cfg.steps)).float()
        self.flips.add_((S != self.prevS).float() * late)
        self.prevS.copy_(S)
        c = self.dg.cuts(S)
        better = c > self.best_cut
        self.best_cut.copy_(torch.where(better, c, self.best_cut))
        self.best_S.copy_(torch.where(better[None, :], S, self.best_S))
        if self.cfg.adaptive:
            up = (c >= self.last_cut)[None, :]
            self.dt.copy_(torch.where(up, self.dt * 1.1, self.dt * 0.7).clamp(0.25 * self.dt_cap, self.dt_cap))
            self.last_cut.copy_(c)

    def _block_plain(self):
        for _ in range(self.block):
            self._step()

    def _block_sample(self):
        for _ in range(self.block):
            self._step()
        self._sample()

    def _capture(self, fn):
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            fn()  # warm-up (cuSPARSE workspace etc.)
        torch.cuda.current_stream().wait_stream(st)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        return gr

    @torch.no_grad()
    def run(self, gen: torch.Generator, x0: torch.Tensor | None = None, a_start: float | None = None,
            deadline: float | None = None):
        cfg, n, R, dev = self.cfg, self.dg.n, self.R, self.dg.device
        if self.use_graph and self.graph_plain is None:
            # capture on scratch state, then reset everything below
            self._schedule(0.0)
            self.graph_plain = self._capture(self._block_plain)
            self.graph_sample = self._capture(self._block_sample)
        self._schedule(cfg.a_start if a_start is None else a_start)
        if x0 is None:
            self.X.copy_(0.02 * (torch.rand((n, R), generator=gen, device=dev) - 0.5))
        else:
            self.X.copy_(x0)
        self.Y.copy_(0.02 * (torch.rand((n, R), generator=gen, device=dev) - 0.5))
        self.dt.fill_(self.dt_cap)
        self.best_cut.fill_(-float("inf"))
        self.flips.zero_()
        self.prevS.zero_()
        self.last_cut.fill_(-float("inf"))
        self.k.zero_()
        nblocks = cfg.steps // self.block
        sample_start = int(nblocks * (1.0 - cfg.sample_frac)) if cfg.sample_every else nblocks
        for b in range(nblocks):
            if deadline is not None and b % 10 == 9:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                if time.perf_counter() > deadline:
                    break  # budget exhausted: score what we have
            sample = b >= sample_start
            if self.use_graph:
                (self.graph_sample if sample else self.graph_plain).replay()
            else:
                (self._block_sample if sample else self._block_plain)()
        self._sample_final()
        return self.best_S, self.best_cut

    def _sample_final(self):
        adaptive = self.cfg.adaptive
        self.cfg.adaptive = False
        self._sample()
        self.cfg.adaptive = adaptive


def run_sb(dg: DeviceGraph, R: int, cfg: SBConfig, gen: torch.Generator, x0: torch.Tensor | None = None,
           use_graph: bool = True):
    """Convenience wrapper: (best_states (n,R) +-1 float, best_cuts (R,))."""
    eng = SBEngine(dg, R, cfg, use_graph=use_graph)
    S, c = eng.run(gen, x0=x0)
    return S.clone(), c.clone()
