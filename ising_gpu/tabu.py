"""Batched tabu search for Max-Cut on GPU (one-flip moves, R independent chains).

Each chain keeps s (+-1, int8) and the flip gains g_i = s_i h_i (cut increase when
flipping i; h = W s). The gains are stored with a fixed per-chunk random offset
u_i in [0, 0.5) (gn = g + u) so that argmax breaks ties at random without drawing
random numbers every iteration; with integer edge weights the true gain is
floor(gn). Per iteration every chain flips the best non-tabu vertex; a tabu move
is allowed when it gives a new chain-best cut (aspiration). Tenure for chain r is
drawn per load from [tenure_min, tenure_min + tenure_span]. Neighbour gains are
updated in O(D) with the padded adjacency. Iterations run in blocks captured as
CUDA graphs. Requires integer weights (true for G-set and the validation graphs).
"""
from __future__ import annotations

import numpy as np
import torch

from .graph import DeviceGraph


class BatchedTabu:
    def __init__(self, dg: DeviceGraph, R: int, gen: torch.Generator, block: int = 64, use_graph: bool = True):
        assert np.all(np.mod(dg.g.w, 1.0) == 0), "integer weights required"
        self.dg, self.R, self.gen, self.block = dg, R, gen, block
        n, dev = dg.n, dg.device
        self.n = n
        self.s = torch.ones((R, n), dtype=torch.int8, device=dev)
        self.gn = torch.zeros((R, n), device=dev)
        self.u = torch.zeros((R, n), device=dev)
        self.cut = torch.zeros((R,), device=dev)
        self.best_cut = torch.zeros((R,), device=dev)
        self.best_s = torch.ones((R, n), dtype=torch.int8, device=dev)
        self.tabu_until = torch.zeros((R, n), device=dev)
        self.it = torch.zeros((), device=dev)
        self.tenure = torch.zeros((R,), device=dev)
        self.ridx = torch.arange(R, device=dev)
        self.neg = torch.tensor(-1e30, device=dev)
        self.use_graph = use_graph and dev.type == "cuda"
        self.graph = None

    @torch.no_grad()
    def _refresh_noise(self):
        new_u = 0.5 * torch.rand((self.R, self.n), generator=self.gen, device=self.s.device)
        self.gn.add_(new_u - self.u)
        self.u.copy_(new_u)

    @torch.no_grad()
    def load(self, S_rn: torch.Tensor, tenure_min: int, tenure_span: int):
        """Load start states (R, n) of +-1 and recompute gains; reset tabu memory."""
        sf = S_rn.float()
        h = self.dg.matmul(sf.T.contiguous()).T
        g = sf * h
        self.s.copy_(S_rn.to(torch.int8))
        self.u.copy_(0.5 * torch.rand((self.R, self.n), generator=self.gen, device=sf.device))
        self.gn.copy_(g + self.u)
        self.cut.copy_(0.5 * (self.dg.total_weight - 0.5 * (sf * h).sum(1)))
        self.best_cut.copy_(self.cut)
        self.best_s.copy_(self.s)
        self.tabu_until.zero_()
        self.it.zero_()
        span = max(tenure_span, 0) + 1
        self.tenure.copy_((tenure_min + torch.randint(0, span, (self.R,), generator=self.gen,
                                                      device=sf.device)).float())

    @torch.no_grad()
    def _step(self):
        gn = self.gn
        thr = (self.best_cut - self.cut + 1.0)[:, None]  # aspiration: true gain >= thr
        blocked = (self.tabu_until > self.it) & (gn < thr)
        i = torch.where(blocked, self.neg, gn).argmax(1)  # (R,)
        r = self.ridx
        gsel = gn[r, i]
        gi = torch.floor(gsel - self.u[r, i] + 0.25)  # exact integer gain
        s_old = self.s[r, i]
        s_new = -s_old
        self.s[r, i] = s_new
        self.cut.add_(gi)
        # own gain flips sign: g_i -> -g_i
        gn[r, i] = -gi + self.u[r, i]
        # neighbours: g_j += 2 w_ij s_i_new s_j
        nb = self.dg.nbr[i]  # (R, D)
        wv = self.dg.wt[i]  # (R, D)
        sj = self.s.gather(1, nb).float()
        gn.scatter_add_(1, nb, 2.0 * wv * s_new.float()[:, None] * sj)
        self.tabu_until[r, i] = self.it + self.tenure
        self.it.add_(1.0)
        better = self.cut > self.best_cut
        self.best_cut.copy_(torch.where(better, self.cut, self.best_cut))
        self.best_s.copy_(torch.where(better[:, None], self.s, self.best_s))

    @torch.no_grad()
    def _block(self):
        for _ in range(self.block):
            self._step()

    @torch.no_grad()
    def run(self, iters: int):
        self._refresh_noise()
        nblocks = max(1, iters // self.block)
        if self.use_graph:
            if self.graph is None:
                st = torch.cuda.Stream()
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    self._block()
                torch.cuda.current_stream().wait_stream(st)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self._block()
                nblocks -= 1  # the warm-up block did real work; capture does not execute
            for _ in range(max(nblocks, 0)):
                self.graph.replay()
        else:
            for _ in range(nblocks):
                self._block()
