"""Fused CUDA tabu search for Max-Cut (GPU engineering of published tabu search): one warp per chain, whole search in one kernel.

The PyTorch BatchedTabu issues about 15 kernels per iteration, each touching the full
(chains x n) gain array, so its iteration rate is bounded by memory traffic and launch
latency (about 1e4 iterations/s per chain on a T4 at n = 2e4). Here every chain is one
warp that runs thousands of iterations inside a single kernel launch:

  * gains g_i = s_i h_i (integer weights), tabu expiry times and spins live in global
    memory; per bucket of 64 vertices the warp keeps, in shared memory, the best
    eligible (non-tabu) key and the best key overall;
  * a move scans only the bucket maxima (n/64 entries), so selection is O(n/64 + 64)
    instead of O(n); after a flip only the buckets of the flipped vertex, of its
    neighbours, and of the vertex whose tabu tenure expires at this iteration (ring
    buffer of recent moves) are recomputed;
  * aspiration: a tabu vertex may move when it gives a new chain-best cut;
  * ties are broken by a per-chain hash of the vertex id (fixed per load);
  * the chain-best state is copied lazily: once, at the first non-improving move after
    a run of improving moves (the current state is then the best state).
Requires integer edge weights with |gain| < 16384 (true for G-set and the synthetic
validation graphs). The kernel is compiled on first use with torch.utils.cpp_extension.
"""
from __future__ import annotations

import numpy as np
import torch

from .graph import DeviceGraph

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <climits>
#define BS 64
#define NEGK INT_MIN

__device__ __forceinline__ int tie15(int v, unsigned seed) {
  unsigned x = ((unsigned)v * 2654435761u) ^ seed;
  x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;
  return (int)(x & 0x7fffu);
}

__device__ __forceinline__ void wmax(int &k, int &i) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    int k2 = __shfl_xor_sync(0xffffffffu, k, o);
    int i2 = __shfl_xor_sync(0xffffffffu, i, o);
    if (k2 > k || (k2 == k && i2 > i)) { k = k2; i = i2; }
  }
}

__device__ __forceinline__ void recompute(int b, int n, const int* G, const int* T, const signed char* FZ,
                                          int it, unsigned seed, int* sh, int lane) {
  int lo = b * BS, hi = min(n, lo + BS);
  int ek = NEGK, ei = -1, ak = NEGK, ai = -1;
  for (int v = lo + lane; v < hi; v += 32) {
    if (FZ[v]) continue;  // frozen spin (amplitude-guided tabu): never a candidate
    int key = ((G[v] + 16384) << 15) | tie15(v, seed);
    if (key > ak) { ak = key; ai = v; }
    if (T[v] <= it && key > ek) { ek = key; ei = v; }
  }
  wmax(ek, ei); wmax(ak, ai);
  if (lane == 0) { sh[4 * b] = ek; sh[4 * b + 1] = ei; sh[4 * b + 2] = ak; sh[4 * b + 3] = ai; }
  __syncwarp();
}

__global__ void tabu_kernel(int n, int D, int nb, int iters, int Tmax,
                            signed char* s_all, int* g_all, int* t_all, signed char* bs_all, int* ring_all,
                            int* cut_a, int* best_a, int* it_a, const int* ten_a, const int* seed_a,
                            const int* __restrict__ nbr, const int* __restrict__ wt, const signed char* fz_all) {
  extern __shared__ int sh[];
  const int r = blockIdx.x, lane = threadIdx.x;
  const size_t off = (size_t)r * n;
  signed char* S = s_all + off; int* G = g_all + off; int* T = t_all + off; signed char* BSv = bs_all + off;
  int* RING = ring_all + (size_t)r * Tmax;
  const signed char* FZ = fz_all + off;
  int it = it_a[r], ten = ten_a[r], c = cut_a[r], bc = best_a[r];
  unsigned seed = (unsigned)seed_a[r];
  int pend = 0;
  for (int b = 0; b < nb; ++b) recompute(b, n, G, T, FZ, it, seed, sh, lane);
  for (int step = 0; step < iters; ++step) {
    if (it >= ten) {
      int u = RING[(it - ten) % Tmax];
      if (u >= 0) recompute(u / BS, n, G, T, FZ, it, seed, sh, lane);
    }
    int ek = NEGK, ei = -1, ak = NEGK, ai = -1;
    for (int b = lane; b < nb; b += 32) {
      int k = sh[4 * b]; if (k > ek) { ek = k; ei = sh[4 * b + 1]; }
      k = sh[4 * b + 2]; if (k > ak) { ak = k; ai = sh[4 * b + 3]; }
    }
    wmax(ek, ei); wmax(ak, ai);
    int ag = (ak >> 15) - 16384;
    if (ai < 0) break;  // every spin frozen
    int v = (ei < 0 || c + ag > bc) ? ai : ei;
    int g = G[v];
    if (pend && c + g <= bc) {
      for (int x = lane; x < n; x += 32) BSv[x] = S[x];
      pend = 0;
    }
    signed char snew = -S[v];
    __syncwarp();
    if (lane == 0) { S[v] = snew; G[v] = -g; T[v] = it + ten; RING[it % Tmax] = v; }
    __syncwarp();
    const size_t base = (size_t)v * D;
    for (int d = lane; d < D; d += 32) {
      int w = wt[base + d];
      if (w) { int j = nbr[base + d]; G[j] += 2 * w * (int)snew * (int)S[j]; }
    }
    __syncwarp();
    c += g; ++it;
    if (c > bc) { bc = c; pend = 1; }
    int vb = v / BS, last = vb;
    recompute(vb, n, G, T, FZ, it, seed, sh, lane);
    for (int d = 0; d < D; ++d) {
      if (!wt[base + d]) continue;
      int jb = nbr[base + d] / BS;
      if (jb != vb && jb != last) { recompute(jb, n, G, T, FZ, it, seed, sh, lane); last = jb; }
    }
  }
  if (pend) { for (int x = lane; x < n; x += 32) BSv[x] = S[x]; }
  __syncwarp();
  if (lane == 0) { it_a[r] = it; cut_a[r] = c; best_a[r] = bc; }
}

void tabu_run(torch::Tensor s, torch::Tensor g, torch::Tensor t, torch::Tensor bs, torch::Tensor ring,
              torch::Tensor cut, torch::Tensor best, torch::Tensor itc, torch::Tensor ten, torch::Tensor seed,
              torch::Tensor nbr, torch::Tensor wt, torch::Tensor fz, int64_t iters) {
  int R = s.size(0), n = s.size(1), D = nbr.size(1), Tmax = ring.size(1);
  int nb = (n + BS - 1) / BS;
  size_t shm = (size_t)nb * 4 * sizeof(int);
  auto stream = at::cuda::getCurrentCUDAStream();
  tabu_kernel<<<R, 32, shm, stream>>>(n, D, nb, (int)iters, Tmax,
      s.data_ptr<int8_t>(), g.data_ptr<int>(), t.data_ptr<int>(), bs.data_ptr<int8_t>(), ring.data_ptr<int>(),
      cut.data_ptr<int>(), best.data_ptr<int>(), itc.data_ptr<int>(), ten.data_ptr<int>(), seed.data_ptr<int>(),
      nbr.data_ptr<int>(), wt.data_ptr<int>(), fz.data_ptr<int8_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_CPP_SRC = ("void tabu_run(torch::Tensor s, torch::Tensor g, torch::Tensor t, torch::Tensor bs, torch::Tensor ring, "
            "torch::Tensor cut, torch::Tensor best, torch::Tensor itc, torch::Tensor ten, torch::Tensor seed, "
            "torch::Tensor nbr, torch::Tensor wt, torch::Tensor fz, int64_t iters);")

_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(name="ising_tabu_cuda_v2", cpp_sources=_CPP_SRC, cuda_sources=_CUDA_SRC,
                           functions=["tabu_run"], extra_cuda_cflags=["-O3"], verbose=False)
    return _EXT


class CudaTabu:
    """Drop-in replacement for BatchedTabu (same load/run/best_cut/best_s interface)."""

    def __init__(self, dg: DeviceGraph, R: int, gen: torch.Generator, block: int = 0):
        assert np.all(np.mod(dg.g.w, 1.0) == 0), "integer weights required"
        self.dg, self.R, self.gen = dg, R, gen
        n, dev = dg.n, dg.device
        self.n = n
        if getattr(dg, "_nbr32", None) is None:
            dg._nbr32 = dg.nbr.to(torch.int32).contiguous()
            dg._wt32 = dg.wt.round().to(torch.int32).contiguous()
        self.s = torch.ones((R, n), dtype=torch.int8, device=dev)
        self.g = torch.zeros((R, n), dtype=torch.int32, device=dev)
        self.t = torch.zeros((R, n), dtype=torch.int32, device=dev)
        self.bs = torch.ones((R, n), dtype=torch.int8, device=dev)
        self.cut = torch.zeros((R,), dtype=torch.int32, device=dev)
        self.best = torch.zeros((R,), dtype=torch.int32, device=dev)
        self.itc = torch.zeros((R,), dtype=torch.int32, device=dev)
        self.ten = torch.zeros((R,), dtype=torch.int32, device=dev)
        self.seed = torch.zeros((R,), dtype=torch.int32, device=dev)
        self.ring = None
        self.fz = torch.zeros((R, n), dtype=torch.int8, device=dev)  # 1 = frozen (amplitude-guided tabu)
        _ext()

    @property
    def best_cut(self):
        return self.best.float()

    @property
    def best_s(self):
        return self.bs

    @torch.no_grad()
    def load(self, S_rn: torch.Tensor, tenure_min: int, tenure_span: int, frozen: torch.Tensor | None = None):
        if frozen is None:
            self.fz.zero_()
        else:
            self.fz.copy_(frozen.to(torch.int8))
        sf = S_rn.float()
        h = self.dg.matmul(sf.T.contiguous()).T
        g = (sf * h).round()
        assert float(g.abs().max()) < 16000, "gain range exceeds the packed key"
        self.s.copy_(S_rn.to(torch.int8))
        self.bs.copy_(self.s)
        self.g.copy_(g.to(torch.int32))
        cut = 0.5 * (self.dg.total_weight - 0.5 * (sf * h).sum(1))
        self.cut.copy_(cut.round().to(torch.int32))
        self.best.copy_(self.cut)
        self.t.zero_()
        self.itc.zero_()
        span = max(tenure_span, 0) + 1
        self.ten.copy_((tenure_min + torch.randint(0, span, (self.R,), generator=self.gen,
                                                   device=sf.device)).to(torch.int32))
        tmax = tenure_min + span + 1
        if self.ring is None or self.ring.shape[1] != tmax:
            self.ring = torch.empty((self.R, tmax), dtype=torch.int32, device=sf.device)
        self.ring.fill_(-1)
        self.seed.copy_(torch.randint(0, 2 ** 31 - 1, (self.R,), generator=self.gen, device=sf.device,
                                      dtype=torch.int64).to(torch.int32))

    @torch.no_grad()
    def run(self, iters: int):
        _ext().tabu_run(self.s, self.g, self.t, self.bs, self.ring, self.cut, self.best, self.itc, self.ten,
                        self.seed, self.dg._nbr32, self.dg._wt32, self.fz, int(iters))
