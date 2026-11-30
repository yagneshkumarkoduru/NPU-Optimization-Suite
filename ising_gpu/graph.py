"""Graph I/O and device-side graph representations for Max-Cut / Ising.

Max-Cut on weighted graph G=(V,E,w) maps to the Ising model with couplings
J_ij = -w_ij:  cut(s) = (W - sum_{i<j} w_ij s_i s_j) / 2, W = sum_{i<j} w_ij.
"""
from __future__ import annotations

import hashlib
import pathlib
import warnings
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Graph:
    n: int
    src: np.ndarray  # int64, 0-based, one entry per undirected edge
    dst: np.ndarray
    w: np.ndarray  # float64
    name: str = ""
    sha1: str = ""

    @property
    def m(self) -> int:
        return len(self.w)

    @property
    def total_weight(self) -> float:
        return float(self.w.sum())

    def degrees(self) -> np.ndarray:
        return np.bincount(np.concatenate([self.src, self.dst]), minlength=self.n)


def read_gset(path) -> Graph:
    """Read a G-set / rudy / MQLib-format file: header 'n m', then 'i j w' (1-based)."""
    p = pathlib.Path(path)
    raw = p.read_bytes()
    lines = [ln for ln in raw.decode().splitlines() if ln.strip() and not ln.startswith("#")]
    n, m = map(int, lines[0].split()[:2])
    arr = np.array([ln.split()[:3] for ln in lines[1:1 + m]], dtype=np.float64)
    src = arr[:, 0].astype(np.int64) - 1
    dst = arr[:, 1].astype(np.int64) - 1
    w = arr[:, 2]
    # merge duplicate edges / drop self loops (none in G-set, kept for safety)
    keep = src != dst
    src, dst, w = src[keep], dst[keep], w[keep]
    a, b = np.minimum(src, dst), np.maximum(src, dst)
    key = a * n + b
    uniq, inv = np.unique(key, return_inverse=True)
    wsum = np.zeros(len(uniq))
    np.add.at(wsum, inv, w)
    return Graph(n=n, src=uniq // n, dst=uniq % n, w=wsum, name=p.name,
                 sha1=hashlib.sha1(raw).hexdigest())


def cut_value_np(g: Graph, s: np.ndarray) -> float:
    """Exact cut of a +-1 assignment (independent verifier, float64 on CPU)."""
    s = np.asarray(s, dtype=np.float64)
    return float((g.w * (1.0 - s[g.src] * s[g.dst])).sum() / 2.0)


class DeviceGraph:
    """Adjacency on device in two layouts.

    * CSR sparse matrix W (n x n, symmetric, float32) for SpMM in SB dynamics.
    * Padded neighbour lists (ELL): nbr (n, D) int64 and wt (n, D) float32, with
      padding weight 0 and padding index 0, for O(D) incremental local-field
      updates in tabu search.
    """

    def __init__(self, g: Graph, device="cuda", dense_threshold: int = 0):
        self.g = g
        self.n = g.n
        self.device = torch.device(device)
        rows = np.concatenate([g.src, g.dst])
        cols = np.concatenate([g.dst, g.src])
        vals = np.concatenate([g.w, g.w]).astype(np.float32)
        order = np.lexsort((cols, rows))
        rows, cols, vals = rows[order], cols[order], vals[order]
        crow = np.zeros(g.n + 1, dtype=np.int64)
        np.add.at(crow, rows + 1, 1)
        crow = np.cumsum(crow)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.W = torch.sparse_csr_tensor(
                torch.from_numpy(crow), torch.from_numpy(cols), torch.from_numpy(vals),
                size=(g.n, g.n), device=self.device)
        self.dense = None
        if dense_threshold and g.n <= dense_threshold:
            self.dense = self.W.to_dense()
        deg = np.diff(crow)
        D = int(deg.max()) if g.n else 0
        nbr = np.zeros((g.n, D), dtype=np.int64)
        wt = np.zeros((g.n, D), dtype=np.float32)
        pos = np.arange(len(rows)) - crow[rows]
        nbr[rows, pos] = cols
        wt[rows, pos] = vals
        self.D = D
        self.nbr = torch.from_numpy(nbr).to(self.device)
        self.wt = torch.from_numpy(wt).to(self.device)
        self.total_weight = g.total_weight
        # Frobenius norm of J (= W up to sign) over ordered pairs
        self.fro = float(np.sqrt(2.0 * (g.w ** 2).sum()))

    def matmul(self, X: torch.Tensor) -> torch.Tensor:
        """W @ X for X of shape (n, R)."""
        if self.dense is not None:
            return self.dense @ X
        return self.W @ X

    def cuts(self, S: torch.Tensor) -> torch.Tensor:
        """Cut values for a batch S of shape (n, R) with entries +-1 (float)."""
        WS = self.matmul(S)
        return 0.5 * (self.total_weight - 0.5 * (S * WS).sum(0))
