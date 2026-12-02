"""Synthetic validation graphs that mimic the G-set families (never G-set itself).

Families (n, structure, weights) follow the rudy generator families used to build
the G-set: sparse random graphs with unit or +-1 weights, 2-D toroidal grids with
+-1 or unit weights, and planar-like geometric graphs. They are only used to
choose solver settings, so that G-set is touched once with a frozen configuration.
"""
from __future__ import annotations

import numpy as np

from .graph import Graph


def _mk(n, src, dst, w, name):
    a, b = np.minimum(src, dst), np.maximum(src, dst)
    keep = a != b
    a, b, w = a[keep], b[keep], w[keep]
    key = a * n + b
    uniq, idx = np.unique(key, return_index=True)
    return Graph(n=n, src=uniq // n, dst=uniq % n, w=w[idx].astype(np.float64), name=name, sha1="synthetic")


def random_graph(n, p, signed, seed):
    rng = np.random.default_rng(seed)
    m = rng.binomial(n * (n - 1) // 2, p)
    src = rng.integers(0, n, int(m * 1.05) + 10)
    dst = rng.integers(0, n, len(src))
    w = rng.choice([-1.0, 1.0], len(src)) if signed else np.ones(len(src))
    g = _mk(n, src, dst, w, f"rand_n{n}_p{p}_{'pm' if signed else 'unit'}_s{seed}")
    keep = np.random.default_rng(seed + 1).permutation(g.m)[:m]
    keep.sort()
    return Graph(n=n, src=g.src[keep], dst=g.dst[keep], w=g.w[keep], name=g.name, sha1="synthetic")


def torus(rows, cols, signed, seed):
    rng = np.random.default_rng(seed)
    n = rows * cols
    idx = np.arange(n).reshape(rows, cols)
    src = np.concatenate([idx.ravel(), idx.ravel()])
    dst = np.concatenate([np.roll(idx, -1, 1).ravel(), np.roll(idx, -1, 0).ravel()])
    w = rng.choice([-1.0, 1.0], len(src)) if signed else np.ones(len(src))
    return _mk(n, src, dst, w, f"torus_{rows}x{cols}_{'pm' if signed else 'unit'}_s{seed}")


def geometric(n, avg_deg, signed, seed):
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 2))
    r = np.sqrt(avg_deg / (np.pi * n))
    cell = np.floor(pts / r).astype(int)
    buckets = {}
    for i, c in enumerate(map(tuple, cell)):
        buckets.setdefault(c, []).append(i)
    src, dst = [], []
    for (cx, cy), members in buckets.items():
        cand = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cand += buckets.get((cx + dx, cy + dy), [])
        cand = np.array(cand)
        for i in members:
            d = np.hypot(*(pts[cand] - pts[i]).T)
            for j in cand[(d < r) & (cand > i)]:
                src.append(i)
                dst.append(j)
    src, dst = np.array(src), np.array(dst)
    w = rng.choice([-1.0, 1.0], len(src)) if signed else np.ones(len(src))
    return _mk(n, src, dst, w, f"geo_n{n}_d{avg_deg}_{'pm' if signed else 'unit'}_s{seed}")


def validation_set(seed_base: int = 7000):
    """Twelve graphs spanning the G-set families and sizes (800 to 10000 nodes)."""
    s = seed_base
    return [
        random_graph(800, 0.06, False, s + 1),  # like G1-G5
        random_graph(800, 0.06, True, s + 2),  # like G6-G10
        torus(40, 20, True, s + 3),  # like G11-G13
        geometric(800, 11.7, False, s + 4),  # planar-like, like G14-G17
        random_graph(2000, 0.01, False, s + 5),  # like G22-G26
        random_graph(2000, 0.01, True, s + 6),  # like G27-G31
        torus(50, 40, True, s + 7),  # like G32-G34
        geometric(2000, 11.7, False, s + 8),  # like G35-G38
        torus(50, 60, False, s + 9),  # like G48-G50 (unit torus, n=3000)
        random_graph(5000, 0.001, False, s + 10),  # like G55
        torus(100, 70, True, s + 11),  # like G62 (n=7000)
        random_graph(10000, 0.0002, False, s + 12),  # like G70
    ]


def validation_set_large(seed_base: int = 9100):
    """Eight graphs shaped like the large G-set families (G55-G81, n = 5000-20000); never G-set itself."""
    s = seed_base
    return [
        random_graph(5000, 0.001, False, s + 1),  # like G55 (random, unit)
        random_graph(5000, 0.001, True, s + 2),  # like G56 (random, +-1)
        torus(100, 50, True, s + 3),  # like G57 (torus, +-1)
        geometric(5000, 11.8, False, s + 4),  # like G58 (planar-like, unit)
        geometric(7000, 11.8, True, s + 5),  # like G64 (planar-like, +-1)
        torus(100, 90, True, s + 6),  # like G66 (torus 9000)
        random_graph(10000, 0.0002, False, s + 7),  # like G70
        torus(140, 100, True, s + 8),  # like G77 (torus 14000)
    ]
